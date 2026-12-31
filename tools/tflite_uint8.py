"""The three networks as .tflite for the ESP32 firmware, made as the digit_recognizer _uint8 models are:
uint8 pixels in (scale 1/255, zero point 0), uint8 out, int8 inside.

    docker compose run --rm meternet python tools/tflite_uint8.py prepare
    docker compose run --rm tflite  python tools/tflite_uint8.py convert
    docker compose run --rm meternet python tools/tflite_uint8.py score
    docker compose run -d --rm tflite python tools/tflite_uint8.py serve
    docker compose run --rm meternet python tools/tflite_uint8.py finder uint8
    docker compose run --rm meternet python tools/tflite_uint8.py finder torch

Everything goes to work/tflite_uint8/; copy the *_uint8.tflite files to models/. The reader is the
digit-only one and ends in a softmax; finder and up/down come from models/*.pt and give raw values, as
tools/finder_box.py and tools/updown.py read them. convert also writes vectors/: a few inputs with the
output bytes of TensorFlow Lite's reference kernels, to compare the chip against.
"""
import argparse, json, os, shutil, sys
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RUN = "work/runs/attention_dmw_s1"
OUT = "work/tflite_uint8"
NETS = ("reader", "updown", "finder")
# the last three are partly trained on (docs/data.md): they compare float with int8, nothing more
SETS = ("own_recent", "test_dryad5", "test_dryad6", "test_scut", "test_wmeter", "test_kaggle")
AGREE = 2000
VECTORS = {"reader": (("own_recent", 4), ("test_dryad5", 2), ("test_dryad6", 2)),
           "updown": (("own_recent", 1), ("own_recent_turned", 1), ("test_dryad5", 1), ("test_dryad5_turned", 1)),
           "finder": (("photos", 4),)}


def float_reader():
    import torch
    import train as t
    m = t.MeterNet("attention", 1.0).eval()
    m.load_state_dict(torch.load(f"{RUN}/last.pt", map_location="cpu", weights_only=False)["model"])
    return m


def prepare():
    import torch
    from torch import nn
    import train as t, quantize as q, finder as f, finder_box as fb, updown as ud
    from tflite_data import ReaderOut, UpDownOut, FinderOut, UPDOWN_SETS, pixels

    class ZeroToOne(nn.Module):
        """Takes pixels / 255, as the digit_recognizer models do."""

        def __init__(self, m, softmax=False):
            super().__init__()
            self.m, self.softmax = m, softmax

        def forward(self, x):
            y = self.m(x * 2 - 1)
            return y.softmax(-1) if self.softmax else y

    def export(model, size, name, outputs):
        torch.onnx.export(model.eval(), torch.zeros(1, 3, *size), f"{OUT}/{name}.onnx", input_names=["image"],
                          output_names=outputs, opset_version=18, dynamo=False)

    def calibration(name, x):
        x = np.clip((x + 1) / 2, 0, 1).astype(np.float32)
        x[0, 0, 0], x[0, 0, 1] = 0.0, 1.0              # the input range is exactly 0..1
        np.save(f"{OUT}/{name}_calib.npy", x)

    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(0)
    export(ZeroToOne(ReaderOut(float_reader()), softmax=True), (48, 320), "reader", ["digits"])
    export(ZeroToOne(UpDownOut(ud.load("cpu", "models/updown.pt"))), (48, 320), "updown", ["down"])
    model = fb.BoxFinder()
    model.load_state_dict(torch.load("models/finder.pt", map_location="cpu"))
    export(ZeroToOne(FinderOut(model)), (256, 256), "finder", ["heat", "box"])

    windows = torch.cat(q.calibration(512, "cpu")).permute(0, 2, 3, 1).numpy()
    calibration("reader", windows)
    calibration("updown", windows)
    rng, photos = np.random.default_rng(0), []
    for split in ("train", f.cache("full"), f.cache("near")):
        a = np.load(f"{f.PREP}/{split}_x.npy", mmap_mode="r")
        photos += [np.array(a[i]) for i in rng.choice(len(a), 170, replace=False)]
    photos = np.stack(photos)
    calibration("finder", photos.astype(np.float32) / 127.5 - 1)

    test = {name: pixels(t.load(name)[0]) for name in SETS}
    public = t.load("public_train")[0]
    test["agree"] = pixels(public[np.linspace(3, len(public) - 4, AGREE).astype(int)])
    np.savez(f"{OUT}/reader_test.npz", **test)
    turned = {}
    for name, step in UPDOWN_SETS:
        turned[name] = pixels(t.load(name)[0][::step])
        turned[f"{name}_turned"] = turned[name][:, ::-1, ::-1]
    np.savez(f"{OUT}/updown_test.npz", **turned)
    np.savez(f"{OUT}/finder_test.npz", photos=photos[::128])


def convert():
    os.environ["TF_ENABLE_XNNPACK"] = "0"
    import tensorflow as tf
    import onnx2tf
    import tflite_export                # noqa: F401  stops onnx2tf fetching its sample photos

    os.makedirs(f"{OUT}/vectors", exist_ok=True)
    for name in NETS:
        # as tflite_suite_export in digit_recognizer's quantize_espdl.py makes the _uint8 models
        saved, path = f"{OUT}/{name}_saved", f"{OUT}/{name}_uint8.tflite"
        shutil.rmtree(saved, ignore_errors=True)
        onnx2tf.convert(input_onnx_file_path=f"{OUT}/{name}.onnx", output_folder_path=saved,
                        output_signaturedefs=True, not_use_onnxsim=True, non_verbose=True)
        calib = np.load(f"{OUT}/{name}_calib.npy")
        calib = calib[np.linspace(0, len(calib) - 1, 500).astype(int)]
        c = tf.lite.TFLiteConverter.from_saved_model(saved)
        c.optimizations = [tf.lite.Optimize.DEFAULT]
        c.representative_dataset = lambda: ([calib[i:i + 1]] for i in range(len(calib)))
        c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        c.inference_input_type = c.inference_output_type = tf.uint8
        c.experimental_new_quantizer = True
        with open(path, "wb") as h:
            h.write(c.convert())
        shutil.rmtree(saved)

        def interpreter(**kw):
            it = tf.lite.Interpreter(model_path=path, **kw)
            it.allocate_tensors()
            return it

        def run(it, image):
            it.set_tensor(it.get_input_details()[0]["index"], image[None])
            it.invoke()
            return [it.get_tensor(d["index"])[0] for d in it.get_output_details()]

        it = interpreter(num_threads=os.cpu_count())
        ops = {o["op_name"] for o in it._get_ops_details()}
        left = [d["name"] for d in it.get_tensor_details() if d["dtype"] == np.float32]
        # TFLITE_BUILTINS leaves what it cannot quantize in float instead of failing
        assert "DIV" not in ops and not left, f"{name} not full integer: DIV {'DIV' in ops}, float {left[:5]}"
        fmt = [[d["shape"].tolist(), d["dtype"].__name__, float(d["quantization"][0]), int(d["quantization"][1])]
               for d in it.get_input_details() + it.get_output_details()]
        print("FORMAT", name, os.path.getsize(path), "bytes, input then outputs", json.dumps(fmt), flush=True)

        reference = interpreter(experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
        with np.load(f"{OUT}/{name}_test.npz") as test:
            if name != "finder":
                np.savez(f"{OUT}/{name}_uint8_out.npz",
                         **{k: np.stack([run(it, x)[0] for x in test[k]]) for k in test.files})
            for split, n in VECTORS[name]:
                for k, at in enumerate(np.linspace(0, len(test[split]) - 1, n).astype(int)):
                    stem = f"{OUT}/vectors/{name}_{split}_{k}"
                    test[split][at].tofile(f"{stem}.rgb")               # height x width x 3 bytes, row by row
                    for j, y in enumerate(run(reference, test[split][at])):
                        y.tofile(f"{stem}.out{j}")


def score():
    import torch
    import train as t, updown as ud
    from read import confidence, SURE

    def reading(prob, rule):
        pos = t.wheels(prob[None])[0]
        return rule(pos), confidence(prob, len(pos))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = {"reader": {}, "updown": {}}
    out, test = np.load(f"{OUT}/reader_uint8_out.npz"), np.load(f"{OUT}/reader_test.npz")
    model = float_reader().to(device)
    for name in out.files:
        rule = t.nearest if name == "test_kaggle" else t.decode
        with torch.no_grad():
            x = torch.from_numpy(test[name]).permute(0, 3, 1, 2).float() / 255     # MeterNet does x * 2 - 1 itself
            floats = torch.cat([model(x[i:i + 256].to(device)).softmax(-1).cpu() for i in range(0, len(x), 256)])
        got = {"float": [reading(p, rule) for p in floats],
               "uint8": [reading(p, rule) for p in torch.from_numpy(out[name].astype(np.float32) / 256)]}
        r = res["reader"][name] = {
            "same_as_float": round(float(np.mean([a[0] == b[0] for a, b in zip(*got.values())])), 4)}
        if name != "agree":
            truth = [str(v) for v in t.load(name)[2]]
            for kind, readings in got.items():
                r[kind] = t.score(name, [d for d, _ in readings], truth)
                flagged = np.array([sure < SURE for _, sure in readings])
                ok = np.array([t.score(name, [d], [v])["whole"] == 1 for (d, _), v in zip(readings, truth)])
                r[kind]["flagged"] = round(float(flagged.mean()), 4)
                r[kind]["wrong_unflagged"] = round(float((~ok[~flagged]).mean()), 4)
        print("reader", name, json.dumps(r), flush=True)

    # up/down: raw bytes above the zero point mean "upside down"; upright() takes the surer of both ways
    out, test = np.load(f"{OUT}/updown_uint8_out.npz"), np.load(f"{OUT}/updown_test.npz")
    net = ud.load(device, "models/updown.pt")
    for name in (k for k in out.files if not k.endswith("_turned")):
        with torch.no_grad():
            a, b = (np.concatenate([net(torch.from_numpy(np.array(test[k][i:i + 256])).permute(0, 3, 1, 2)
                                        .to(device).float() / 255).cpu().numpy() for i in range(0, len(test[k]), 256)])
                    for k in (name, f"{name}_turned"))
        u, v = (out[k][:, 0].astype(int) for k in (name, f"{name}_turned"))
        right = lambda p, q: round(float(np.mean(np.concatenate([p <= q, p <= q]))), 4)
        res["updown"][name] = {"float": right(a, b), "uint8": right(u, v)}
        print("updown", name, json.dumps(res["updown"][name]), flush=True)
    with open(f"{OUT}/results.json", "w") as h:
        json.dump(res, h, indent=2)


def serve():
    import tflite_export as te
    os.makedirs(f"{OUT}/serve_uint8", exist_ok=True)
    if os.path.exists(f"{OUT}/serve_uint8/stop"):
        os.remove(f"{OUT}/serve_uint8/stop")
    te.OUT = OUT
    te.serve("uint8")


def finder(kind):
    """Kaggle tuning photos cut by the finder (float, or uint8 through `serve`), read by the float reader."""
    import tflite_data as td
    td.OUT, td.READER, td.FINDER = OUT, RUN, "models/finder.pt"
    td.finder(kind)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "convert", "score", "serve", "finder"])
    ap.add_argument("kind", nargs="?", choices=["torch", "uint8"])
    a = ap.parse_args()
    if a.step == "finder":
        finder(a.kind)
    else:
        {"prepare": prepare, "convert": convert, "score": score, "serve": serve}[a.step]()
