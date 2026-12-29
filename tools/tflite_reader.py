"""The reader as a .tflite for the ESP32 firmware, in the format of the digit_recognizer models:
uint8 pixels in (scale 1/255, zero point 0), uint8 probabilities out (scale 1/256), int8 inside.

    docker compose run --rm meternet python tools/tflite_reader.py prepare
    docker compose run --rm tflite  python tools/tflite_reader.py convert
    docker compose run --rm meternet python tools/tflite_reader.py score

Everything goes to work/tflite_reader/. score also writes vectors/: a few windows with the output bytes
of TensorFlow Lite's reference kernels and the reading, to compare the chip against.
"""
import argparse, json, os, shutil, sys
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RUN = "work/runs/attention_dmw_s1"
OUT = "work/tflite_reader"
NAME = "meternet_reader_quantized_integer_quant_uint8.tflite"
# the last three are partly trained on (docs/data.md): they compare float with int8, nothing more
SETS = ("own_recent", "test_dryad5", "test_dryad6", "test_scut", "test_wmeter", "test_kaggle")
AGREE = 2000
VECTORS = (("own_recent", 4), ("test_dryad5", 2), ("test_dryad6", 2))


def float_reader():
    import torch
    import train as t
    m = t.MeterNet("attention", 1.0).eval()
    m.load_state_dict(torch.load(f"{RUN}/last.pt", map_location="cpu", weights_only=False)["model"])
    return m


def prepare():
    import torch
    from torch import nn
    import train as t, quantize as q
    from tflite_data import ReaderOut, pixels

    class Probabilities(nn.Module):
        """Takes pixels / 255 and ends in a softmax, as the digit_recognizer models do."""

        def __init__(self, m):
            super().__init__()
            self.m = ReaderOut(m)

        def forward(self, x):
            return self.m(x * 2 - 1).softmax(-1)

    os.makedirs(OUT, exist_ok=True)
    model = Probabilities(float_reader()).eval()
    torch.onnx.export(model, torch.zeros(1, 3, 48, 320), f"{OUT}/reader.onnx", input_names=["image"],
                      output_names=["digits"], opset_version=18, dynamo=False)
    calib = ((torch.cat(q.calibration(512, "cpu")) + 1) / 2).clamp(0, 1).permute(0, 2, 3, 1).numpy()
    calib[0, 0, 0], calib[0, 0, 1] = 0.0, 1.0          # the input range is exactly 0..1
    np.save(f"{OUT}/reader_calib.npy", calib)
    test = {name: pixels(t.load(name)[0]) for name in SETS}
    public = t.load("public_train")[0]
    test["agree"] = pixels(public[np.linspace(3, len(public) - 4, AGREE).astype(int)])
    np.savez(f"{OUT}/reader_test.npz", **test)


def convert():
    os.environ["TF_ENABLE_XNNPACK"] = "0"
    import tensorflow as tf
    import onnx2tf
    import tflite_export                # noqa: F401  stops onnx2tf fetching its sample photos

    # as tflite_suite_export in digit_recognizer's quantize_espdl.py makes the _uint8 models
    saved = f"{OUT}/reader_saved"
    shutil.rmtree(saved, ignore_errors=True)
    onnx2tf.convert(input_onnx_file_path=f"{OUT}/reader.onnx", output_folder_path=saved,
                    output_signaturedefs=True, not_use_onnxsim=True, non_verbose=True)
    calib = np.load(f"{OUT}/reader_calib.npy")
    calib = calib[np.linspace(0, len(calib) - 1, 500).astype(int)]
    c = tf.lite.TFLiteConverter.from_saved_model(saved)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = lambda: ([calib[i:i + 1]] for i in range(len(calib)))
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    c.inference_input_type = c.inference_output_type = tf.uint8
    c.experimental_new_quantizer = True
    with open(f"{OUT}/{NAME}", "wb") as h:
        h.write(c.convert())
    shutil.rmtree(saved)
    it = tf.lite.Interpreter(model_path=f"{OUT}/{NAME}")
    ops = {o["op_name"] for o in it._get_ops_details()}
    left = [d["name"] for d in it.get_tensor_details() if d["dtype"] == np.float32]
    # TFLITE_BUILTINS leaves what it cannot quantize in float instead of failing
    assert "DIV" not in ops and not left, f"not full integer: DIV {'DIV' in ops}, float tensors {left[:5]}"
    os.makedirs(f"{OUT}/vectors", exist_ok=True)

    def interpreter(**kw):
        it = tf.lite.Interpreter(model_path=f"{OUT}/{NAME}", **kw)
        it.allocate_tensors()
        i, o = it.get_input_details()[0], it.get_output_details()[0]

        def run(image):
            it.set_tensor(i["index"], image[None])
            it.invoke()
            return it.get_tensor(o["index"])[0]
        return run, i, o

    run, i, o = interpreter(num_threads=os.cpu_count())
    fmt = {k: {"shape": d["shape"].tolist(), "type": d["dtype"].__name__, "scale": float(d["quantization"][0]),
               "zero_point": int(d["quantization"][1])} for k, d in (("input", i), ("output", o))}
    fmt["bytes"] = os.path.getsize(f"{OUT}/{NAME}")
    print("FORMAT", json.dumps(fmt), flush=True)
    reference = interpreter(experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)[0]
    with np.load(f"{OUT}/reader_test.npz") as test:
        out = {name: np.stack([run(x) for x in test[name]]) for name in test.files}
        for name, n in VECTORS:
            for k, at in enumerate(np.linspace(0, len(test[name]) - 1, n).astype(int)):
                stem = f"{OUT}/vectors/{name}_{k}"
                test[name][at].tofile(f"{stem}.rgb")                     # 48 x 320 x 3 bytes, row by row
                reference(test[name][at]).tofile(f"{stem}.out")          # 10 slots x 11 bytes
    np.savez(f"{OUT}/reader_uint8_out.npz", **out)


def score():
    import torch
    import train as t
    from read import confidence, SURE

    def reading(prob, rule):
        pos = t.wheels(prob[None])[0]
        return rule(pos), confidence(prob, len(pos))

    out = np.load(f"{OUT}/reader_uint8_out.npz")
    test = np.load(f"{OUT}/reader_test.npz")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, res = float_reader().to(device), {}
    for name in out.files:
        rule = t.nearest if name == "test_kaggle" else t.decode
        with torch.no_grad():
            x = torch.from_numpy(test[name]).permute(0, 3, 1, 2).float() / 255     # MeterNet does x * 2 - 1 itself
            floats = torch.cat([model(x[i:i + 256].to(device)).softmax(-1).cpu() for i in range(0, len(x), 256)])
        got = {"float": [reading(p, rule) for p in floats],
               "uint8": [reading(p, rule) for p in torch.from_numpy(out[name].astype(np.float32) / 256)]}
        r = res[name] = {"same_as_float": round(float(np.mean([a[0] == b[0] for a, b in zip(*got.values())])), 4)}
        if name != "agree":
            truth = [str(v) for v in t.load(name)[2]]
            for kind, readings in got.items():
                r[kind] = t.score(name, [d for d, _ in readings], truth)
                flagged = np.array([sure < SURE for _, sure in readings])
                ok = np.array([t.score(name, [d], [v])["whole"] == 1 for (d, _), v in zip(readings, truth)])
                r[kind]["flagged"] = round(float(flagged.mean()), 4)
                r[kind]["wrong_unflagged"] = round(float((~ok[~flagged]).mean()), 4)
        print(name, json.dumps(r), flush=True)
    for name, _ in VECTORS:
        for path in sorted(p for p in os.listdir(f"{OUT}/vectors") if p.startswith(name) and p.endswith(".out")):
            prob = torch.from_numpy(np.fromfile(f"{OUT}/vectors/{path}", np.uint8).reshape(10, -1) / 256).float()
            digits, sure = reading(prob, t.decode)
            with open(f"{OUT}/vectors/{path[:-4]}.txt", "w", encoding="ascii", newline="\n") as h:
                h.write(f"{digits} {sure:.3f}\n")
    with open(f"{OUT}/results.json", "w") as h:
        json.dump(res, h, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "convert", "score"])
    {"prepare": prepare, "convert": convert, "score": score}[ap.parse_args().step]()
