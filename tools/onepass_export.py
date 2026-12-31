"""A trained tools/onepass.py detector as files for models/: .pt, .onnx and a uint8 .tflite.

    docker compose run --rm meternet python tools/onepass_export.py prepare <run name>
    docker compose run --rm tflite  python tools/onepass_export.py convert
    docker compose run -d --rm tflite python tools/onepass_export.py serve
    docker compose run --rm meternet python tools/onepass_export.py check <run name>

Everything goes to work/onepass/export/; copy onepass.pt, onepass.onnx and onepass_uint8.tflite to models/.
The outputs are the network's raw maps, as onepass.digits_found reads them. `check` compares the .onnx with
the run and reads the Kaggle photos never trained on with the run and with the .tflite.
"""
import argparse, json, os, shutil, sys, time
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT = "work/onepass/export"
TFLITE = f"{OUT}/onepass_uint8.tflite"


def interpreter(**kw):
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=TFLITE, **kw)
    it.allocate_tensors()
    return it


def invoke(it, image):
    """The two maps of one uint8 picture, dequantized: (160, 160, 10) and (160, 160, 4)."""
    it.set_tensor(it.get_input_details()[0]["index"], image[None])
    it.invoke()
    out = [(it.get_tensor(d["index"])[0].astype(np.float32) - d["quantization"][1]) * d["quantization"][0]
           for d in it.get_output_details()]
    return sorted(out, key=lambda y: -y.shape[-1])              # digits first, then boxes


def live_bytes(it):
    """Largest sum of tensors alive at one step (as tools/ssdyolo.py): a lower bound of the TFLite Micro arena."""
    ops = [o for o in it._get_ops_details() if o["op_name"] != "DELEGATE"]
    size = {d["index"]: int(np.prod(d["shape"])) * np.dtype(d["dtype"]).itemsize for d in it.get_tensor_details()}
    born = {d["index"]: 0 for d in it.get_input_details()}
    for n, o in enumerate(ops):
        for i in o["outputs"]:
            born[int(i)] = n
    dies = dict(born)
    for n, o in enumerate(ops):
        for i in o["inputs"]:
            if int(i) in born:
                dies[int(i)] = n
    for d in it.get_output_details():
        dies[d["index"]] = len(ops)
    return max(sum(size[i] for i in born if born[i] <= n <= dies[i]) for n in range(len(ops)))


def prepare(run):
    import torch
    from torch import nn
    from PIL import Image
    import onepass as o

    class Signed(nn.Module):
        """Takes pixel / 127.5 - 1, as the other .onnx files of models/ do."""

        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m((x + 1) / 2)

    size = json.load(open(f"work/runs/{run}/settings.json"))["size"]
    o.input_size(size)
    model = o.Detector().eval()
    model.load_state_dict(torch.load(f"work/runs/{run}/last.pt", map_location="cpu", weights_only=True))
    os.makedirs(OUT, exist_ok=True)
    shutil.copyfile(f"work/runs/{run}/last.pt", f"{OUT}/onepass.pt")
    for net, name in ((Signed(model).eval(), "onepass"), (model, "onepass_01")):      # _01: for `convert`
        torch.onnx.export(net, torch.zeros(1, 3, size, size), f"{OUT}/{name}.onnx", input_names=["image"],
                          output_names=["heat", "box"], opset_version=18, dynamo=False)

    def square(im):                                             # as onepass.look
        k = size / max(im.size)
        small = im.resize((max(round(im.width * k), 1), max(round(im.height * k), 1)), Image.BILINEAR)
        s = Image.new("RGB", (size, size), (127, 127, 127))
        s.paste(small, (0, 0))
        return np.array(s)

    stored = o.Stored()                                         # held-out photos, whole and close up
    rng = np.random.default_rng(0)
    calib = []
    for n, i in enumerate(rng.permutation(np.flatnonzero(stored.held))[:500]):
        im = stored.photo(i)
        w = stored.wheels[i, :stored.count[i]]
        if n % 2 and not stored.window[i]:
            lo, hi = (w[:, :2] - w[:, 2:4] / 2).min(0), (w[:, :2] + w[:, 2:4] / 2).max(0)
            side = float((hi - lo).max()) * 1.6
            cx, cy = (lo + hi) / 2
            a, b = int(cx - side / 2), int(cy - side / 2)
            im = im.crop((a, b, a + int(side), b + int(side)))
        calib.append(square(im))
    calib[0][0, 0], calib[0][0, 1] = 0, 255                      # the input range is exactly 0..1
    np.save(f"{OUT}/calib.npy", np.stack(calib))
    with torch.no_grad():                                       # for `check`: the run's own answer
        x = torch.from_numpy(calib[1]).permute(2, 0, 1)[None].float() / 255
        heat, box = model(x)
    np.savez(f"{OUT}/reference.npz", image=calib[1], heat=heat.numpy(), box=box.numpy())


def convert():
    os.environ["TF_ENABLE_XNNPACK"] = "0"
    import tensorflow as tf
    import onnx2tf, onnxruntime
    import tflite_export                # noqa: F401  stops onnx2tf fetching its sample photos

    with np.load(f"{OUT}/reference.npz") as r:                  # the .onnx against the run
        x = (r["image"].astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]
        got = onnxruntime.InferenceSession(f"{OUT}/onepass.onnx").run(["heat", "box"], {"image": x})
        off = [float(np.abs(a - r[k]).max()) for a, k in zip(got, ("heat", "box"))]
    print("ONNX largest difference from the run (heat, box):", off, flush=True)

    saved = f"{OUT}/saved"
    shutil.rmtree(saved, ignore_errors=True)
    onnx2tf.convert(input_onnx_file_path=f"{OUT}/onepass_01.onnx", output_folder_path=saved,
                    output_signaturedefs=True, not_use_onnxsim=True, non_verbose=True)
    calib = np.load(f"{OUT}/calib.npy")
    c = tf.lite.TFLiteConverter.from_saved_model(saved)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = lambda: ([calib[i:i + 1].astype(np.float32) / 255] for i in range(len(calib)))
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    c.inference_input_type = c.inference_output_type = tf.uint8
    c.experimental_new_quantizer = True
    with open(TFLITE, "wb") as h:
        h.write(c.convert())
    shutil.rmtree(saved)

    it = interpreter(experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    left = [d["name"] for d in it.get_tensor_details() if d["dtype"] == np.float32]
    assert not left, f"not full integer: {left[:5]}"
    fmt = [[d["shape"].tolist(), d["dtype"].__name__, float(d["quantization"][0]), int(d["quantization"][1])]
           for d in it.get_input_details() + it.get_output_details()]
    print("FORMAT", os.path.getsize(TFLITE), "bytes, input then outputs", json.dumps(fmt))
    print("live tensor bytes", live_bytes(it), "ops", sorted({v["op_name"] for v in it._get_ops_details()}), flush=True)


def serve():
    """Run the .tflite for `check`, which holds the photos but has no TensorFlow. Ends on serve/stop."""
    d = f"{OUT}/serve"
    os.makedirs(d, exist_ok=True)
    for f in ("stop", "ask.npy", "answer.npz"):
        if os.path.exists(f"{d}/{f}"):
            os.remove(f"{d}/{f}")
    it = interpreter(num_threads=os.cpu_count())
    while not os.path.exists(f"{d}/stop"):
        if not os.path.exists(f"{d}/ask.npy"):
            time.sleep(0.003)
            continue
        x = np.load(f"{d}/ask.npy")
        os.remove(f"{d}/ask.npy")
        np.savez(f"{d}/part.npz", *invoke(it, x))
        os.replace(f"{d}/part.npz", f"{d}/answer.npz")


def check(run):
    import torch
    import finder_box as b, onepass as o, prepare as p, train as t
    from reading import kaggle_digits, right

    d = f"{OUT}/serve"

    def lite(x):                                                # stands in for the torch model in o.read
        np.save(f"{d}/q.npy", (x[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy())
        os.replace(f"{d}/q.npy", f"{d}/ask.npy")
        start = time.time()
        while not os.path.exists(f"{d}/answer.npz"):
            if time.time() - start > 120:
                raise SystemExit("no answer: is the serve container running?")
            time.sleep(0.003)
        with np.load(f"{d}/answer.npz") as a:
            out = [torch.from_numpy(a[f"arr_{i}"]).permute(2, 0, 1)[None] for i in range(2)]
        os.remove(f"{d}/answer.npz")
        return out

    def lenient(got, value):                                    # the last wheel may be one off
        want = kaggle_digits(value)
        n = len(want)
        return len(got) >= n and got[:n - 1] == want[:-1] and (int(got[n - 1]) - int(want[-1])) % 10 in (0, 1, 9)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    o.input_size(json.load(open(f"work/runs/{run}/settings.json"))["size"])
    model = o.Detector().to(device).eval()
    model.load_state_dict(torch.load(f"work/runs/{run}/last.pt", map_location=device, weights_only=True))
    unseen = set()
    for r in p.records("kaggle_toloka"):
        key = r["group"] if r["group"].startswith("kaggle") else f"kaggle {r['group']}"
        if not p.usable(r) or t.held(key):
            unseen.add(r["image"].split("/")[-1])
    photos = [(im, v) for final in (False, True) for n, im, _, v in b.kaggle(final) if n in unseen]
    res = {"photos": len(photos)}
    for low in (0.15, 0.25):
        for kind, net, dev in (("float", model, device), ("uint8", lite, "cpu")):
            got = [o.read(net, im, dev, low, True) for im, _ in photos]
            for look, texts in zip(("one", "two"), zip(*got)):
                res[f"{kind}_{look}_{low}"] = [round(float(np.mean([ok(a, v) for a, (_, v) in zip(texts, photos)])), 4)
                                               for ok in (right, lenient)]
            print(kind, low, {k: v for k, v in res.items() if k.startswith(kind)}, flush=True)
    open(f"{d}/stop", "w").close()
    print("RESULT [strict, last wheel one off accepted]", json.dumps(res), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "convert", "serve", "check"])
    ap.add_argument("run", nargs="?")
    a = ap.parse_args()
    if a.step in ("prepare", "check"):
        if not a.run:
            ap.error("give a run name")
        {"prepare": prepare, "check": check}[a.step](a.run)
    else:
        {"convert": convert, "serve": serve}[a.step]()
