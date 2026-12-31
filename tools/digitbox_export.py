"""The digit-box network as ONNX, uint8 .tflite and ESP-DL int8, and a check of each against the float model.

    docker compose run --rm meternet python tools/digitbox_export.py prepare
    docker compose run --rm tflite  python tools/digitbox_export.py convert
    docker compose run --rm meternet python tools/digitbox_export.py score

Everything goes to work/digitbox_export/; copy digitbox.pt, digitbox.onnx, digitbox_uint8.tflite and
digitbox_esp32s3.espdl to models/. The input is 416 x 416: the photo's long side shrunk or grown to 416,
placed top left on grey (127). ONNX and ESP-DL take [-1, 1], the .tflite takes the pixels as they are.
Outputs are raw, on a 104 x 104 grid, as digitbox.peaks reads them: "heat" (1 channel, logits) and "box"
(6 channels: dx, dy, cos 2a, sin 2a, log w, log h, in cells).
"""
import argparse, json, os, shutil, sys
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RUN = "digitbox_s3"
OUT = "work/digitbox_export"
S = 416
LOWS = (0.3, 0.4)


def square(im):
    """The picture as digitbox.detect gives it to the network, and the factor it was scaled by."""
    from PIL import Image
    k = S / max(im.size)
    small = im.resize((max(round(im.width * k), 1), max(round(im.height * k), 1)), Image.BILINEAR)
    out = Image.new("RGB", (S, S), (127, 127, 127))
    out.paste(small, (0, 0))
    return np.array(out), k


def test_pictures():
    """(held fully boxed photos the settings were not picked on, unseen Kaggle photos), as digitbox.test."""
    import digitbox as d
    stored = d.Stored()
    rest = np.flatnonzero(stored.held & stored.full & ~stored.window)[1::2]
    return stored, rest, d.unseen_kaggle()


def prepare():
    import torch
    from torch import nn
    from esp_ppq import QuantizationSettingFactory
    from esp_ppq.api import espdl_quantize_onnx
    from esp_ppq.executor import TorchExecutor
    import digitbox as d

    class Centred(nn.Module):
        """DigitBox taking input already in [-1, 1]."""

        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            m, feats = self.m, []
            for stage in (m.d1, m.d2, m.d3, m.d4, m.d5):
                x = stage(x)
                feats.append(x)
            y = m.lat[3](feats[4])
            for i in (3, 2, 1):
                y = m.lat[i - 1](feats[i]) + nn.functional.interpolate(y, scale_factor=2.0, mode="nearest")
            return m.heat(y), m.box(y)

    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(0)
    model = d.load(RUN, "cpu")
    shutil.copyfile(f"work/runs/{RUN}/last.pt", f"{OUT}/digitbox.pt")
    centred = Centred(model).eval()
    x = torch.rand(1, 3, S, S)
    with torch.no_grad():
        assert all(torch.allclose(a, b, atol=1e-4) for a, b in zip(model(x), centred(x * 2 - 1)))
    torch.onnx.export(centred, torch.zeros(1, 3, S, S), f"{OUT}/digitbox.onnx", input_names=["photo"],
                      output_names=["heat", "box"], opset_version=18, dynamo=False)
    # for the .tflite, which takes pixels / 255 as the digit_recognizer models do
    torch.onnx.export(model, torch.zeros(1, 3, S, S), f"{OUT}/digitbox_01.onnx", input_names=["photo"],
                      output_names=["heat", "box"], opset_version=18, dynamo=False)

    # calibration: training photos only, half whole, half close round the counter as a second look is
    stored, rng = d.Stored(), np.random.default_rng(0)
    train = np.flatnonzero(~stored.held & ~stored.window & ~np.isin(stored.source, d.LEFT_OUT))
    calib = []
    for n, i in enumerate(rng.choice(train, 512, replace=False)):
        im = stored.photo(i)
        if n % 2:
            q = np.concatenate(d.truth(stored, i))
            lo, hi = q.min(0), q.max(0)
            side = int(max((hi - lo).max() * 1.8, 32))
            a, c = ((lo + hi) / 2 - side / 2).astype(int)
            im = im.crop((a, c, a + side, c + side))
        calib.append(square(im)[0])
    calib = np.stack(calib)
    calib[0, 0, 0], calib[0, 0, 1] = 0, 255                     # the input range is exactly 0..1
    np.save(f"{OUT}/calib.npy", calib)

    stored, rest, kaggle = test_pictures()
    looks = [square(stored.photo(i)) for i in rest] + [square(im) for _, im, _, _ in kaggle]
    np.save(f"{OUT}/test_x.npy", np.stack([x for x, _ in looks]))
    np.save(f"{OUT}/test_k.npy", np.array([k for _, k in looks]))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    centre = lambda a: torch.from_numpy(a.copy()).permute(2, 0, 1)[None].float().to(device) / 127.5 - 1
    data = [centre(a) for a in calib]
    graph = espdl_quantize_onnx(
        onnx_import_file=f"{OUT}/digitbox.onnx", espdl_export_file=f"{OUT}/digitbox_esp32s3.espdl",
        calib_dataloader=data, calib_steps=len(data), input_shape=[1, 3, S, S], target="esp32s3",
        num_of_bits=8, setting=QuantizationSettingFactory.espdl_setting(), device=device, error_report=False)
    run = TorchExecutor(graph, device=device)
    test = np.load(f"{OUT}/test_x.npy", mmap_mode="r")
    heat = np.zeros((len(test), 1, S // 4, S // 4), np.float16)
    box = np.zeros((len(test), 6, S // 4, S // 4), np.float16)
    with torch.no_grad():
        for n, a in enumerate(test):
            h, b = run(centre(np.array(a)))
            heat[n], box[n] = h[0].float().cpu().numpy(), b[0].float().cpu().numpy()
    np.savez(f"{OUT}/out_espdl.npz", heat=heat, box=box)


def convert():
    import tensorflow as tf
    import onnx2tf
    import tflite_export                    # noqa: F401  stops onnx2tf fetching its sample photos

    saved, path = f"{OUT}/saved", f"{OUT}/digitbox_uint8.tflite"
    shutil.rmtree(saved, ignore_errors=True)
    # as tools/tflite_uint8.py makes the other *_uint8 models
    onnx2tf.convert(input_onnx_file_path=f"{OUT}/digitbox_01.onnx", output_folder_path=saved,
                    output_signaturedefs=True, not_use_onnxsim=True, non_verbose=True)
    calib = np.load(f"{OUT}/calib.npy")
    c = tf.lite.TFLiteConverter.from_saved_model(saved)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = lambda: ([calib[i:i + 1].astype(np.float32) / 255] for i in range(len(calib)))
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    c.inference_input_type = c.inference_output_type = tf.uint8
    c.experimental_new_quantizer = True
    with open(path, "wb") as h:
        h.write(c.convert())
    shutil.rmtree(saved)

    it = tf.lite.Interpreter(model_path=path, num_threads=os.cpu_count())
    it.allocate_tensors()
    ops = {o["op_name"] for o in it._get_ops_details()}
    left = [d["name"] for d in it.get_tensor_details() if d["dtype"] == np.float32]
    assert "DIV" not in ops and not left, f"not full integer: DIV {'DIV' in ops}, float {left[:5]}"
    fmt = [[d["shape"].tolist(), d["dtype"].__name__, float(d["quantization"][0]), int(d["quantization"][1])]
           for d in it.get_input_details() + it.get_output_details()]
    print("FORMAT", os.path.getsize(path), "bytes, input then outputs", json.dumps(fmt), flush=True)

    test = np.load(f"{OUT}/test_x.npy", mmap_mode="r")
    at = it.get_input_details()[0]["index"]
    outs = {"heat" if d["shape"][-1] == 1 else "box": d for d in it.get_output_details()}
    got = {"heat": [], "box": []}
    for a in test:
        it.set_tensor(at, np.array(a)[None])
        it.invoke()
        for k, d in outs.items():
            scale, zero = d["quantization"]
            y = (it.get_tensor(d["index"])[0].astype(np.float32) - zero) * scale
            got[k].append(y.transpose(2, 0, 1).astype(np.float16))                  # to channels first
    np.savez(f"{OUT}/out_uint8.npz", **{k: np.stack(v) for k, v in got.items()})


def score():
    import torch
    import digitbox as d

    device = "cuda" if torch.cuda.is_available() else "cpu"
    stored, rest, kaggle = test_pictures()
    want = [d.truth(stored, i) for i in rest]
    test = np.load(f"{OUT}/test_x.npy", mmap_mode="r")
    scale = np.load(f"{OUT}/test_k.npy")
    model = d.load(RUN, device)
    heat, box = [], []
    with torch.no_grad():
        for n in range(0, len(test), 16):
            h, b = model(torch.from_numpy(np.array(test[n:n + 16])).permute(0, 3, 1, 2).to(device).float() / 255)
            heat += list(h.cpu().numpy())
            box += list(b.cpu().numpy())
    res = {}
    for kind in ("float", "uint8", "espdl"):
        if kind != "float":
            with np.load(f"{OUT}/out_{kind}.npz") as z:
                heat, box = z["heat"], z["box"]
        for low in LOWS:
            got = []
            for h, b, k in zip(heat, box, scale):
                g = d.peaks(torch.from_numpy(np.array(h, np.float32)), torch.from_numpy(np.array(b, np.float32)), low)
                g[:, :4] /= k
                got.append(g)
            a = d.score(got[:len(rest)], want)
            a3 = d.score(got[:len(rest)], want, 0.3)
            res[f"{kind}_{low}"] = {"held": a, "held_iou_0.3": a3, "kaggle": d.kaggle_score(kaggle, got[len(rest):])}
            print(kind, low, json.dumps(res[f"{kind}_{low}"]), flush=True)
    with open(f"{OUT}/results.json", "w") as h:
        json.dump(res, h, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "convert", "score"])
    {"prepare": prepare, "convert": convert, "score": score}[ap.parse_args().step]()
