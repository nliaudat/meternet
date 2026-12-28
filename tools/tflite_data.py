"""The meternet:dev half of the TFLite export: what goes in, and the scores of what comes out.

    docker compose run --rm meternet python tools/tflite_data.py prepare
    docker compose run --rm tflite  python tools/tflite_export.py
    docker compose run --rm meternet python tools/tflite_data.py score

prepare writes, in work/tflite/: one ONNX per network (input already in [-1, 1], as in
tools/quantize.py), calibration windows from training data only, and test windows as uint8 pixels.
"""
import argparse, csv, json, math, os, sys, time
import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as t
import quantize as q
import finder as f
import finder_box as fb
import updown as ud
from reading import bad_outlines, right

OUT = "work/tflite"
READER = "work/runs/attention_clean_s1"
FINDER = "work/runs/finder_clean_s2/last.pt"
READER_SETS = ("own_recent", "test_kaggle", "test_scut", "test_wmeter")
UPDOWN_SETS = (("own_recent", 6), ("test_scut", 2), ("test_wmeter", 1), ("test_dryad5", 2), ("test_dryad6", 1))
AGREE = 2000


class ReaderOut(nn.Module):
    """The reader for one window, with the attention queries worked out beforehand.

    They do not depend on the image, and onnx2tf fails on a Reshape of such a constant.
    """

    def __init__(self, m):
        super().__init__()
        self.b, self.h = m.backbone, m.head
        h = self.h
        with torch.no_grad():
            q = h.q(h.query)
        self.register_buffer("q", q.reshape(1, q.shape[1], h.heads, -1).transpose(1, 2))

    def forward(self, x):
        h = self.h
        f = self.b.collapse(self.b.net(x)).reshape(1, self.b.dim, 80)
        f = (f + h.context(f)).transpose(1, 2) + h.position
        w, d = f.shape[1], f.shape[2]
        k, v = (p.reshape(1, w, h.heads, d // h.heads).transpose(1, 2) for p in (h.k(f), h.v(f)))
        a = torch.softmax(self.q @ k.transpose(-1, -2) / math.sqrt(d // h.heads), dim=-1)
        y = (a @ v).transpose(1, 2).reshape(1, self.q.shape[2], d)
        y = h.norm1(h.query + h.o(y))
        return h.out(h.norm2(y + h.ffn(y)))


class UpDownOut(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m.net(x)[:, :1]


class FinderOut(nn.Module):
    """BoxFinder without its own x * 2 - 1 (there is none in forward to skip: the stages are called here)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        s, feats = self.m, []
        for stage in (s.d1, s.d2, s.d3, s.d4, s.d5):
            x = stage(x)
            feats.append(x)
        y = s.lat[4](feats[4])
        for i in (3, 2, 1, 0):
            y = s.lat[i](feats[i]) + nn.functional.interpolate(y, scale_factor=2.0, mode="nearest")
            if i == 1:
                box = s.box(y)
        return s.head(y), box


def pixels(x):
    """Stored windows (n,56,352,3) -> the uint8 (n,48,320,3) a camera pipeline would hand the network."""
    out = []
    for i in range(0, len(x), 512):
        b = t.augment(torch.from_numpy(np.array(x[i:i + 512])).permute(0, 3, 1, 2), False)
        out.append((b * 255).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy())
    return np.concatenate(out)


def agree_pick():
    return np.linspace(3, len(t.load("public_train")[1]) - 4, AGREE).astype(int)


def prepare(only_models=False):
    def export(model, size, name, outputs):
        torch.onnx.export(model.eval(), torch.zeros(1, 3, *size), f"{OUT}/{name}.onnx", input_names=["image"],
                          output_names=outputs, opset_version=18, dynamo=False)

    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(0)
    reader = t.MeterNet("attention", 1.0).eval()
    reader.load_state_dict(torch.load(f"{READER}/last.pt", map_location="cpu", weights_only=False)["model"])
    with torch.no_grad():
        x = torch.rand(1, 3, 48, 320) * 2 - 1
        gap = (ReaderOut(reader)(x) - q.Centred(reader)(x)).abs().max().item()
    assert gap < 1e-4, f"ReaderOut differs from the reader by {gap}"
    export(ReaderOut(reader), (48, 320), "reader", ["digits"])
    export(UpDownOut(ud.load("cpu")), (48, 320), "updown", ["down"])
    model = fb.BoxFinder()
    model.load_state_dict(torch.load(FINDER, map_location="cpu"))
    export(FinderOut(model), (256, 256), "finder", ["heat", "box"])
    if only_models:
        return

    calib = torch.cat(q.calibration(512, "cpu")).permute(0, 2, 3, 1).numpy()
    np.save(f"{OUT}/reader_calib.npy", calib)
    np.save(f"{OUT}/updown_calib.npy", calib)
    rng, data = np.random.default_rng(0), []
    for split in ("train", f.cache("full"), f.cache("near")):
        a = np.load(f"{f.PREP}/{split}_x.npy", mmap_mode="r")
        data += [np.array(a[i], np.float32) / 127.5 - 1 for i in rng.choice(len(a), 170, replace=False)]
    np.save(f"{OUT}/finder_calib.npy", np.stack(data))

    test = {name: pixels(t.load(name)[0]) for name in READER_SETS}
    test["agree"] = pixels(t.load("public_train")[0][agree_pick()])
    np.savez(f"{OUT}/reader_test.npz", **test)
    both = {}
    for name, step in UPDOWN_SETS:
        w = pixels(t.load(name)[0][::step])
        both[name] = np.concatenate([w, w[:, :, ::-1]])            # as it is, then turned left to right
    np.savez(f"{OUT}/updown_test.npz", **both)
    print("written to", OUT)


def score():
    res = {}
    model = t.MeterNet("attention", 1.0)
    model.load_state_dict(torch.load(f"{READER}/last.pt", map_location="cpu", weights_only=False)["model"])
    floats = t.predictions(model, np.array(t.load("public_train")[0][agree_pick()]), "cpu")
    cold = sum(r["status"] == "anchor" and r["meter"] == "coldwater"
               for r in csv.DictReader(open("work/labels/labels.csv", encoding="utf8")))
    cut = cold - int(cold * 0.9)
    for kind in ("float32", "uint8"):
        out = np.load(f"{OUT}/reader_{kind}_out.npz")
        r = res[f"reader_{kind}"] = {}
        for name in READER_SETS:
            rule = t.nearest if name == "test_kaggle" else t.decode
            preds = [rule(p) for p in t.wheels(torch.from_numpy(out[name]).softmax(-1))]
            truth = [str(v) for v in t.load(name)[2]]
            r[name] = t.score(name, preds, truth)
            if name == "own_recent":
                r["own_recent_cold"] = t.score(name, preds[:cut], truth[:cut])
                r["own_recent_hot"] = t.score(name, preds[cut:], truth[cut:])
        preds = [t.decode(p) for p in t.wheels(torch.from_numpy(out["agree"]).softmax(-1))]
        r["agrees_with_float"] = round(float(np.mean([a == b for a, b in zip(preds, floats)])), 4)
        down = np.load(f"{OUT}/updown_{kind}_out.npz")
        u = res[f"updown_{kind}"] = {}
        for name, _ in UPDOWN_SETS:
            a, b = np.split(down[name][:, 0], 2)
            u[name] = round(float(np.mean(np.concatenate([a <= b, a <= b]))), 4)     # as upright() decides
    for k, v in res.items():
        print(k, json.dumps(v))
    with open(f"{OUT}/results.json", "w") as h:
        json.dump(res, h, indent=2)


def finder(kind):
    """Cuts made by the finder, read by the float reader, on every third Kaggle tuning photo.

    kind is "torch" (the float model here) or "float32" / "uint8" (the .tflite, run by
    `tflite_export.py serve <kind>` in the tflite container, which must be running).
    """
    from PIL import Image
    device = "cuda"
    d = f"{OUT}/serve_{kind}"

    def lite(x):
        np.save(f"{d}/part.npy", (x * 255).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy())
        os.replace(f"{d}/part.npy", f"{d}/ask_finder.npy")
        start = time.time()
        while not os.path.exists(f"{d}/answer.npz"):
            assert time.time() - start < 120, "no answer: is the serve container running?"
            time.sleep(0.005)
        with np.load(f"{d}/answer.npz") as a:
            out = tuple(torch.from_numpy(a[k]).permute(0, 3, 1, 2).to(device) for k in ("output_0", "output_1"))
        os.remove(f"{d}/answer.npz")
        return out

    if kind == "torch":
        net = fb.BoxFinder()
        net.load_state_dict(torch.load(FINDER, map_location="cpu"))
        net.to(device).eval()
    else:
        net = lite
    reader = t.MeterNet("attention", 1.0).to(device).eval()
    reader.load_state_dict(torch.load(f"{READER}/last.pt", weights_only=False)["model"])
    bad = bad_outlines()
    photos = [p for p in fb.kaggle(False) if p[0] not in bad][::3]
    cuts = []
    with torch.no_grad():
        for _, im, _, _ in photos:
            r = fb.find(net, im, device)
            cuts.append(np.zeros((f.p.H, f.p.W, 3), np.uint8) if r is None else np.array(f.cut(im, r)))
    ok = [right(a, p[3]) for a, p in zip(t.predictions(reader, np.stack(cuts), device, t.nearest), photos)]
    res = {"right": round(float(np.mean(ok)), 4), "n": len(ok)}
    print("finder", kind, json.dumps(res), flush=True)
    with open(f"{OUT}/finder_{kind}.json", "w") as h:
        json.dump(res, h)
    if kind != "torch":
        open(f"{d}/stop", "w").close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "models", "score", "finder"])
    ap.add_argument("kind", nargs="?", choices=["torch", "float32", "uint8"])
    args = ap.parse_args()
    if args.step == "finder":
        finder(args.kind)
    else:
        {"prepare": prepare, "models": lambda: prepare(True), "score": score}[args.step]()
