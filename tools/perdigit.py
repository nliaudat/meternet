"""Per-digit reader for the wheels the digit-box finder cuts out: a small CNN, 20 x 32 RGB, ten classes,
as digit_recognizer's models. Trains on data/ only.

    docker compose run --rm meternet python tools/perdigit.py prepare
    docker compose run --rm meternet python tools/perdigit.py train perdigit_s1
    docker compose run --rm meternet python tools/perdigit.py export perdigit_s1
    docker compose run --rm tflite  python tools/perdigit.py convert perdigit_s1
    docker compose run -d --rm tflite python tools/ssdyolo.py serve
    docker compose run --rm meternet python tools/perdigit.py test perdigit_s1

The crops are cut with the boxes digit-box finds (run digitbox_s3), labelled by the wheel box they match,
so training sees the boxes reading will give. The .tflite takes uint8 RGB (32 x 20) and gives ten uint8
probabilities. A whole reading counts with the last wheel allowed to be one off (strict kept beside it).
`export` also writes work/perdigit/<run name>_signed.onnx, the graph to publish as models/perdigit.onnx
(input [-1, 1]).
Writes work/prepared/perdigit/, work/perdigit/ and work/runs/<run name>/.
"""
import argparse, json, math, os, sys, time
from multiprocessing import Pool
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PREP, OUT = "work/prepared/perdigit", "work/perdigit"
BOXES = "digitbox_s3"
ROOM = 1.4                      # a stored crop covers this many box sides
SW, SH = 56, 90                 # stored crop
W, H = 20, 32                   # network input


def convert(name):
    """ONNX to a uint8 .tflite, as tflite_uint8.convert does (no torch in this container)."""
    os.environ["TF_ENABLE_XNNPACK"] = "0"
    import shutil
    import tensorflow as tf
    import onnx2tf
    import tflite_export                # noqa: F401  stops onnx2tf fetching its sample photos

    saved, path = f"{OUT}/{name}_saved", f"{OUT}/{name}_uint8.tflite"
    shutil.rmtree(saved, ignore_errors=True)
    onnx2tf.convert(input_onnx_file_path=f"{OUT}/{name}.onnx", output_folder_path=saved,
                    output_signaturedefs=True, not_use_onnxsim=True, non_verbose=True)
    calib = np.load(f"{OUT}/{name}_calib.npy")          # uint8 crops (n, 32, 20, 3)
    c = tf.lite.TFLiteConverter.from_saved_model(saved)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = lambda: ([calib[i:i + 1].astype(np.float32) / 255] for i in range(len(calib)))
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    c.inference_input_type = c.inference_output_type = tf.uint8
    c.experimental_new_quantizer = True
    with open(path, "wb") as h:
        h.write(c.convert())
    shutil.rmtree(saved)
    it = tf.lite.Interpreter(model_path=path)
    it.allocate_tensors()
    left = [d["name"] for d in it.get_tensor_details() if d["dtype"] == np.float32]
    assert not left, f"not full integer: {left[:5]}"
    fmt = [[d["shape"].tolist(), d["dtype"].__name__, float(d["quantization"][0]), int(d["quantization"][1])]
           for d in it.get_input_details() + it.get_output_details()]
    print("FORMAT", os.path.getsize(path), "bytes, input then output", json.dumps(fmt))


if __name__ == "__main__" and sys.argv[1:2] == ["convert"]:
    convert(sys.argv[2])
    sys.exit()


import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import digitbox as d
import onepass as o
import prepare as p
import train as t
from model import Inverted, conv
from reading import kaggle_digits, right


# ---- crops -----------------------------------------------------------------
def cut(im, x, y, w, h, a):
    """The (SH, SW, 3) crop of one wheel: ROOM box sides, turned level (a: direction of the row)."""
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    c, q, r = np.array([x, y]), u * w * ROOM / 2, v * h * ROOM / 2
    quad = np.concatenate([c - q - r, c - q + r, c + q + r, c + q - r])
    big = im.transform((2 * SW, 2 * SH), Image.QUAD, tuple(quad), Image.BILINEAR)
    return np.array(big.resize((SW, SH), Image.BOX))


class Squares(Dataset):
    """Each record's photo as digit-box sees it (d.detect's padding)."""

    def __init__(self, rows, size):
        self.rows, self.size = rows, size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i][0]
        im = p.turned_picture(r["path"], r["turn"]).convert("RGB")
        k = self.size / max(im.size)
        small = im.resize((max(round(im.width * k), 1), max(round(im.height * k), 1)), Image.BILINEAR)
        square = Image.new("RGB", (self.size, self.size), (127, 127, 127))
        square.paste(small, (0, 0))
        return torch.from_numpy(np.array(square)).permute(2, 0, 1), k, i


def cut_matched(job):
    """Crops and digits of one record: every labelled wheel digit-box found."""
    r, got = job
    im = p.turned_picture(r["path"], r["turn"]).convert("RGB")
    crops, digits, used = [], [], set()
    for wheel in r["digits"]:
        if wheel["quad"] is None or wheel["value"] is None or len(got) == 0:
            continue
        q = np.array(wheel["quad"], float)
        centre = q.mean(0)
        side = min(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0]))
        away = np.linalg.norm(got[:, :2] - centre, axis=1)
        n = int(away.argmin())
        if away[n] > 0.5 * side or n in used:
            continue
        used.add(n)
        crops.append(cut(im, *got[n, :5]))
        digits.append(int(wheel["value"]) % 10)
    return crops, digits


def prepare(device, workers, size=416):
    if os.path.exists(f"{PREP}/index.npz"):
        print(f"{PREP} is already there", flush=True)
        return
    os.makedirs(PREP, exist_ok=True)
    rows = [r for name in o.PHOTOS + o.WINDOWS for r in o.rows(name)]
    box = d.load(BOXES, device)
    found = [None] * len(rows)
    with torch.no_grad():
        for n, (x, k, at) in enumerate(DataLoader(Squares(rows, size), 64, num_workers=workers)):
            heat, b = box(x.to(device).float() / 255)
            heat, b = heat.float().cpu(), b.float().cpu()
            for j, i in enumerate(at.tolist()):
                got = d.peaks(heat[j], b[j], 0.3)
                got[:, :4] /= float(k[j])
                found[i] = got
            if n % 100 == 0:
                print("found", min((n + 1) * 64, len(rows)), "of", len(rows), flush=True)
    digits, held, window, labelled = [], [], [], 0
    with Pool(workers) as pool, open(f"{PREP}/crops.bin", "wb") as out:
        for n in range(0, len(rows), 2000):
            jobs = [(r, found[i]) for i, (r, _) in enumerate(rows[n:n + 2000], n)]
            for (r, w), (crops, got) in zip(rows[n:n + 2000], pool.map(cut_matched, jobs, chunksize=8)):
                labelled += sum(q["quad"] is not None and q["value"] is not None for q in r["digits"])
                for c in crops:
                    out.write(c.tobytes())
                digits += got
                held += [t.held(r["group"])] * len(got)
                window += [w] * len(got)
            print("cut", min(n + 2000, len(rows)), "of", len(rows), flush=True)
    np.savez(f"{PREP}/index.tmp.npz", digit=digits, held=held, window=window)
    os.replace(f"{PREP}/index.tmp.npz", f"{PREP}/index.npz")          # written last: marks "done"
    print(f"wheels: {len(digits)} found and cut of {labelled} labelled", flush=True)


def stored():
    with np.load(f"{PREP}/index.npz") as i:
        digit, held, window = i["digit"], i["held"], i["window"]
    crops = np.fromfile(f"{PREP}/crops.bin", np.uint8).reshape(-1, SH, SW, 3)
    return torch.from_numpy(crops), torch.from_numpy(digit).long(), held, window


# ---- model -----------------------------------------------------------------
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            conv(3, 24, 3, 1),
            Inverted(24, 32, 2, expand=2), Inverted(32, 32, expand=3),
            Inverted(32, 64, 2, expand=3), Inverted(64, 64, expand=3), Inverted(64, 64, expand=3),
            Inverted(64, 96, 2, expand=3), conv(96, 32, 1))
        self.head = nn.Linear(32 * 4 * 3, 10)

    def forward(self, x):
        """x (b, 3, 32, 20) in [0, 1] -> logits."""
        return self.head(F.dropout(self.body(x * 2 - 1).flatten(1), 0.2, self.training))


def render(x, margin, jitter=False):
    """Stored crops (b, 3, SH, SW) in [0, 1] -> network inputs covering `margin` box sides."""
    b, device = len(x), x.device

    def some(amount):
        return (torch.rand(b, device=device) * 2 - 1) * (amount if jitter else 0.0)

    sx = margin / ROOM * (1 + some(0.15))
    sy = margin / ROOM * (1 + some(0.15))
    turn = some(math.radians(8))
    c, s = torch.cos(turn), torch.sin(turn)
    theta = torch.stack([torch.stack([c * sx, -s * sy * SH / SW, some(0.10) * 2 / ROOM], 1),
                         torch.stack([s * sx * SW / SH, c * sy, some(0.08) * 2 / ROOM], 1)], 1)
    grid = F.affine_grid(theta, (b, 3, 2 * H, 2 * W), align_corners=False)
    return F.avg_pool2d(F.grid_sample(x, grid, padding_mode="border", align_corners=False), 2)


def disturb(x):
    """Light, colour, blur and noise."""
    b, device = len(x), x.device

    def rand(*shape):
        return torch.rand(b, *shape, device=device)

    gray = x.mean(1, keepdim=True)
    x = torch.where(rand(1, 1, 1) < 0.15, gray.expand_as(x), x)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * (0.5 + rand(1, 1, 1)) + mean + (rand(1, 1, 1) - 0.5) * 0.4
    x = (x * (0.85 + 0.3 * rand(3, 1, 1))).clamp(0, 1)
    soft = F.interpolate(F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False),
                         size=x.shape[-2:], mode="bilinear", align_corners=False)
    x = torch.where(rand(1, 1, 1) < 0.25, soft, x)
    return (x + torch.randn_like(x) * rand(1, 1, 1) * 0.04).clamp(0, 1)


def floats(x, device):
    return x.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255


@torch.no_grad()
def accuracy(model, crops, digit, keep, device):
    good = 0
    for i in range(0, len(keep), 1024):
        at = keep[i:i + 1024]
        got = model(render(floats(crops[at], device), 1.0)).argmax(1)
        good += int((got.cpu() == digit[at]).sum())
    return good / max(len(keep), 1)


def train(name, epochs, batch, seed, device):
    out = f"work/runs/{name}"
    if os.path.exists(f"{out}/last.pt"):
        raise SystemExit(f"{out} already holds a model")
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(seed)
    crops, digit, held, window = stored()
    keep, check = torch.from_numpy(np.flatnonzero(~held)), torch.from_numpy(np.flatnonzero(held))
    w = window[~held]
    weights = torch.from_numpy(np.where(w, 0.3 / max(w.sum(), 1), 0.7 / max((~w).sum(), 1)))
    model = Net().to(device)
    print(f"parameters {sum(q.numel() for q in model.parameters()):,}  train {len(keep)}  held {len(check)}", flush=True)
    steps = len(keep) // batch
    opt = torch.optim.AdamW(model.parameters(), 4e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * steps, pct_start=0.05)
    for epoch in range(epochs):
        model.train()
        start, total = time.time(), 0.0
        order = keep[torch.multinomial(weights, steps * batch, replacement=True)]
        for i in range(steps):
            at = order[i * batch:(i + 1) * batch]
            x = disturb(render(floats(crops[at], device), 1.0, jitter=True))
            loss = F.cross_entropy(model(x), digit[at].to(device), label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        line = {"epoch": epoch + 1, "loss": round(total / steps, 4)}
        if (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            model.eval()
            line["held_digit"] = round(accuracy(model, crops, digit, check, device), 4)
        line["seconds"] = round(time.time() - start)
        print(json.dumps(line), flush=True)
        with open(f"{out}/log.jsonl", "a") as h:
            h.write(json.dumps(line) + "\n")
    torch.save(model.state_dict(), f"{out}/last.pt")


def load(name, device):
    model = Net().to(device).eval()
    model.load_state_dict(torch.load(f"work/runs/{name}/last.pt", map_location=device, weights_only=True))
    return model


def export(name):
    model = load(name, "cpu")
    os.makedirs(OUT, exist_ok=True)
    torch.onnx.export(nn.Sequential(model, nn.Softmax(-1)).eval(), torch.zeros(1, 3, H, W), f"{OUT}/{name}.onnx",
                      input_names=["image"], output_names=["digit"], opset_version=18, dynamo=False)
    class Signed(nn.Module):                                 # as published: input [-1, 1], logits
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, x):
            return self.model((x + 1) * 0.5)

    torch.onnx.export(Signed().eval(), torch.zeros(1, 3, H, W), f"{OUT}/{name}_signed.onnx",
                      input_names=["image"], output_names=["digit"], opset_version=18, dynamo=False)
    crops, _, held, _ = stored()
    at = np.random.default_rng(0).permutation(np.flatnonzero(held))[:1000]
    x = (render(floats(crops[at], "cpu"), 1.0) * 255).round().byte().permute(0, 2, 3, 1).numpy().copy()
    x[0, 0, 0], x[0, 0, 1] = 0, 255                      # the input range is exactly 0..1
    np.save(f"{OUT}/{name}_calib.npy", x)


# ---- test ------------------------------------------------------------------
def lenient(got, value):
    """Every digit the Kaggle value gives, the last of them allowed to be one off (9 and 0 are neighbours)."""
    want = kaggle_digits(value)
    n = len(want)
    return len(got) >= n and got[:n - 1] == want[:-1] and (int(got[n - 1]) - int(want[-1])) % 10 in (0, 1, 9)


def row_crops(box, im, size, two, device):
    """Stored-format crops of the row digit-box finds, left to right. two: with its second, close look."""
    got = d.two_looks(box, im, device, 0.3, size) if two else d.detect(box, im, device, 0.4, size)
    got = d.row_of(got)
    if len(got) == 0:
        return np.zeros((0, SH, SW, 3), np.uint8)
    a = math.atan2(np.sin(2 * got[:, 4]).sum(), np.cos(2 * got[:, 4]).sum()) / 2
    got = got[np.argsort(got[:, :2] @ (math.cos(a), math.sin(a)))]
    return np.stack([cut(im, x, y, w, h, a) for x, y, w, h in got[:, :4]])


def test(name, device):
    import ssdyolo as s
    box, model = d.load(BOXES, device), load(name, device)
    lite = f"{OUT}/{name}_uint8.tflite"

    def read(crops, margin, kind):
        """One digit string per picture."""
        ns = [len(c) for c in crops]
        x = render(floats(torch.from_numpy(np.concatenate(crops)), device), margin)
        if kind == "float":
            with torch.no_grad():
                best = torch.cat([model(x[i:i + 1024]) for i in range(0, len(x), 1024)]).argmax(1).cpu().numpy()
        else:
            x = (x * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            best = np.concatenate([s.ask(lite, x[i:i + 512])[0] for i in range(0, len(x), 512)]).argmax(1)
        ends = np.cumsum(ns)
        return ["".join(map(str, best[e - n:e])) for n, e in zip(ns, ends)]

    store = s.Stored()                      # the held-out photos ssdyolo's and the earlier comparison used
    ims, want = [], []
    for i in s.held_photos(store):
        w = store.wheels[i, :store.count[i]]
        a = store.tilt[i]
        w = w[np.argsort(w[:, :2] @ (math.cos(a), math.sin(a)))]
        im = store.photo(i)
        if abs(a) > math.pi / 4:
            im = im.rotate(round(math.degrees(a) / 90) * 90, expand=True)
        ims.append(im)
        want.append(w[:, 4])

    def exact(got, one_off):
        def ok(text, w):
            if len(text) != len(w):
                return False
            for n, v in enumerate(w):
                if v >= 0 and (int(text[n]) - int(v)) % 10 not in ((0, 1, 9) if one_off and n == len(w) - 1 else (0,)):
                    return False
            return True
        return float(np.mean([ok(g, w) for g, w in zip(got, want)]))

    res = {"held": {}}
    chosen = {}
    ways = {"320": (320, False), "416": (416, False), "416two": (416, True)}     # digit-box input and looks
    for size, way in ways.items():
        crops = [row_crops(box, im, *way, device) for im in ims]
        tried = {m: exact(read(crops, m, "float"), True) for m in (0.9, 1.0, 1.1)}
        chosen[size] = max(tried, key=tried.get)
        got = read(crops, chosen[size], "float")
        res["held"][size] = {"margin": chosen[size], "one_off": round(exact(got, True), 4),
                             "strict": round(exact(got, False), 4)}
        print("HELD", size, res["held"][size], {m: round(v, 4) for m, v in tried.items()}, flush=True)

    unseen = s.unseen_names()
    import finder_box as b
    photos = [(n, im, v) for final in (False, True) for n, im, _, v in b.kaggle(final)]
    tune = {n for n, _, _, _ in b.kaggle(False)}
    sets = {"kaggle_1046": [i for i, ph in enumerate(photos) if ph[0] in tune],
            "unseen_145": [i for i, ph in enumerate(photos) if ph[0] in unseen]}
    for size, way in ways.items():
        crops = [row_crops(box, ph[1], *way, device) for ph in photos]
        for kind in ("float", "uint8"):
            got = read(crops, chosen[size], kind)
            key = f"digitbox{size}_{kind}"
            res[key] = {k: {"one_off": round(float(np.mean([lenient(got[i], photos[i][2]) for i in v])), 4),
                            "strict": round(float(np.mean([right(got[i], photos[i][2]) for i in v])), 4)}
                        for k, v in sets.items()}
            print("RESULT", key, json.dumps(res[key]), flush=True)
    with open(f"{OUT}/{name}_results.json", "w") as h:
        json.dump(res, h, indent=2)
    open("work/ssdyolo/serve/stop", "w").close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("prepare", "train", "export", "convert", "test"))
    ap.add_argument("run", nargs="?")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.what == "prepare":
        return prepare(device, a.workers)
    if not a.run:
        ap.error("give a run name")
    if a.what == "train":
        train(a.run, a.epochs, a.batch, a.seed, device)
    elif a.what == "export":
        export(a.run)
    else:
        test(a.run, device)


if __name__ == "__main__":
    main()
