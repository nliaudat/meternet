"""Test model: one detector that finds every digit in the whole photo, instead of finder + up/down + reader.

    docker compose run --rm meternet python tools/onepass.py prepare
    docker compose run --rm meternet python tools/onepass.py train <run name> [--epochs 30] [--size 416]
    docker compose run --rm meternet python tools/onepass.py test <run name> [--sizes 416 640]
    docker compose run --rm meternet python tools/onepass.py read <run name> photo.jpg ... [--sizes 1024]

A centre-point detector: at every fourth pixel, a score for each digit 0-9, the box size and the exact
centre. The digits found in one row, left to right, are the reading. It reads upright photos (tilted by
up to about 45 degrees), not upside-down ones, and gives whole digits, no wheel positions.

Trains on every picture of data/train with digit boxes (labels.jsonl): annotated photos, and windows
whose boxes are equal parts. The prepared pictures are kept next to each dataset, in
data/train/<name>/prepared/boxes640/, for any detector to reuse. Else writes only work/onepass/ and
work/runs/<run name>/, and refuses a run name that already holds a model. Study: docs/one_pass.md.
"""
import argparse, hashlib, io, json, math, os, sys, time
from multiprocessing import Pool
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prepare as p
import train as t
from model import Inverted, MeterNet, conv
from reading import right

CACHE = "prepared/boxes640"        # the prepared pictures of one dataset, in its own folder
S, STRIDE = 416, 4                 # network input, and pixels per output cell
M = S // STRIDE
LONG = 640                         # stored photos are no larger than this
MOST = 16                          # wheels kept per photo


# ---- data ------------------------------------------------------------------
# boxes drawn by an annotator, and windows whose boxes are the window cut into equal wheels
PHOTOS = p.ROBOFLOW + ("lquintero07",)
WINDOWS = ("scut_wmn", "dryad_wordwheel", "UFPR-AMR", "WMeter5K", "badger55")


def rows(name):
    """Every record of one dataset with a digit box, as (record, window set). No copies of Kaggle test
    photos, nothing excluded or doubted, and not Dryad's test split, which stays a test."""
    copies = p.test_copies()
    out, kept = [], 0
    for r in p.records(name):
        if ("exclude" in r or "doubt" in r or r["path"] in copies or not any(d["quad"] for d in r["digits"])
                or (name == "dryad_wordwheel" and r.get("split") == "test")):
            continue
        kept += 1
        if name == "badger55" and kept % 5:        # one meter, one view: a fifth is plenty
            continue
        out.append((r, name in WINDOWS))
    return out


def one(item):
    """(JPEG, wheels [cx, cy, w, h, digit or -1], tilt in radians, ignore quad) of one record.

    The ignore quad is zero where every wheel is boxed. Elsewhere unboxed wheels may sit beside the
    boxed ones, and that strip must not be taught as "no digit here"."""
    r, _ = item
    im = p.turned_picture(r["path"], r["turn"])
    k = min(1.0, LONG / max(im.size))
    if k < 1:
        im = im.resize((round(im.width * k), round(im.height * k)), Image.BILINEAR)
    wheels, corners = [], []
    for d in [d for d in r["digits"] if d["quad"]][:MOST]:
        q = np.array(d["quad"], float) * k
        corners.append(q)
        wheels.append([*q.mean(0), np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0]),
                       -1 if d["value"] is None else d["value"]])
    wheels, corners = np.array(wheels, np.float32), np.concatenate(corners)
    if r["counter"]:
        c = np.array(r["counter"]["quad"], float)
        way = c[1] - c[0] + c[2] - c[3]
    else:                                                       # the line through the boxes
        way = np.linalg.svd(wheels[:, :2] - wheels[:, :2].mean(0), full_matrices=False)[2][0]
        way = -way if way[0] < 0 else way
        if len(wheels) < 2:
            way = np.array([1.0, 0.0])
    tilt = math.atan2(way[1], way[0])
    u = np.array([math.cos(tilt), math.sin(tilt)])              # along the row, and across it
    v = np.array([-u[1], u[0]])
    for n, q in enumerate(corners.reshape(-1, 4, 2)):           # width is the side that runs along the row:
        if abs((q[1] - q[0]) @ u) < abs((q[1] - q[0]) @ v):     # image-aligned boxes on a sideways photo
            wheels[n, 2:4] = wheels[n, [3, 2]]
    ignore = np.zeros((4, 2), np.float32)
    if not r["wheels"]:
        a, b = corners @ u, corners @ v
        lo, hi = a.min() - 0.8 * np.ptp(a), a.max() + 0.8 * np.ptp(a)
        top, low = b.min() - 0.3 * np.ptp(b), b.max() + 0.3 * np.ptp(b)
        ignore = np.array([u * x + v * y for x, y in ((lo, top), (hi, top), (hi, low), (lo, low))], np.float32)
    packed = io.BytesIO()
    im.save(packed, "JPEG", quality=95)
    return packed.getvalue(), wheels, tilt, ignore


def stamp(name):
    """Changes with anything a dataset's prepared pictures depend on, apart from the pictures themselves."""
    h = hashlib.sha1(repr((1, LONG, MOST)).encode())            # 1: the version of one()
    h.update("\n".join(sorted(p.test_copies())).encode())
    with open(f"data/train/{name}/labels.jsonl", "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def built(name):
    index = f"data/train/{name}/{CACHE}/index.npz"
    if not os.path.exists(index):
        return False
    with np.load(index) as i:
        return str(i["stamp"]) == stamp(name)


def save(name, todo, results):
    """photos.bin (JPEGs end to end) and index.npz of one dataset from one() of each of its rows()."""
    out = f"data/train/{name}/{CACHE}"
    os.makedirs(out, exist_ok=True)
    mine = f"{out}/{os.getpid()}"                              # two runs may build at once
    wheels = np.zeros((len(todo), MOST, 5), np.float32)
    start, count, tilt, ignore = [0], [], [], []
    with open(f"{mine}.bin", "wb") as f:
        for i, (x, w, a, q) in enumerate(results):
            f.write(x)
            start.append(start[-1] + len(x))
            wheels[i, :len(w)] = w
            count.append(len(w))
            tilt.append(a)
            ignore.append(q)
    np.savez(f"{mine}.npz", start=start, count=count, tilt=tilt, wheels=wheels, ignore=ignore,
             held=np.array([t.held(r["group"]) for r, _ in todo]), image=[r["image"] for r, _ in todo],
             stamp=stamp(name))
    os.replace(f"{mine}.bin", f"{out}/photos.bin")
    os.replace(f"{mine}.npz", f"{out}/index.npz")               # written last: marks "done"
    print(f"{out}: {len(todo)} photos, {start[-1] / 1e9:.2f} GB", flush=True)


def prepare():
    """Build what is missing or out of date."""
    todo = [name for name in PHOTOS + WINDOWS if not built(name)]
    if not todo:
        return
    with Pool(6) as pool:
        for name in todo:
            r = rows(name)
            parts = (pool.map(one, r[n:n + 500], chunksize=8)    # in parts: results must not pile up in memory
                     for n in range(0, len(r), 500))
            save(name, r, (x for part in parts for x in part))


class Stored:
    """The prepared pictures of every dataset, as one list."""

    def __init__(self):
        prepare()
        parts = []
        for name in PHOTOS + WINDOWS:
            with np.load(f"data/train/{name}/{CACHE}/index.npz") as i:
                parts.append({k: i[k] for k in ("start", "count", "tilt", "wheels", "held", "ignore")})
        for k in ("count", "tilt", "wheels", "held", "ignore"):
            setattr(self, k, np.concatenate([q[k] for q in parts]))
        sizes = [len(q["count"]) for q in parts]
        self.window = np.repeat([name in WINDOWS for name in PHOTOS + WINDOWS], sizes)
        self.source = np.repeat(np.arange(len(parts)), sizes)
        self.start = np.concatenate([q["start"][:-1] for q in parts])
        self.end = np.concatenate([q["start"][1:] for q in parts])
        self.bytes = {}

    def photo(self, i):
        s = int(self.source[i])
        if s not in self.bytes:
            self.bytes[s] = np.memmap(f"data/train/{(PHOTOS + WINDOWS)[s]}/{CACHE}/photos.bin", np.uint8, "r")
        return Image.open(io.BytesIO(self.bytes[s][self.start[i]:self.end[i]].tobytes())).convert("RGB")


def targets(wheels, ignore=None):
    """Heat map (10, M, M), where it counts (M, M), box values (4, M, M) and where they count (M, M).

    wheels: [cx, cy, w, h, digit, whole] in pixels of the S x S input. ignore: a quad not to judge."""
    heat = np.zeros((10, M, M), np.float32)
    care = np.ones((M, M), np.float32)
    if ignore is not None:
        seen = Image.new("L", (M, M), 1)
        ImageDraw.Draw(seen).polygon([tuple(v) for v in (ignore / STRIDE).tolist()], fill=0)
        care = np.array(seen, np.float32)
        for cx, cy, w, h, _, _ in wheels:                       # the boxed wheels themselves are judged
            x0, y0, x1, y1 = (int(round(v / STRIDE)) for v in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
            care[max(y0, 0):max(y1 + 1, 0), max(x0, 0):max(x1 + 1, 0)] = 1
    box = np.zeros((4, M, M), np.float32)
    at = np.zeros((M, M), np.float32)
    yy, xx = np.mgrid[0:M, 0:M].astype(np.float32)
    for cx, cy, w, h, digit, whole in wheels:
        x, y = cx / STRIDE - 0.5, cy / STRIDE - 0.5
        i, j = int(round(x)), int(round(y))
        if not (0 <= i < M and 0 <= j < M):
            continue
        sigma = max(min(w, h) / STRIDE / 5, 0.7)
        d2 = (xx - x) ** 2 + (yy - y) ** 2
        if digit < 0 or not whole:                             # a wheel with no digit, or cut by the edge
            care[d2 <= (max(w, h) / STRIDE / 2) ** 2] = 0
            continue
        blob = np.exp(-((xx - i) ** 2 + (yy - j) ** 2) / (2 * sigma ** 2))
        heat[int(digit)] = np.maximum(heat[int(digit)], blob)
        for v in range(max(j - 1, 0), min(j + 2, M)):
            for u in range(max(i - 1, 0), min(i + 2, M)):
                box[:, v, u] = x - u, y - v, math.log(max(w, 1) / STRIDE), math.log(max(h, 1) / STRIDE)
                at[v, u] = 1
    return heat, care, box, at


class Train(Dataset):
    """Each photo turned to a new tilt and seen whole or close up. Never mirrored: digits have one way."""

    def __init__(self, stored, keep):
        self.s, self.keep = stored, keep

    def __len__(self):
        return len(self.keep)

    def __getitem__(self, n):
        i = self.keep[n]
        rng = np.random.default_rng(int(torch.randint(2 ** 31, (1,))))
        im = self.s.photo(i)
        w = self.s.wheels[i, :self.s.count[i]].astype(float)
        most = 45 if rng.random() < 0.15 else 20
        turn = math.radians(rng.uniform(-most, most)) - self.s.tilt[i]      # clockwise, in the picture
        row = w[:, :2].mean(0)
        length = np.ptp(w[:, :2] @ (math.cos(self.s.tilt[i]), math.sin(self.s.tilt[i]))) + np.median(w[:, 2])
        if not self.s.window[i] and rng.random() < 0.5:         # the whole photo
            scale = S / max(im.size) * math.exp(rng.uniform(math.log(0.7), math.log(1.4)))
            look = np.array(im.size) / 2 + rng.uniform(-0.15, 0.15, 2) * max(im.size)
        else:                                                   # round the counter
            scale = S / (length * math.exp(rng.uniform(math.log(1.2), math.log(3.5))))
            look = row + rng.uniform(-0.3, 0.3, 2) * length
        stretch = math.exp(rng.uniform(-0.15, 0.15))
        c, s = math.cos(turn), math.sin(turn)
        m = np.diag([scale * stretch, scale / stretch]) @ np.array([[c, -s], [s, c]])   # photo -> input
        back = np.linalg.inv(m)
        o = look - back @ (S / 2, S / 2)
        fill = tuple(int(v) for v in rng.integers(0, 256, 3))
        view = im.transform((S, S), Image.Transform.AFFINE,
                            (back[0, 0], back[0, 1], o[0], back[1, 0], back[1, 1], o[1]),
                            Image.Resampling.BILINEAR, fillcolor=fill)
        centre = (w[:, :2] - look) @ m.T + S / 2
        size = w[:, 2:4] * scale * (stretch, 1 / stretch)
        half = size.min(1, keepdims=True) * 0.3
        whole = ((centre > half) & (centre < S - half)).all(1)
        new = np.concatenate([centre, size, w[:, 4:5], whole[:, None]], 1)
        x = torch.from_numpy(np.array(view)).permute(2, 0, 1)
        ignore = None
        if self.s.ignore[i].any():
            ignore = (self.s.ignore[i] - look) @ m.T + S / 2
        return (x, *map(torch.from_numpy, targets(new, ignore)))


def colours(x):
    """Light, contrast, colour cast, blur and noise, on the GPU."""
    n, dev = len(x), x.device
    u = lambda lo, hi: torch.empty(n, 1, 1, 1, device=dev).uniform_(lo, hi)
    x = x.float() / 255
    x = x.clamp(1e-4, 1) ** torch.exp(u(-0.5, 0.6))
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * u(0.6, 1.4) + mean * u(0.5, 1.3)
    x = x * torch.empty(n, 3, 1, 1, device=dev).uniform_(0.8, 1.2)
    x = torch.where(u(0, 1) < 0.3, F.avg_pool2d(x, 3, 1, 1), x)
    return (x + torch.randn_like(x) * u(0, 0.04)).clamp(0, 1)


# ---- model -----------------------------------------------------------------
class Detector(nn.Module):
    """The finder's layers, wider, with the digit maps at a quarter of the input."""

    def __init__(self):
        super().__init__()
        self.d1 = conv(3, 24, 3, 2)
        self.d2 = nn.Sequential(Inverted(24, 32, 2), Inverted(32, 32))
        self.d3 = nn.Sequential(Inverted(32, 56, 2), Inverted(56, 56), Inverted(56, 56))
        self.d4 = nn.Sequential(Inverted(56, 96, 2), Inverted(96, 96), Inverted(96, 96))
        self.d5 = nn.Sequential(Inverted(96, 128, 2), Inverted(128, 128))
        self.lat = nn.ModuleList(nn.Conv2d(c, 64, 1) for c in (32, 56, 96, 128))
        self.smooth = nn.ModuleList(conv(64, 64, 3, 1, 64) for _ in range(3))
        self.heat = nn.Sequential(conv(64, 64, 3, 1, 64), conv(64, 64, 1), nn.Conv2d(64, 10, 1))
        self.box = nn.Sequential(conv(64, 64, 3, 1, 64), conv(64, 64, 1), nn.Conv2d(64, 4, 1))
        nn.init.constant_(self.heat[-1].bias, -4.6)             # almost every cell is empty

    def forward(self, x):                                       # x in [0, 1]
        x = self.d1(x * 2 - 1)
        feats = []
        for stage in (self.d2, self.d3, self.d4, self.d5):
            x = stage(x)
            feats.append(x)
        y = self.lat[3](feats[3])
        for i in (2, 1, 0):
            y = self.smooth[i](self.lat[i](feats[i]) + F.interpolate(y, scale_factor=2.0, mode="nearest"))
        return self.heat(y), self.box(y)


def losses(heat, box, true_heat, care, true_box, at):
    """Focal loss on the digit maps (as CenterNet), and the box values near each centre."""
    prob = heat.sigmoid().clamp(1e-5, 1 - 1e-5)
    peak = (true_heat > 0.999).float()
    hit = -((1 - prob) ** 2) * prob.log() * peak
    miss = -((1 - true_heat) ** 4) * prob ** 2 * (1 - prob).log() * (1 - peak)
    found = ((hit + miss) * care[:, None]).sum() / peak.sum().clamp_min(1)
    near = (F.smooth_l1_loss(box, true_box, reduction="none", beta=0.1).sum(1) * at).sum() / at.sum().clamp_min(1)
    return found, near


# ---- reading ---------------------------------------------------------------
def digits_found(heat, box, low):
    """(n, 6) wheels of one picture, [x, y, w, h, digit, score] in input pixels, best first."""
    prob = heat.sigmoid()
    score, digit = prob.max(0)
    score = score * (score == F.max_pool2d(score[None, None], 3, 1, 1)[0, 0])
    v, i = score.flatten().topk(60)
    i = i[v > low]
    out = []
    for k in i.tolist():
        y, x = divmod(k, heat.shape[-1])
        dx, dy, w, h = box[:, y, x].tolist()
        got = [(x + dx + 0.5) * STRIDE, (y + dy + 0.5) * STRIDE, math.exp(min(w, 6)) * STRIDE,
               math.exp(min(h, 6)) * STRIDE, int(digit[y, x]), float(score[y, x])]
        if all(math.hypot(got[0] - o[0], got[1] - o[1]) > 0.6 * min(got[2], o[2]) for o in out):
            out.append(got)
    return np.array(out).reshape(-1, 6)


def row_of(found):
    """The wheels of the best row, left to right: similar height, on one line not steeper than 50 degrees."""
    best, score = found[:1], found[0, 5] if len(found) else 0.0
    for a in range(len(found)):
        for b in range(len(found)):
            d = found[b, :2] - found[a, :2]
            if a == b or d[0] <= 0 or abs(d[1]) > 1.2 * d[0]:
                continue
            u = d / np.linalg.norm(d)
            off = np.abs((found[:, :2] - found[a, :2]) @ np.array([-u[1], u[0]]))
            alike = (found[:, 3] > 0.65 * found[a, 3]) & (found[:, 3] < 1.55 * found[a, 3])
            on = found[(off < 0.4 * found[a, 3]) & alike]
            on = on[np.argsort(on[:, :2] @ u)]
            gap = np.diff(on[:, :2] @ u)                        # a far-off digit is not part of the counter
            parts = np.split(on, np.flatnonzero(gap > 3 * np.median(on[:, 2])) + 1)
            for part in parts:
                if part[:, 5].sum() > score:
                    best, score = part, part[:, 5].sum()
    return best


@torch.no_grad()
def look(model, im, device, low, size=None):
    """The row of digits in this picture, in its own pixels."""
    size = size or S
    k = size / max(im.size)
    small = im.resize((max(round(im.width * k), 1), max(round(im.height * k), 1)), Image.BILINEAR)
    square = Image.new("RGB", (size, size), (127, 127, 127))
    square.paste(small, (0, 0))
    x = torch.from_numpy(np.array(square)).permute(2, 0, 1)[None].to(device).float() / 255
    heat, box = model(x)
    row = row_of(digits_found(heat.float()[0].cpu(), box.float()[0].cpu(), low))
    row[:, :4] /= k
    return row


def detect(model, im, device, low, zoom, size=None):
    """The rows of one look and of a second look close up, both in the picture's pixels."""
    first = look(model, im, device, low, size)             # the close look is at S, as trained
    if not zoom or len(first) == 0:
        return first, first
    lo, hi = (first[:, :2] - first[:, 2:4] / 2).min(0), (first[:, :2] + first[:, 2:4] / 2).max(0)
    side = max(float((hi - lo).max()) * 1.6, 32)
    cx, cy = (lo + hi) / 2
    a, b = int(cx - side / 2), int(cy - side / 2)
    near = look(model, im.crop((a, b, a + int(side), b + int(side))), device, low)
    if len(near) == 0:
        return first, first
    near[:, :2] += (a, b)
    return first, near


def text_of(row):
    return "".join(str(int(v)) for v in row[:, 4])


def read(model, im, device, low, zoom, size=None):
    """(one look, with a second look close up) as digit strings."""
    first, near = detect(model, im, device, low, zoom, size)
    return text_of(first), text_of(near)


def held_score(model, stored, keep, device, low=0.25):
    """Held-out photos whose row of digits is exactly the labelled one (one look; unlabelled wheels not scored)."""
    good = 0
    for i in keep:
        w = stored.wheels[i, :stored.count[i]]
        a = stored.tilt[i]
        w = w[np.argsort(w[:, :2] @ (math.cos(a), math.sin(a)))]
        im = stored.photo(i)
        if abs(a) > math.pi / 4:                                # turn it upright, as training did
            turn = round(math.degrees(a) / 90) * 90
            im = im.rotate(turn, expand=True)
        got = read(model, im, device, low, False)[0]
        good += len(got) == len(w) and all(v < 0 or got[n] == str(int(v)) for n, v in enumerate(w[:, 4]))
    return good / max(len(keep), 1)


# ---- training --------------------------------------------------------------
def train(name, epochs, batch, workers, seed, device):
    out = f"work/runs/{name}"
    if os.path.exists(f"{out}/last.pt"):
        raise SystemExit(f"{out} already holds a model")
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(seed)
    stored = Stored()
    keep, held = np.flatnonzero(~stored.held), np.flatnonzero(stored.held)
    check = held[~stored.window[held]]                          # held photos with every wheel boxed
    check = check[[not stored.ignore[i].any() for i in check]]
    check = check[::max(len(check) // 500, 1)]
    model = Detector().to(device)
    print(f"parameters {sum(q.numel() for q in model.parameters()):,}  train {len(keep)}  held {len(held)}", flush=True)
    windows = stored.window[keep]                                # seven draws in ten are photos
    weights = np.where(windows, 0.3 / max(windows.sum(), 1), 0.7 / max((~windows).sum(), 1))
    sampler = WeightedRandomSampler(torch.from_numpy(weights), min(len(keep), 24000), replacement=True)
    loader = DataLoader(Train(stored, keep), batch, sampler=sampler, num_workers=workers, pin_memory=True,
                        persistent_workers=workers > 0, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), 3e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * len(loader), pct_start=0.05)
    scaler = torch.amp.GradScaler(device)
    first, state = 0, f"{out}/state.pt"                         # a stopped run goes on from its last epoch
    if os.path.exists(state):
        old = torch.load(state, map_location=device, weights_only=False)
        for part, key in ((model, "model"), (opt, "opt"), (sched, "sched"), (scaler, "scaler")):
            part.load_state_dict(old[key])
        first = old["epoch"]
        torch.manual_seed(seed + 1000 * first)
    for epoch in range(first, epochs):
        model.train()
        start, sums = time.time(), np.zeros(2)
        for x, *true in loader:
            x = colours(x.to(device, non_blocking=True))
            true = [v.to(device, non_blocking=True) for v in true]
            with torch.autocast(device):
                heat, box = model(x)
            found, near = losses(heat.float(), box.float(), *true)
            opt.zero_grad(set_to_none=True)
            scaler.scale(found + near).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            sums += found.item(), near.item()
        line = {"epoch": epoch + 1, "digit_loss": round(sums[0] / len(loader), 4),
                "box_loss": round(sums[1] / len(loader), 4)}
        if (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            model.eval()
            line["held_exact"] = round(held_score(model, stored, check, device), 4)
        line["seconds"] = round(time.time() - start)
        print(json.dumps(line), flush=True)
        torch.save({"epoch": epoch + 1, "model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict()}, state + ".tmp")
        os.replace(state + ".tmp", state)
    torch.save(model.state_dict(), f"{out}/last.pt")
    os.remove(state)


# ---- test ------------------------------------------------------------------
def test(name, device, sizes, lows=(0.15, 0.25)):
    """Kaggle photos not on the clean list, one pass against the current three networks. Writes nothing."""
    import finder as f
    import finder_box as b
    model = Detector().to(device).eval()
    model.load_state_dict(torch.load(f"work/runs/{name}/last.pt", map_location=device, weights_only=True))
    finder = b.load("work/runs/finder_clean_s2/last.pt", device)
    cuts, values, got = [], [], {(z, low): [] for z in sizes for low in lows}
    for _, im, _, value in b.kaggle(False):
        values.append(value)
        for z, low in got:
            got[z, low].append(read(model, im, device, low, True, z))
        rect = b.find(finder, im, device)
        cuts.append(f.cut(im, rect) if rect else np.zeros((p.H, p.W, 3), np.uint8))
    share = lambda texts: round(float(np.mean([right(a, v) for a, v in zip(texts, values)])), 4)
    res = {"photos": len(values)}
    for (z, low), texts in got.items():
        res[f"one_pass_{z}_{low}"] = share([a for a, _ in texts])
        res[f"two_looks_{z}_{low}"] = share([a for _, a in texts])
    for run in ("attention_clean_s1", "attention_dmw_s1"):       # dmw trained on most of these photos
        reader = MeterNet("attention", 1.0).to(device).eval()
        reader.load_state_dict(torch.load(f"work/runs/{run}/last.pt", weights_only=False, map_location=device)["model"])
        res[f"chain_{run}"] = share([a for a, _ in f.read(reader, cuts, device)])
    print("RESULT", json.dumps(res), flush=True)
    with open(f"work/runs/{name}/kaggle_tuning.jsonl", "a") as h:
        h.write(json.dumps(res) + "\n")


def show(name, files, device, size, low=0.25):
    """Read photos and save each with its boxes drawn in work/onepass/<run name>/."""
    model = Detector().to(device).eval()
    model.load_state_dict(torch.load(f"work/runs/{name}/last.pt", map_location=device, weights_only=True))
    out = f"work/onepass/{name}"
    os.makedirs(out, exist_ok=True)
    for file in files:
        im = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
        row = detect(model, im, device, low, True, size)[1]
        draw = ImageDraw.Draw(im)
        wide = max(im.width // 300, 1)
        font = ImageFont.load_default(max(im.width // 30, 14))
        for x, y, w, h, digit, score in row:
            draw.rectangle((x - w / 2, y - h / 2, x + w / 2, y + h / 2), outline=(0, 255, 0), width=wide)
            draw.text((x, y - h / 2), str(int(digit)), fill=(255, 255, 0), font=font, anchor="md",
                      stroke_width=2, stroke_fill=(0, 0, 0))
        picture = f"{out}/{os.path.splitext(os.path.basename(file))[0]}.jpg"
        im.save(picture, quality=92)
        sure = f"  lowest score {row[:, 5].min():.2f}" if len(row) else ""
        print(f"{file}: {text_of(row) or 'no digits found'}{sure}  -> {picture}", flush=True)


def input_size(size):
    """Set the network input for this process (loader workers are forked, so they get it too)."""
    global S, M
    S, M = size, size // STRIDE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("prepare", "train", "test", "read"))
    ap.add_argument("run", nargs="?")
    ap.add_argument("photos", nargs="*", help="pictures to read")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sizes", type=int, nargs="+", help="input sizes of the first look (test); default: the trained size")
    ap.add_argument("--size", type=int, default=416, help="network input, a multiple of 32 (train)")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.what == "prepare":
        return prepare()
    if not a.run:
        ap.error("give a run name")
    kept = f"work/runs/{a.run}/settings.json"                   # the size a run was trained at
    if a.what == "train":
        if os.path.exists(kept) and json.load(open(kept))["size"] != a.size:
            raise SystemExit(f"{kept}: this run was started at another size")
        input_size(a.size)
        os.makedirs(f"work/runs/{a.run}", exist_ok=True)
        with open(kept, "w") as h:
            json.dump({"size": a.size}, h)
        train(a.run, a.epochs, a.batch, a.workers, a.seed, device)
    else:
        input_size(json.load(open(kept))["size"] if os.path.exists(kept) else 416)
        if a.what == "read":
            show(a.run, a.photos, device, a.sizes[0] if a.sizes else S)
        else:
            test(a.run, device, a.sizes or [S])


if __name__ == "__main__":
    main()
