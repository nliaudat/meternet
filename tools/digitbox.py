"""Digit boxes: every wheel in a picture, class-agnostic, on the counter finder's layers and weights.

    docker compose run --rm meternet python tools/digitbox.py prepare
    docker compose run --rm meternet python tools/digitbox.py train digitbox_s1
    docker compose run --rm meternet python tools/digitbox.py test digitbox_s1
    docker compose run --rm meternet python tools/digitbox.py read digitbox_s1 photo.jpg ...

One "wheel" heat map and, per cell, a rotated box (offset, double angle of the row side, log size), at a
quarter of the input. The network is finder_box.BoxFinder without its counter mask: the layers d1-d5, the
top-down sums and the box branch start from models/finder.pt; the heat branch starts as a copy of the box
branch. Trains on the pictures onepass.rows() gives. Where not every wheel is boxed, a strip round the row
is not judged. Windows whose boxes are equal slices teach centre and row direction, not size. A photo box
labelled upright on a tilted row is trained as the tilted box with the same upright bounds.
Writes work/prepared/digitbox/, work/runs/<run name>/ and work/digitbox/.
"""
import argparse, io, json, math, os, sys, time
from multiprocessing import Pool
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from PIL import Image, ImageDraw, ImageOps

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import finder as f
import finder_box as b
import onepass as o
import prepare as p
import train as t
from reading import bad_outlines

PREP = "work/prepared/digitbox"
BASE = "models/finder.pt"
S, STRIDE = 416, 4                  # training input, pixels per output cell
M = S // STRIDE
LONG, MOST = 640, 16
LEFT_OUT = ("scut_wmn",)             # not trained on: no interest for finding boxes


# ---- preparation -----------------------------------------------------------
def one(item):
    """(JPEG, wheels [cx, cy, ax, ay, bx, by], row tilt, ignore quad, equal slices) of one record.

    a is half the box side that runs along the row, b half the other one."""
    r, window = item
    im = p.turned_picture(r["path"], r["turn"])
    k = min(1.0, LONG / max(im.size))
    if k < 1:
        im = im.resize((round(im.width * k), round(im.height * k)), Image.BILINEAR)
    quads = np.array([d["quad"] for d in r["digits"] if d["quad"]], float) * k
    centres = quads.mean(1)
    c = np.array(r["counter"]["quad"], float) * k if r["counter"] else None
    if c is not None:
        way = c[1] - c[0] + c[2] - c[3]
    elif len(quads) > 1:
        way = np.linalg.svd(centres - centres.mean(0), full_matrices=False)[2][0]
    else:
        way = np.array([1.0, 0.0])
    u = way / max(np.linalg.norm(way), 1e-9)
    wheels = []
    for q in quads[:MOST]:
        along, other = (q[1] - q[0] + q[2] - q[3]) / 2, (q[3] - q[0] + q[2] - q[1]) / 2
        if abs(along @ u) / max(np.linalg.norm(along), 1e-9) < abs(other @ u) / max(np.linalg.norm(other), 1e-9):
            along, other = other, along
        if along @ u < 0:
            along = -along
        wheels.append([*q.mean(0), *(along / 2), *(other / 2)])
    # equal slices: a window set whose boxes fill the counter side by side, all alike
    slices = False
    if window and c is not None:
        sides = np.linalg.norm(np.stack([quads[:, 1] - quads[:, 0], quads[:, 3] - quads[:, 0]], 1), axis=2)
        whole = np.array([np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[3] - c[0])])
        slices = bool(np.ptp(sides, 0).max() <= 0.03 * whole.max()
                      and abs(sides[:, 0].sum() - whole[0]) <= 0.05 * whole[0]
                      and abs(sides[:, 1].mean() - whole[1]) <= 0.05 * whole[1])
    ignore = np.zeros((4, 2), np.float32)
    if not r["wheels"] or len(quads) < r["wheels"]:
        v = np.array([-u[1], u[0]])
        x, y = quads.reshape(-1, 2) @ u, quads.reshape(-1, 2) @ v
        lo, hi = x.min() - 0.8 * np.ptp(x), x.max() + 0.8 * np.ptp(x)
        top, low = y.min() - 0.3 * np.ptp(y), y.max() + 0.3 * np.ptp(y)
        ignore = np.array([u * i + v * j for i, j in ((lo, top), (hi, top), (hi, low), (lo, low))], np.float32)
    packed = io.BytesIO()
    im.save(packed, "JPEG", quality=92)
    return packed.getvalue(), np.array(wheels, np.float32), math.atan2(u[1], u[0]), ignore, slices


def prepare(workers):
    if os.path.exists(f"{PREP}/index.npz"):
        print(f"{PREP} is there already", flush=True)
        return
    os.makedirs(PREP, exist_ok=True)
    todo = [(name, r) for name in o.PHOTOS + o.WINDOWS for r in o.rows(name)]
    wheels = np.zeros((len(todo), MOST, 6), np.float32)
    start, count, tilt, ignore, slices = [0], [], [], [], []
    with open(f"{PREP}/photos.tmp", "wb") as h, Pool(workers) as pool:
        for n in range(0, len(todo), 500):                      # in parts: results must not pile up in memory
            for i, (x, w, a, q, s) in enumerate(pool.map(one, [r for _, r in todo[n:n + 500]], chunksize=8), n):
                h.write(x)
                start.append(start[-1] + len(x))
                wheels[i, :len(w)] = w
                count.append(len(w))
                tilt.append(a)
                ignore.append(q)
                slices.append(s)
            print(f"{min(n + 500, len(todo))}/{len(todo)}", flush=True)
    os.replace(f"{PREP}/photos.tmp", f"{PREP}/photos.bin")
    records = [r for _, (r, _) in todo]
    np.savez(f"{PREP}/tmp.npz", start=start, count=count, tilt=tilt, wheels=wheels, ignore=ignore, slices=slices,
             held=np.array([t.held(r["group"]) for r in records]), window=np.array([w for _, (_, w) in todo]),
             source=np.array([name for name, _ in todo]), image=np.array([r["image"] for r in records]),
             full=np.array([bool(r["wheels"]) and c >= r["wheels"] for r, c in zip(records, count)]))
    os.replace(f"{PREP}/tmp.npz", f"{PREP}/index.npz")          # written last: marks "done"
    summary()


def summary():
    s = Stored()
    print(f"pictures {len(s.count)}  boxes {s.count.sum()}  held {s.held.sum()}  not fully boxed {(~s.full).sum()}")
    for name in o.PHOTOS + o.WINDOWS:
        k = s.source == name
        print(f"  {name}: pictures {k.sum()}, boxes {s.count[k].sum()}, equal slices {s.count[k & s.slices].sum()}")
    print(f"equal-slice boxes {s.count[s.slices].sum()} of {s.count.sum()} "
          f"({s.count[s.slices].sum() / s.count.sum():.1%}), pictures {s.slices.sum()} of {len(s.count)}", flush=True)


class Stored:
    def __init__(self):
        with np.load(f"{PREP}/index.npz") as i:
            for k in i.files:
                setattr(self, k, i[k])
        self.bytes = None

    def photo(self, i):
        if self.bytes is None:
            self.bytes = np.memmap(f"{PREP}/photos.bin", np.uint8, "r")
        return Image.open(io.BytesIO(self.bytes[self.start[i]:self.start[i + 1]].tobytes())).convert("RGB")


# ---- training pictures -----------------------------------------------------
def tilted_boxes(wheels, row):
    """Wheels labelled upright on a row tilted by row (3 to 35 degrees off the box), each turned to the row
    and shrunk so that its upright bounds stay the label's. A side never goes below a fifth of the label's.
    Returns the wheels and which of them changed."""
    out, changed = wheels.copy(), np.zeros(len(wheels), bool)
    for n, v in enumerate(wheels):
        a = math.atan2(v[3], v[2])
        d = (row - a + math.pi / 2) % math.pi - math.pi / 2
        square = abs((a + math.pi / 4) % (math.pi / 2) - math.pi / 4) < math.radians(1.5)
        if not (square and math.radians(3) < abs(d) <= math.radians(35)):
            continue
        along, other = math.hypot(v[2], v[3]), math.hypot(v[4], v[5])
        c, sn = math.cos(d), abs(math.sin(d))
        w = max((along * c - other * sn) / (c * c - sn * sn), 0.2 * along)
        h = max((other * c - along * sn) / (c * c - sn * sn), 0.2 * other)
        u = np.array([math.cos(a + d), math.sin(a + d)])
        out[n, 2:4], out[n, 4:6] = w * u, h * np.array([-u[1], u[0]])
        changed[n] = True
    return out, changed


def box_of(w):
    """(centre, width, height, tilt) of wheels [cx, cy, ax, ay, bx, by]."""
    a, c = w[:, 2:4], w[:, 4:6]
    half = np.maximum(np.linalg.norm(a, axis=1), 1e-6)
    across = np.abs(a[:, 0] * c[:, 1] - a[:, 1] * c[:, 0]) / half
    return w[:, :2], 2 * half, 2 * across, np.arctan2(a[:, 1], a[:, 0])


def corners(c, a, b):
    """Corners of a box from its centre and full side vectors."""
    return np.stack([c - a / 2 - b / 2, c + a / 2 - b / 2, c + a / 2 + b / 2, c - a / 2 + b / 2])


def targets(wheels, whole, ignore, sized):
    """Heat (M, M), where it counts, box values (6, M, M) and where each counts. sized: widths and heights are real."""
    heat, care = np.zeros((M, M), np.float32), np.ones((M, M), np.float32)
    centre, width, height, angle = box_of(wheels)
    if ignore is not None:
        seen = Image.new("L", (M, M), 1)
        ImageDraw.Draw(seen).polygon([tuple(v) for v in (ignore / STRIDE).tolist()], fill=0)
        care = np.array(seen, np.float32)
        for w in wheels:                                        # the boxed wheels themselves are judged
            q = corners(w[:2], 2 * w[2:4], 2 * w[4:6])
            x0, y0 = (q.min(0) / STRIDE).astype(int)
            x1, y1 = (q.max(0) / STRIDE).astype(int)
            care[max(y0, 0):max(y1 + 1, 0), max(x0, 0):max(x1 + 1, 0)] = 1
    box, at = np.zeros((6, M, M), np.float32), np.zeros((6, M, M), np.float32)
    yy, xx = np.mgrid[0:M, 0:M].astype(np.float32)
    for (cx, cy), w, h, a, ok in zip(centre, width, height, angle, whole):
        x, y = cx / STRIDE - 0.5, cy / STRIDE - 0.5
        i, j = int(round(float(x))), int(round(float(y)))
        d2 = (xx - x) ** 2 + (yy - y) ** 2
        if not ok or not (0 <= i < M and 0 <= j < M):           # cut by the edge: neither wheel nor background
            care[d2 <= (max(w, h) / STRIDE / 2) ** 2] = 0
            continue
        sigma = max(min(w, h) / STRIDE / 5, 0.7)
        heat = np.maximum(heat, np.exp(-((xx - i) ** 2 + (yy - j) ** 2) / (2 * sigma ** 2)))
        for v in range(max(j - 1, 0), min(j + 2, M)):
            for u in range(max(i - 1, 0), min(i + 2, M)):
                box[:, v, u] = (x - u, y - v, math.cos(2 * a), math.sin(2 * a),
                                math.log(max(w, 1) / STRIDE), math.log(max(h, 1) / STRIDE))
                at[:, v, u] = 1, 1, 1, 1, float(sized), float(sized)
    return heat, care, box, at


class Train(Dataset):
    """Each picture at a new tilt (two in five at any angle), whole or close up."""

    def __init__(self, stored, keep):
        self.s, self.keep = stored, keep
        self.wheels, self.turned = stored.wheels.astype(float), 0
        for i in keep:
            n = stored.count[i]
            if n >= 3 and not stored.window[i]:                 # two centres give no sure row
                self.wheels[i, :n], changed = tilted_boxes(self.wheels[i, :n], float(stored.tilt[i]))
                self.turned += int(changed.sum())

    def __len__(self):
        return len(self.keep)

    def __getitem__(self, n):
        s, i = self.s, self.keep[n]
        rng = np.random.default_rng(int(torch.randint(2 ** 31, (1,))))
        im = s.photo(i)
        w = self.wheels[i, :s.count[i]]
        tilt = float(s.tilt[i])
        turn = math.radians(rng.uniform(-180, 180) if rng.random() < 0.4 else rng.uniform(-20, 20)) - tilt
        row = w[:, :2].mean(0)
        length = np.ptp(w[:, :2] @ (math.cos(tilt), math.sin(tilt))) + 2 * np.median(np.linalg.norm(w[:, 2:4], axis=1))
        if not s.window[i] and rng.random() < 0.5:              # the whole photo
            scale = S / max(im.size) * math.exp(rng.uniform(math.log(0.7), math.log(1.4)))
            look = np.array(im.size) / 2 + rng.uniform(-0.15, 0.15, 2) * max(im.size)
        else:                                                   # round the counter
            scale = S / (length * math.exp(rng.uniform(math.log(1.2), math.log(3.5))))
            look = row + rng.uniform(-0.3, 0.3, 2) * length
        stretch = math.exp(rng.uniform(-0.15, 0.15))
        c, sn = math.cos(turn), math.sin(turn)
        m = np.diag([scale * stretch, scale / stretch]) @ np.array([[c, -sn], [sn, c]])   # photo -> input
        back = np.linalg.inv(m)
        corner = look - back @ (S / 2, S / 2)
        fill = tuple(int(v) for v in rng.integers(0, 256, 3))
        view = im.transform((S, S), Image.Transform.AFFINE,
                            (back[0, 0], back[0, 1], corner[0], back[1, 0], back[1, 1], corner[1]),
                            Image.Resampling.BILINEAR, fillcolor=fill)
        new = np.concatenate([(w[:, :2] - look) @ m.T + S / 2, w[:, 2:4] @ m.T, w[:, 4:6] @ m.T], 1)
        margin = 0.6 * np.minimum(np.linalg.norm(new[:, 2:4], axis=1), np.linalg.norm(new[:, 4:6], axis=1))[:, None]
        whole = ((new[:, :2] > margin) & (new[:, :2] < S - margin)).all(1)
        ignore = (s.ignore[i] - look) @ m.T + S / 2 if s.ignore[i].any() else None
        x = torch.from_numpy(np.array(view)).permute(2, 0, 1)
        return (x, *map(torch.from_numpy, targets(new, whole, ignore, not s.slices[i])))


# ---- model -----------------------------------------------------------------
class DigitBox(nn.Module):
    def __init__(self):
        super().__init__()
        base = f.Finder()
        self.d1, self.d2, self.d3, self.d4, self.d5 = base.d1, base.d2, base.d3, base.d4, base.d5
        self.lat = base.lat[1:]                                 # the finer level is not used
        self.box = b.BoxFinder().box
        self.heat = b.BoxFinder().box[:3]
        self.heat.append(nn.Conv2d(64, 1, 1))
        nn.init.constant_(self.heat[-1].bias, -4.6)             # almost every cell is empty

    def forward(self, x):                                       # x in [0, 1], sides a multiple of 32
        x = x * 2 - 1
        feats = []
        for stage in (self.d1, self.d2, self.d3, self.d4, self.d5):
            x = stage(x)
            feats.append(x)
        y = self.lat[3](feats[4])
        for i in (3, 2, 1):
            y = self.lat[i - 1](feats[i]) + F.interpolate(y, scale_factor=2.0, mode="nearest")
        return self.heat(y), self.box(y)


def start_from_finder(model):
    base = torch.load(BASE, map_location="cpu", weights_only=True)
    own = model.state_dict()
    used = 0
    for k in own:
        src = k
        if k.startswith("lat."):
            n = int(k.split(".")[1])
            src = k.replace(f"lat.{n}.", f"lat.{n + 1}.")
        elif k.startswith("heat."):
            if k.startswith("heat.3."):
                continue
            src = "box." + k[5:]
        own[k] = base[src]
        used += 1
    model.load_state_dict(own)
    print(f"{used} of {len(own)} tensors from {BASE}", flush=True)


def losses(heat, box, true_heat, care, true_box, at):
    """Focal loss on the wheel map (as CenterNet), and the box values near each centre."""
    prob = heat[:, 0].sigmoid().clamp(1e-5, 1 - 1e-5)
    peak = (true_heat > 0.999).float()
    hit = -((1 - prob) ** 2) * prob.log() * peak
    miss = -((1 - true_heat) ** 4) * prob ** 2 * (1 - prob).log() * (1 - peak)
    found = ((hit + miss) * care).sum() / peak.sum().clamp_min(1)
    near = (F.smooth_l1_loss(box, true_box, reduction="none", beta=0.1) * at).sum() / at[:, 0].sum().clamp_min(1)
    return found, near


def train(name, epochs, batch, workers, seed, device):
    out = f"work/runs/{name}"
    if os.path.exists(f"{out}/last.pt"):
        raise SystemExit(f"{out} already holds a model")
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(seed)
    stored = Stored()
    keep = np.flatnonzero(~stored.held & ~np.isin(stored.source, LEFT_OUT))
    model = DigitBox()
    start_from_finder(model)
    model.to(device)
    print(f"parameters {sum(q.numel() for q in model.parameters()):,}  train {len(keep)}  held {stored.held.sum()}",
          flush=True)
    windows = stored.window[keep]                               # three draws in four are photos
    weights = np.where(windows, 0.25 / max(windows.sum(), 1), 0.75 / max((~windows).sum(), 1))
    sampler = WeightedRandomSampler(torch.from_numpy(weights), min(len(keep), 24000), replacement=True)
    data = Train(stored, keep)
    print(f"{data.turned:,} upright boxes on tilted rows trained as tilted boxes", flush=True)
    loader = DataLoader(data, batch, sampler=sampler, num_workers=workers, pin_memory=True,
                        persistent_workers=workers > 0, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), 4e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * len(loader), pct_start=0.08)
    scaler = torch.amp.GradScaler(device)
    first, state = 0, f"{out}/state.pt"                         # a stopped run goes on from its last epoch
    if os.path.exists(state):
        old = torch.load(state, map_location=device, weights_only=False)
        for part, key in ((model, "model"), (opt, "opt"), (sched, "sched"), (scaler, "scaler")):
            part.load_state_dict(old[key])
        first = old["epoch"]
        torch.manual_seed(seed + 1000 * first)
    check = np.flatnonzero(stored.held & stored.full & ~stored.window)
    check = check[::max(len(check) // 300, 1)]
    for epoch in range(first, epochs):
        model.train()
        begun, sums = time.time(), np.zeros(2)
        for x, *true in loader:
            x = o.colours(x.to(device, non_blocking=True))
            true = [v.to(device, non_blocking=True) for v in true]
            with torch.autocast(device):
                heat, box = model(x)
            found, near = losses(heat.float(), box.float(), *true)
            opt.zero_grad(set_to_none=True)
            scaler.scale(found + 0.5 * near).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            sums += found.item(), near.item()
        line = {"epoch": epoch + 1, "heat_loss": round(sums[0] / len(loader), 4),
                "box_loss": round(sums[1] / len(loader), 4)}
        if (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            model.eval()
            got = [detect(model, stored.photo(i), device, 0.3, S) for i in check]
            line.update(score(got, [truth(stored, i) for i in check]))
        line["seconds"] = round(time.time() - begun)
        print(json.dumps(line), flush=True)
        torch.save({"epoch": epoch + 1, "model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict()}, state + ".tmp")
        os.replace(state + ".tmp", state)
    torch.save(model.state_dict(), f"{out}/last.pt")
    os.remove(state)


# ---- finding ---------------------------------------------------------------
def peaks(heat, box, low):
    """(n, 6) wheels [x, y, w, h, tilt, score] in input pixels, best first."""
    score = heat[0].sigmoid()
    score = score * (score == F.max_pool2d(score[None, None], 3, 1, 1)[0, 0])
    v, i = score.flatten().topk(min(100, score.numel()))
    out = []
    for k, s in zip(i[v > low].tolist(), v[v > low].tolist()):
        y, x = divmod(k, score.shape[1])
        dx, dy, c2, s2, w, h = box[:, y, x].tolist()
        got = [(x + dx + 0.5) * STRIDE, (y + dy + 0.5) * STRIDE, math.exp(min(w, 6)) * STRIDE,
               math.exp(min(h, 6)) * STRIDE, math.atan2(s2, c2) / 2, s]
        if all(math.hypot(got[0] - q[0], got[1] - q[1]) > 0.6 * min(got[2], got[3], q[2], q[3]) for q in out):
            out.append(got)
    return np.array(out).reshape(-1, 6)


@torch.no_grad()
def detect(model, im, device, low, size):
    """One look: the wheels of this picture in its own pixels, its long side shrunk or grown to size."""
    k = size / max(im.size)
    small = im.resize((max(round(im.width * k), 1), max(round(im.height * k), 1)), Image.BILINEAR)
    square = Image.new("RGB", (size, size), (127, 127, 127))
    square.paste(small, (0, 0))
    x = torch.from_numpy(np.array(square)).permute(2, 0, 1)[None].to(device).float() / 255
    heat, box = model(x)
    got = peaks(heat.float()[0].cpu(), box.float()[0].cpu(), low)
    got[:, :4] /= k
    return got


def row_of(got):
    """The wheels of the best row (the largest sum of scores on one line, any direction)."""
    best, score = got[:1], got[0, 5] if len(got) else 0.0
    size = np.maximum(got[:, 2], got[:, 3])
    for a in range(len(got)):
        for c in range(a + 1, len(got)):
            d = got[c, :2] - got[a, :2]
            u = d / max(np.linalg.norm(d), 1e-9)
            off = np.abs((got[:, :2] - got[a, :2]) @ np.array([-u[1], u[0]]))
            on = got[(off < 0.4 * size[a]) & (size > 0.65 * size[a]) & (size < 1.55 * size[a])]
            on = on[np.argsort(on[:, :2] @ u)]
            gap = np.diff(on[:, :2] @ u)
            for part in np.split(on, np.flatnonzero(gap > 3 * np.median(on[:, 2])) + 1):
                if part[:, 5].sum() > score:
                    best, score = part, part[:, 5].sum()
    return best


def two_looks(model, im, device, low, size):
    """A first look, then a close one at the training size round the best row; finds outside it are kept."""
    first = detect(model, im, device, low, size)
    if len(first) == 0:
        return first
    row = row_of(first)
    lo, hi = (row[:, :2] - row[:, 2:4] / 2).min(0), (row[:, :2] + row[:, 2:4] / 2).max(0)
    side = int(max((hi - lo).max() * 1.8, 32))
    a, c = ((lo + hi) / 2 - side / 2).astype(int)
    near = detect(model, im.crop((a, c, a + side, c + side)), device, low, S)
    if len(near) == 0:
        return first
    near[:, :2] += (a, c)
    edge = 0.08 * side
    outside = ~((first[:, :2] > (a + edge, c + edge)) & (first[:, :2] < (a + side - edge, c + side - edge))).all(1)
    out = list(near)
    for w in first[outside]:
        if all(math.hypot(*(w[:2] - q[:2])) > 0.6 * min(*w[2:4], *q[2:4]) for q in out):
            out.append(w)
    return np.array(out).reshape(-1, 6)


def quad(w):
    x, y, wide, tall, a = w[:5]
    ax = np.array([math.cos(a), math.sin(a)])
    return corners(np.array([x, y]), ax * wide, np.array([-ax[1], ax[0]]) * tall)


def truth(stored, i):
    """Corners of the labelled wheels of one stored picture."""
    return [corners(w[:2], 2 * w[2:4], 2 * w[4:6]) for w in stored.wheels[i, :stored.count[i]].astype(float)]


def overlap(one_, two):
    """IoU of the upright bounds of two quads."""
    lo, hi = np.maximum(one_.min(0), two.min(0)), np.minimum(one_.max(0), two.max(0))
    inter = np.prod(np.clip(hi - lo, 0, None))
    return inter / max(np.prod(np.ptp(one_, axis=0)) + np.prod(np.ptp(two, axis=0)) - inter, 1e-9)


def score(got, true, need=0.5):
    """Totals over pictures: wheels found (IoU >= need), missed, extra; pictures with the count right."""
    found = missed = extra = count = exact = 0
    for boxes, want in zip(got, true):
        left = list(range(len(want)))
        hits = 0
        for w in boxes:                                         # best score first
            if not left:
                break
            q = quad(w)
            iou, j = max((overlap(q, want[j]), j) for j in left)
            if iou >= need:
                left.remove(j)
                hits += 1
        found, missed, extra = found + hits, missed + len(want) - hits, extra + len(boxes) - hits
        count += len(boxes) == len(want)
        exact += len(boxes) == len(want) and hits == len(want)
    return {"pictures": len(true), "wheels": found + missed, "found": found, "missed": missed, "extra": extra,
            "found_share": round(found / max(found + missed, 1), 4),
            "extra_per_picture": round(extra / max(len(true), 1), 3),
            "count_right": round(count / max(len(true), 1), 4),
            "all_right_and_no_extra": round(exact / max(len(true), 1), 4)}


# ---- test ------------------------------------------------------------------
def load(name, device):
    model = DigitBox().to(device).eval()
    model.load_state_dict(torch.load(f"work/runs/{name}/last.pt", map_location=device, weights_only=True))
    return model


def draw(im, boxes, path, true=()):
    """Found boxes in green, labelled ones thin in magenta."""
    im = im.copy()
    d = ImageDraw.Draw(im)
    wide = max(max(im.size) // 300, 1)
    for q in true:
        d.polygon([tuple(v) for v in q.tolist()], outline=(255, 0, 255), width=1)
    for w in boxes:
        d.polygon([tuple(v) for v in quad(w).tolist()], outline=(0, 255, 0), width=wide)
    im.save(path, quality=92)


def sheet(files, path, cell=400, across=4):
    page = Image.new("RGB", (cell * across, cell * math.ceil(len(files) / across)), (40, 40, 40))
    for n, file in enumerate(files):
        im = Image.open(file)
        im.thumbnail((cell, cell))
        page.paste(im, (n % across * cell, n // across * cell))
    page.save(path, quality=90)


def unseen_kaggle():
    """(name, photo, outline, wheels) of the Kaggle photos nothing trains on (work/onepass/unseen_test.py)."""
    unseen, wheels = set(), {}
    for r in p.records("kaggle_toloka"):
        name = r["image"].split("/")[-1]
        wheels[name] = len(r["digits"])
        key = r["group"] if r["group"].startswith("kaggle") else f"kaggle {r['group']}"
        if not p.usable(r) or t.held(key):
            unseen.add(name)
    return [(n, im, q, wheels[n]) for final in (False, True) for n, im, q, _ in b.kaggle(final) if n in unseen]


def kaggle_score(photos, got):
    """These photos have no wheel boxes: the outline is cut into as many equal slots as the reading has
    digits, and a box counts when its centre lies in a free slot. Photos with a misplaced outline only
    count towards count_right."""
    bad = bad_outlines()
    found = missed = extra = outside = count = exact = judged = 0
    for (name, _, outline, n), boxes in zip(photos, got):
        count += len(boxes) == n
        if name in bad:
            continue
        judged += 1
        deg, centre, wide, tall = f.tight_rect(outline)
        ax = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
        dn = np.array([-ax[1], ax[0]])
        taken, off = set(), 0
        for w in boxes:
            along, across = (w[:2] - centre) @ ax / wide + 0.5, (w[:2] - centre) @ dn / tall
            if not (-0.05 < along < 1.05 and abs(across) < 0.75):
                off += 1
                continue
            slot = min(max(int(along * n), 0), n - 1)
            if abs(across) < 0.5:
                taken.add(slot)
        hits = len(taken)
        found, missed, extra, outside = found + hits, missed + n - hits, extra + len(boxes) - hits, outside + off
        exact += hits == n and len(boxes) == n
    return {"photos": len(photos), "count_right": round(count / len(photos), 4), "photos_with_outline": judged,
            "wheels": found + missed, "found": found, "missed": missed, "extra": extra,
            "extra_outside_counter": outside, "found_share": round(found / max(found + missed, 1), 4),
            "all_right_and_no_extra": round(exact / max(judged, 1), 4)}


def cost(model):
    """Parameters, multiply-adds and the largest sum of tensors alive at one step, at one byte each (int8)."""
    import onnx
    res = {"parameters": sum(q.numel() for q in model.parameters())}
    model = model.cpu().eval()
    for size in (320, 416, 640):
        macs = []

        def count(m, _, out):
            if isinstance(m, nn.Conv2d):
                macs.append(out.numel() // out.shape[1] * m.weight.numel())

        hooks = [m.register_forward_hook(count) for m in model.modules()]
        with torch.no_grad():
            model(torch.zeros(1, 3, size, size))
        for h in hooks:
            h.remove()
        packed = io.BytesIO()
        torch.onnx.export(model, torch.zeros(1, 3, size, size), packed, input_names=["photo"],
                          output_names=["heat", "box"], opset_version=18, dynamo=False)
        g = onnx.shape_inference.infer_shapes(onnx.load_from_string(packed.getvalue())).graph
        fixed = {i.name for i in g.initializer} | {n for q in g.node if q.op_type == "Constant" for n in q.output}
        bytes_ = {v.name: math.prod(d.dim_value for d in v.type.tensor_type.shape.dim)
                  for v in list(g.input) + list(g.value_info) + list(g.output) if v.name not in fixed}
        nodes = [q for q in g.node if q.op_type != "Constant"]
        born, dies = {"photo": 0}, {"photo": 0}
        for n, q in enumerate(nodes):
            for i in q.output:
                born[i] = dies[i] = n
            for i in q.input:
                if i in born:
                    dies[i] = n
        for i in g.output:
            dies[i.name] = len(nodes)
        peak = max(sum(bytes_.get(i, 0) for i in born if born[i] <= n <= dies[i]) for n in range(len(nodes)))
        res[f"input_{size}"] = {"multiply_adds_M": round(sum(macs) / 1e6), "peak_tensor_KB": round(peak / 1024)}
    return res


def shift(im):
    side = round(max(im.size) * 1.6)
    return np.array([(side - im.width) // 2, (side - im.height) // 2])


def pad(im):
    """A window with room round it, as a close look has."""
    side = round(max(im.size) * 1.6)
    square = Image.new("RGB", (side, side), (127, 127, 127))
    square.paste(im, tuple(shift(im).tolist()))
    return square


def test(name, device):
    """Settings are picked on every other held-out photo and reported on the rest."""
    model, stored = load(name, device), Stored()
    pics = f"work/digitbox/{name}"
    os.makedirs(pics, exist_ok=True)
    full = np.flatnonzero(stored.held & stored.full & ~stored.window)
    pick, rest = full[::2], full[1::2]
    ways = [(size, low, two) for size in (320, 416, 640) for low in (0.2, 0.3, 0.4) for two in (False, True)]

    def run(ims, size, low, two):
        return [(two_looks if two else detect)(model, im, device, low, size) for im in ims]

    ims = [stored.photo(i) for i in pick[::2]]
    want = [truth(stored, i) for i in pick[::2]]
    tried = {w: score(run(ims, *w), want)["all_right_and_no_extra"] for w in ways}
    print("tried", {f"{s}/{low}/{'two' if two else 'one'}": v for (s, low, two), v in tried.items()}, flush=True)

    def best(some):
        return max(some, key=tried.get)

    res = {"run": name, "tried_on_picking_photos": {f"{s}/{low}/{'two' if two else 'one'}": v
                                                    for (s, low, two), v in tried.items()}}
    photos = unseen_kaggle()
    chosen = {f"one_look_{s}": best([w for w in ways if w[0] == s and not w[2]]) for s in (320, 416, 640)}
    chosen["two_looks"] = best([w for w in ways if w[2]])
    for key, (size, low, two) in chosen.items():
        got = run((stored.photo(i) for i in rest), size, low, two)
        want = [truth(stored, i) for i in rest]
        res[key] = {"size": size, "threshold": low, "held_full_photos": score(got, want),
                    "held_full_photos_iou_0.3": score(got, want, 0.3),
                    "by_source": {s: score([g for g, i in zip(got, rest) if stored.source[i] == s],
                                           [w for w, i in zip(want, rest) if stored.source[i] == s])
                                  for s in o.PHOTOS if (stored.source[rest] == s).any()},
                    "kaggle_unseen": kaggle_score(photos, [run([im], size, low, two)[0] for _, im, _, _ in photos])}
        print(key, json.dumps(res[key]), flush=True)
    size, low, _ = best([w for w in ways if not w[2]])
    for turn in (0, 90, 180, 270):                              # the same held photos, turned over
        ims, want = [], []
        for i in rest[::4]:
            im = stored.photo(i)
            new = im.rotate(-turn, expand=True)
            c, s = round(math.cos(math.radians(turn))), round(math.sin(math.radians(turn)))
            move = np.array([[c, -s], [s, c]])
            ims.append(new)
            want.append([(q - np.array(im.size) / 2) @ move.T + np.array(new.size) / 2 for q in truth(stored, i)])
        res[f"turned_{turn}"] = score(run(ims, size, low, False), want)
    win = np.flatnonzero(stored.held & stored.window)[::4]      # IoU 0.3: many of these heights are slices
    res["held_windows_iou_0.3"] = score(run((pad(stored.photo(i)) for i in win), 416, low, False),
                                        [[q + shift(stored.photo(i)) for q in truth(stored, i)] for i in win], 0.3)
    # pictures: held photos spread over the sources, then Kaggle
    size, low, two = best(ways)
    held = [(stored.photo(i), truth(stored, i)) for i in rest[::max(len(rest) // 16, 1)][:16]]
    kag = [(im, ()) for _, im, _, _ in photos[::max(len(photos) // 16, 1)][:16]]
    for group, items in (("held", held), ("kaggle", kag)):
        files = []
        for n, (im, want) in enumerate(items):
            files.append(f"{pics}/{group}_{n:02d}.jpg")
            draw(im, run([im], size, low, two)[0], files[-1], want)
        sheet(files, f"{pics}/sheet_{group}.jpg")
    res["pictures_drawn_with"] = {"size": size, "threshold": low, "two_looks": two}
    res["cost"] = cost(model)
    print("RESULT", json.dumps(res), flush=True)
    with open(f"work/runs/{name}/results.json", "w") as h:
        json.dump(res, h, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("prepare", "train", "test", "read"))
    ap.add_argument("run", nargs="?")
    ap.add_argument("photos", nargs="*")
    ap.add_argument("--epochs", type=int, default=36)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=640, help="input of the first look (read)")
    ap.add_argument("--low", type=float, default=0.3, help="lowest score kept (read)")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    if a.what == "prepare":
        return prepare(a.workers)
    if not a.run:
        ap.error("give a run name")
    if a.what == "train":
        train(a.run, a.epochs, a.batch, a.workers, a.seed, device)
    elif a.what == "test":
        test(a.run, device)
    else:
        model = load(a.run, device)
        os.makedirs(f"work/digitbox/{a.run}", exist_ok=True)
        for file in a.photos:
            im = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
            got = two_looks(model, im, device, a.low, a.size)
            out = f"work/digitbox/{a.run}/{os.path.splitext(os.path.basename(file))[0]}.jpg"
            draw(im, got, out)
            print(f"{file}: {len(got)} wheels -> {out}", flush=True)


if __name__ == "__main__":
    main()