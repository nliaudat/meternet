"""Counter finder: photo -> mask of the counter -> rotated rectangle -> level window for MeterNet.

    docker compose run --rm meternet python tools/finder.py [run name]

Trains on the Dryad detection photos (black wheels only) and on the Roboflow photos that show a
whole meter with every wheel boxed (red ones too), then tests on the Kaggle photos. Copies of
Kaggle photos are left out of training (tools/find_test_copies.py). The digit boxes come from
labels.jsonl: run tools/unify.py first. Writes work/runs/<run name>/,
"finder" if none is given.
"""
import csv, functools, hashlib, json, math, os, sys, time
from multiprocessing import Pool
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Inverted, MeterNet, conv
import prepare as p
import train as t
from reading import bad_outlines

DET = "data/train/dryad_wordwheel/detection/"
OUT = "work/runs/finder"     # main() changes the last part to the run name given
PREP = "work/prepared/finder"
S = 256                      # the finder sees S x S; its mask is S/2
right = t.right              # kept here for scripts that call finder.right
READER = "work/runs/attention_clean_s1/last.pt"           # for the Kaggle score; left out if not trained


class Finder(nn.Module):
    def __init__(self):
        super().__init__()
        self.d1 = conv(3, 16, 3, 2)                                            # 128
        self.d2 = nn.Sequential(Inverted(16, 24, 2), Inverted(24, 24))         # 64
        self.d3 = nn.Sequential(Inverted(24, 40, 2), Inverted(40, 40))         # 32
        self.d4 = nn.Sequential(Inverted(40, 64, 2), Inverted(64, 64))         # 16
        self.d5 = nn.Sequential(Inverted(64, 96, 2), Inverted(96, 96))         # 8
        self.lat = nn.ModuleList(nn.Conv2d(c, 32, 1) for c in (16, 24, 40, 64, 96))
        self.head = nn.Sequential(conv(32, 32, 3, 1, 32), nn.Conv2d(32, 1, 1))

    def forward(self, x):
        feats = []
        x = x * 2 - 1
        for stage in (self.d1, self.d2, self.d3, self.d4, self.d5):
            x = stage(x)
            feats.append(x)
        y = self.lat[4](feats[4])
        for i in (3, 2, 1, 0):
            y = self.lat[i](feats[i]) + F.interpolate(y, scale_factor=2.0, mode="nearest")
        return self.head(y)                                                    # (n, 1, S/2, S/2)


# ---- data -----------------------------------------------------------------
def pair(a):
    split, name = a
    im = Image.open(f"{DET}{split}/{split}_img/{name}").convert("RGB").resize((S, S), Image.BILINEAR)
    m = Image.open(f"{DET}{split}/{split}_seg_label/{name}").convert("L").resize((S, S), Image.BILINEAR)
    return np.asarray(im, np.uint8), np.asarray(m, np.uint8)


def prepare_split(split, limit=None):
    if os.path.exists(f"{PREP}/{split}_y.npy"):
        return
    names = sorted(os.listdir(f"{DET}{split}/{split}_img"))
    if limit:
        names = [names[i] for i in np.linspace(0, len(names) - 1, limit).astype(int)]
    os.makedirs(PREP, exist_ok=True)
    x = np.lib.format.open_memmap(f"{PREP}/{split}_x.npy", "w+", np.uint8, (len(names), S, S, 3))
    y = np.zeros((len(names), S, S), np.uint8)
    with Pool(8) as pool:
        for i, (im, m) in enumerate(pool.imap(pair, [(split, n) for n in names], chunksize=16)):
            x[i], y[i] = im, m
    x.flush()
    np.save(f"{PREP}/{split}_y.npy", y)                                        # written last: marks "done"
    print("prepared", split, len(names), flush=True)


def hull(points):
    """Convex hull (monotone chain)."""
    pts = sorted(set(points))
    def half(seq):
        out = []
        for c in seq:
            while len(out) > 1 and ((out[-1][0] - out[-2][0]) * (c[1] - out[-2][1])
                                    - (out[-1][1] - out[-2][1]) * (c[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(c)
        return out[:-1]
    return half(pts) + half(pts[::-1])


def full_counters():
    """(photo, digit boxes, turn) for Roboflow photos of a whole meter with every wheel boxed.

    The boxes apply to the stored pixels turned clockwise by turn degrees (docs/label_format.md)."""
    copies = p.test_copies()

    def box(quad):
        x, y = zip(*quad)
        return [round(min(x)), round(min(y)), round(max(x)), round(max(y))]

    return sorted((r["path"], [box(d["quad"]) for d in r["digits"]], r["turn"])
                  for name in p.ROBOFLOW for r in p.records(name)
                  if r["wheels"] and "exclude" not in r and r["path"] not in copies)


@functools.lru_cache(maxsize=None)
def cache(name):
    """Prepared Roboflow photos, named after the list of copies and the labels: a change means a new cut."""
    here = os.path.dirname(os.path.abspath(__file__))
    digest = hashlib.md5()
    for file in [os.path.join(here, "test_copies.txt")] + [f"data/train/{s}/labels.jsonl" for s in p.ROBOFLOW]:
        with open(file, "rb") as f:
            digest.update(f.read().replace(bytes([13]), b""))
    return f"{name}_{digest.hexdigest()[:8]}"


def full_mask(path, boxes, turn):
    """(photo, counter mask) at full size, or None for a tight crop."""
    im = p.turned_picture(path, turn)
    wide = max(b[2] for b in boxes) - min(b[0] for b in boxes)
    tall = max(b[3] for b in boxes) - min(b[1] for b in boxes)
    if max(wide / im.width, tall / im.height) >= 0.6:      # tight crop, not a view of the meter
        return None
    mask = Image.new("L", im.size, 0)
    draw = ImageDraw.Draw(mask)
    # order the boxes along the counter, then join neighbours so the mask has no gaps
    boxes = sorted(boxes, key=(lambda b: b[0]) if wide >= tall else (lambda b: b[1]))
    for one, two in zip(boxes, boxes[1:]):
        corners = [(x, y) for b in (one, two) for x in (b[0], b[2]) for y in (b[1], b[3])]
        draw.polygon(hull(corners), fill=255)
    return im, mask


def small(im, mask):
    return (np.asarray(im.resize((S, S), Image.BILINEAR), np.uint8),
            np.asarray(mask.resize((S, S), Image.BILINEAR), np.uint8))


def full_pair(a):
    got = full_mask(*a)
    return got and small(*got)


def near_pair(job):
    """A square round the counter, cut from the full-size photo, as the second pass sees it."""
    kind, item, seed = job
    if kind == "dryad":
        im = Image.open(f"{DET}train/train_img/{item}").convert("RGB")
        mask = Image.open(f"{DET}train/train_seg_label/{item}").convert("L")
    else:
        got = full_mask(*item)
        if not got:
            return None
        im, mask = got
    box = mask.point(lambda v: 255 if v > 127 else 0).getbbox()
    if not box:
        return None
    x0, y0, x1, y1 = box
    long = math.hypot(x1 - x0, y1 - y0)                        # about the counter's width at any tilt
    rng = np.random.default_rng(seed)
    side = long * rng.uniform(1.5, 3.2)
    cx, cy = (x0 + x1) / 2 + rng.uniform(-0.25, 0.25) * long, (y0 + y1) / 2 + rng.uniform(-0.25, 0.25) * long
    square = (int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))
    return small(im.crop(square), mask.crop(square))


def prepare_near(each=12000):
    if os.path.exists(f"{PREP}/{cache('near')}_y.npy"):
        return
    rng = np.random.default_rng(0)
    dryad = sorted(os.listdir(f"{DET}train/train_img"))
    full = full_counters()
    jobs = [("dryad", dryad[i], int(i)) for i in rng.choice(len(dryad), min(each, len(dryad)), replace=False)]
    jobs += [("full", full[i], int(i)) for i in rng.choice(len(full), min(each, len(full)), replace=False)]
    with Pool(8) as pool:
        got = [g for g in pool.map(near_pair, jobs, chunksize=16) if g]
    os.makedirs(PREP, exist_ok=True)
    np.save(f"{PREP}/{cache('near')}_x.npy", np.stack([g[0] for g in got]))
    np.save(f"{PREP}/{cache('near')}_y.npy", np.stack([g[1] for g in got]))       # written last: marks "done"
    print("prepared near", len(got), flush=True)


def prepare_full():
    if os.path.exists(f"{PREP}/{cache('full')}_y.npy"):
        return
    with Pool(8) as pool:
        got = [g for g in pool.map(full_pair, full_counters(), chunksize=16) if g]
    os.makedirs(PREP, exist_ok=True)
    np.save(f"{PREP}/{cache('full')}_x.npy", np.stack([g[0] for g in got]))
    np.save(f"{PREP}/{cache('full')}_y.npy", np.stack([g[1] for g in got]))
    print("prepared full", len(got), flush=True)


class Photos(Dataset):
    def __init__(self, split):
        self.x = np.load(f"{PREP}/{split}_x.npy", mmap_mode="r")
        self.y = np.load(f"{PREP}/{split}_y.npy", mmap_mode="r")

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return torch.from_numpy(np.array(self.x[i])).permute(2, 0, 1), torch.from_numpy(np.array(self.y[i]))[None]


def augment(x, y):
    """Any turn, distance, position, mirror and stretch, applied to photo and mask together."""
    n, dev = len(x), x.device
    u = lambda lo, hi: torch.empty(n, device=dev).uniform_(lo, hi)
    a, z, sq = u(-math.pi, math.pi), torch.exp(u(math.log(0.7), math.log(1.7))), torch.exp(u(-0.25, 0.25))
    mirror = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    theta = torch.stack([z * sq * a.cos() * mirror, -z * sq * a.sin(), u(-0.25, 0.25),
                         z / sq * a.sin() * mirror, z / sq * a.cos(), u(-0.25, 0.25)], 1).view(n, 2, 3)
    grid = F.affine_grid(theta, (n, 3, S, S), align_corners=False)
    x = F.grid_sample(x.float() / 255, grid, padding_mode="reflection", align_corners=False)
    # mirrored like the photo: a counter reflected at the edge is still a counter
    y = F.grid_sample(y.float() / 255, grid, padding_mode="reflection", align_corners=False)
    c = (n, 1, 1, 1)
    x = x.clamp(1e-4, 1) ** torch.exp(u(-0.5, 0.6)).view(c)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * u(0.6, 1.4).view(c) + mean * u(0.5, 1.3).view(c)
    x = x * torch.empty(n, 3, 1, 1, device=dev).uniform_(0.8, 1.2)
    x = torch.where((torch.rand(n, device=dev) < 0.3).view(c), F.avg_pool2d(x, 3, 1, 1), x)
    return (x + torch.randn_like(x) * u(0, 0.04).view(c)).clamp(0, 1), F.avg_pool2d(y, 2)


# ---- mask -> rectangle -----------------------------------------------------
def largest_blob(mask):
    """Pixels (x, y) of the largest connected region of a small boolean mask."""
    todo = set(zip(*np.nonzero(mask)))
    best = []
    while todo:
        stack = [todo.pop()]
        blob = []
        while stack:
            r, c = stack.pop()
            blob.append((c, r))
            for nb in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if nb in todo:
                    todo.remove(nb)
                    stack.append(nb)
        if len(blob) > len(best):
            best = blob
    return np.array(best, float)


def tight_rect(q):
    """Smallest rotated rectangle round the points: (angle in degrees, centre, width, height)."""
    a = np.radians(np.arange(-90, 90, 0.5))
    rot = np.stack([np.stack([np.cos(a), np.sin(a)], 1), np.stack([-np.sin(a), np.cos(a)], 1)], 1)
    v = q @ rot.transpose(0, 2, 1)                                             # (angles, points, 2)
    lo, hi = v.min(1), v.max(1)
    e = hi - lo
    area = np.where(e[:, 0] >= e[:, 1], e[:, 0] * e[:, 1], np.inf)             # long side is the width
    i = int(area.argmin())
    return float(np.degrees(a[i])), ((lo[i] + hi[i]) / 2) @ rot[i], float(e[i, 0]), float(e[i, 1])


def cut(im, rect):
    deg, (cx, cy), w, h = rect
    level = im.rotate(deg, Image.BILINEAR, center=(float(cx), float(cy)))
    return p.window(level, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


# ---- Kaggle, end to end ----------------------------------------------------
def kaggle_rows():
    """All photos of the Kaggle test. The test_kaggle split leaves out those with a misplaced outline."""
    d = "data/train/kaggle_toloka/"
    for r in csv.DictReader(open(d + "data.csv", encoding="utf8")):
        pts = json.loads(r["location"].replace("'", '"'))["data"]
        im = ImageOps.exif_transpose(Image.open(d + "images/" + r["photo_name"])).convert("RGB")
        name = r["photo_name"]
        q = np.array([[a["x"] * im.width, a["y"] * im.height] for a in pts])
        ext = q.max(0) - q.min(0)
        if ext[1] <= ext[0]:
            yield name, im, q, r["value"]


def box_iou(a, b):
    """Overlap of the upright bounding boxes of two point sets."""
    lo, hi = np.maximum(a.min(0), b.min(0)), np.minimum(a.max(0), b.max(0))
    inter = np.prod(np.clip(hi - lo, 0, None))
    return inter / (np.prod(a.max(0) - a.min(0)) + np.prod(b.max(0) - b.min(0)) - inter)


@torch.no_grad()
def read(model, windows, device):
    """Kaggle reading (nearest digit) and confidence of each window."""
    out = []
    for i in range(0, len(windows), 256):
        b = torch.from_numpy(np.stack(windows[i:i + 256])).permute(0, 3, 1, 2).to(device)
        prob = model(t.augment(b, False)).float().softmax(-1)
        for q, p, c in zip(t.wheels(prob), prob, prob.max(-1).values.tolist()):
            if q:                                   # confidence: that of the positions read
                step = 100 // (p.shape[-1] - 1)     # tenths per class: 10 for a digit reader
                c = p[range(len(q)), [v // step for v in q]].clamp(min=1e-9).tolist()
            out.append((t.nearest(q), float(np.mean(np.log(c[:max(len(q), 1)])))))
    return out


@torch.no_grad()
def locate(finder, im, device):
    """Rectangle of the counter in this picture, or None."""
    x = torch.from_numpy(np.array(im.resize((S, S), Image.BILINEAR))).permute(2, 0, 1)[None].to(device)
    prob = finder(x.float() / 255).sigmoid()[0, 0].cpu().numpy()
    blob = largest_blob(prob > 0.5)
    if len(blob) < 8:
        return None
    corners = np.concatenate([blob + o for o in ((0, 0), (1, 0), (0, 1), (1, 1))])
    return tight_rect(corners * np.array([im.width, im.height]) / prob.shape[0])


def find(finder, im, device):
    """Look at the whole photo, then again at a square twice the counter's width round the find."""
    first = locate(finder, im, device)
    if first is None:
        return None
    _, (cx, cy), w, _ = first
    x0, y0 = int(cx - w), int(cy - w)
    near = locate(finder, im.crop((x0, y0, int(cx + w), int(cy + w))), device)
    if near is None:
        return first
    return near[0], near[1] + np.array([x0, y0]), near[2], near[3]


@torch.no_grad()
def test_kaggle(finder, device):
    here = os.path.dirname(os.path.abspath(__file__))
    unseen = set(open(os.path.join(here, "kaggle_clean.txt"), encoding="utf8").read().split())
    a, b, values, ious, lost, clean = [], [], [], [], 0, []
    drawn, misplaced = [], bad_outlines()                       # overlap is only counted where the outline is right
    for name, im, outline, value in kaggle_rows():
        clean.append(name in unseen)
        drawn.append(name not in misplaced)
        rect = find(finder, im, device)
        if rect is None:
            lost += 1
            ious.append(0.0)
            window = turned = np.zeros((p.H, p.W, 3), np.uint8)
        else:
            deg, centre, w, h = rect
            r = math.radians(deg)
            along, down = np.array([math.cos(r), math.sin(r)]) * w / 2, np.array([-math.sin(r), math.cos(r)]) * h / 2
            found = np.stack([centre + i * along + j * down for i in (-1, 1) for j in (-1, 1)])
            ious.append(float(box_iou(found, outline)))
            window = cut(im, rect)
            turned = cut(im.rotate(180), (rect[0], np.array([im.width, im.height]) - rect[1], *rect[2:]))
        a.append(window)
        b.append(turned)
        values.append(value)
    c, good, ious = np.array(clean), np.array(drawn), np.array(ious)
    res = {"n": len(values), "not_found": lost, "clean_n": int(c.sum()),
           "clean_box_iou_over_0.5": round(float(np.mean(ious[c & good] > 0.5)), 4),
           "box_iou_median": round(float(np.median(ious[good])), 3),
           "box_iou_over_0.5": round(float(np.mean(ious[good] > 0.5)), 4)}
    np.save(f"{OUT}/kaggle_windows.npy", np.stack(a))
    if not os.path.exists(READER):
        print(f"no reader at {READER}: the Kaggle readings are not scored", flush=True)
        return res
    reader = MeterNet("attention", 1.0).to(device).eval()
    reader.load_state_dict(torch.load(READER, weights_only=False, map_location=device)["model"])
    upright, flipped = read(reader, a, device), read(reader, b, device)
    both = [u if u[1] >= f[1] else f for u, f in zip(upright, flipped)]
    ok_up = np.array([right(r[0], v) for r, v in zip(upright, values)])
    ok_both = np.array([right(r[0], v) for r, v in zip(both, values)])
    res.update({"reader": READER,
                "clean_right_assuming_upright": round(float(ok_up[c].mean()), 4),
                "clean_right_trying_both_ways": round(float(ok_both[c].mean()), 4),
                "right_assuming_upright": round(float(ok_up.mean()), 4),
                "right_trying_both_ways": round(float(ok_both.mean()), 4),
                "turned_over": int(sum(f[1] > u[1] for u, f in zip(upright, flipped)))})
    return res


def main():
    global OUT
    if len(sys.argv) > 1:
        OUT = f"work/runs/{sys.argv[1]}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    np.random.seed(0)
    os.makedirs(OUT, exist_ok=True)
    prepare_split("train")
    prepare_split("test", 3000)
    prepare_full()
    prepare_near()
    model = Finder().to(device)
    print(f"parameters {sum(q.numel() for q in model.parameters()):,}", flush=True)
    sets = [Photos("train"), Photos(cache("full")), Photos(cache("near"))]
    # on average: a quarter Dryad whole photos, a quarter Roboflow whole photos, half close-ups
    weights = [share / len(d) for d, share in zip(sets, (0.25, 0.25, 0.5)) for _ in range(len(d))]
    sampler = WeightedRandomSampler(weights, 32768, replacement=True)
    loader = DataLoader(ConcatDataset(sets), 96, sampler=sampler, num_workers=6, pin_memory=True,
                        persistent_workers=True, drop_last=True)
    val = DataLoader(Photos("test"), 96, num_workers=2)
    epochs = 16
    opt = torch.optim.AdamW(model.parameters(), 3e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * len(loader), pct_start=0.08)
    scaler = torch.amp.GradScaler(device)
    for epoch in range(epochs):
        model.train()
        start, running = time.time(), 0.0
        for x, y in loader:
            x, y = augment(x.to(device, non_blocking=True), y.to(device, non_blocking=True))
            with torch.autocast(device):
                out = model(x)
            out = out.float()
            prob = out.sigmoid()
            dice = 1 - (2 * (prob * y).sum((1, 2, 3)) + 1) / (prob.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
            loss = F.binary_cross_entropy_with_logits(out, y) + dice.mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
        model.eval()
        inter = union = 0.0
        with torch.no_grad():
            for x, y in val:
                pred = model(x.to(device).float() / 255) > 0
                true = F.avg_pool2d(y.to(device).float() / 255, 2) > 0.5
                inter += (pred & true).sum().item()
                union += (pred | true).sum().item()
        print(f"epoch {epoch + 1}/{epochs}  loss {running / len(loader):.4f}  test mask IoU {inter / union:.4f}"
              f"  {time.time() - start:.0f}s", flush=True)
        torch.save(model.state_dict(), f"{OUT}/last.pt")
    model.eval()
    res = {"parameters": sum(q.numel() for q in model.parameters()), "dryad_test_mask_iou": round(inter / union, 4),
           "kaggle": test_kaggle(model, device)}
    print("RESULT", json.dumps(res), flush=True)
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(res, f, indent=2)
    model.cpu()
    torch.onnx.export(model, torch.zeros(1, 3, S, S), f"{OUT}/finder.onnx", input_names=["photo"],
                      output_names=["mask"], opset_version=18, dynamo=False)


if __name__ == "__main__":
    main()
