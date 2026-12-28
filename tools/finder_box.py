"""Counter finder that predicts the counter's rectangle itself, not only a mask.

    docker compose run --rm meternet python tools/finder_box.py train <run name> [--epochs 16] [--seed 0]
    docker compose run --rm meternet python tools/finder_box.py test <run name> [--final]

With --ends the finder also says which end of the counter is left, so no up/down network is needed.
Run tools/finder_ends.py first: it writes the direction labels.

The older finder (tools/finder.py) learns the outline round all digit boxes. On a tilted counter that
outline is much taller than the counter. Here the true tilted rectangle is worked out from the boxes,
and every pixel on the counter votes for its centre, tilt, width and height. Finding looks at the whole
photo first, then again at a level close-up. Uses the photos prepared by finder.py.

"test" scores the Kaggle photos that are NOT on the clean list, for tuning; --final scores the clean ones.
Writes work/runs/<run name>/.

A counter is stored as 6 numbers: centre, half-width vector (along the wheels) and half-height vector, in
picture units from -1 to 1. A squashed or turned picture turns and squashes these vectors the same way.
"""
import argparse, csv, json, math, os, sys, time
from multiprocessing import Pool
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import finder as f
from reading import bad_outlines
from model import MeterNet, conv

S = f.S


# ---- true rectangles --------------------------------------------------------
def rect_from_boxes(boxes):
    """(centre, half-width vector, half-height vector) in pixels, from upright boxes round tilted digits.

    The line through the box centres gives the tilt, their spacing the wheel width w. An upright box
    round a wheel tilted by a is w cos a + h sin a wide and w sin a + h cos a tall, which gives h.
    """
    b = np.array(boxes, float)
    mid = (b[:, :2] + b[:, 2:]) / 2
    centre = mid.mean(0)
    axis = np.linalg.svd(mid - centre, full_matrices=False)[2][0]
    along = np.sort((mid - centre) @ axis)
    pitch = float(np.median(np.diff(along)))
    c, s = np.abs(axis)
    wide, tall = np.median(b[:, 2] - b[:, 0]), np.median(b[:, 3] - b[:, 1])
    height = tall * c + wide * s - 2 * pitch * s * c
    if pitch <= 1 or not 0.7 < height / pitch < 4:              # boxes that do not form a row of wheels
        return None
    centre = centre + axis * (along[0] + along[-1]) / 2
    return centre, axis * (along[-1] - along[0] + pitch) / 2, np.array([-axis[1], axis[0]]) * height / 2


def rect_from_mask(y):
    """The same three, in picture units, from the spread of the pixels of a mask."""
    r, c = np.nonzero(np.asarray(y) > 127)
    if len(r) < 30:
        return None
    q = (np.stack([c, r], 1) + 0.5) * 2 / len(y) - 1
    val, vec = np.linalg.eigh(np.cov(q.T))
    return q.mean(0), vec[:, 1] * math.sqrt(3 * val[1]), vec[:, 0] * math.sqrt(3 * max(val[0], 1e-9))


def in_view(rect, x0, y0, w, h):
    """Pixels to units of the picture cut at x0, y0 with size w, h."""
    k = 2 / np.array([w, h], float)
    return np.concatenate([(rect[0] - (x0, y0)) * k - 1, rect[1] * k, rect[2] * k])


NONE = np.zeros(6)                 # counter present in the photo but its rectangle is not usable


def full_view(item):
    """Rectangle for one line of the prepared whole photos; None where finder.full_mask gives None."""
    path, boxes = item
    with Image.open(path) as im:
        size = im.size
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    if max((x1 - x0) / size[0], (y1 - y0) / size[1]) >= 0.6:
        return None
    rect = rect_from_boxes(boxes)
    return size, (x0, y0, x1, y1), rect


def near_view(job):
    """Same square as finder.near_pair for a Roboflow photo."""
    item, seed = job
    got = full_view(item)
    if got is None:
        return None
    size, (x0, y0, x1, y1), rect = got
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1 + 1, size[0]), min(y1 + 1, size[1])   # as getbbox gives
    if x1 <= x0 or y1 <= y0:                                    # boxes outside the picture: finder.py skips it
        return None
    long = math.hypot(x1 - x0, y1 - y0)
    rng = np.random.default_rng(seed)
    side = long * rng.uniform(1.5, 3.2)
    cx, cy = (x0 + x1) / 2 + rng.uniform(-0.25, 0.25) * long, (y0 + y1) / 2 + rng.uniform(-0.25, 0.25) * long
    a, b = int(cx - side / 2), int(cy - side / 2)
    return NONE if rect is None else in_view(rect, a, b, int(cx + side / 2) - a, int(cy + side / 2) - b)


def full_row(item):
    got = full_view(item)
    return got and (NONE if got[2] is None else in_view(got[2], 0, 0, *got[0]))


def geometry(split):
    """(n, 6) rectangles for a prepared set, in the same order as its photos."""
    path = f"{f.PREP}/{split}_box.npy"
    if os.path.exists(path):
        return np.load(path)
    y = np.load(f"{f.PREP}/{split}_y.npy", mmap_mode="r")
    with Pool(4) as pool:
        if split == f.cache("full"):
            rows = [r for r in pool.map(full_row, f.full_counters(), chunksize=32) if r is not None]
        else:
            made = []
            if split == f.cache("near"):                       # Dryad first, then Roboflow, as prepared
                full = f.full_counters()
                rng = np.random.default_rng(0)
                dryad = len(os.listdir(f"{f.DET}train/train_img"))
                rng.choice(dryad, min(12000, dryad), replace=False)
                pick = rng.choice(len(full), min(12000, len(full)), replace=False)
                made = [r for r in pool.map(near_view, [(full[i], int(i)) for i in pick], chunksize=32)
                        if r is not None]
            rows = [NONE if r is None else np.concatenate(r)
                    for r in map(rect_from_mask, (y[i] for i in range(len(y) - len(made))))] + made
    rows = np.array(rows, np.float32)
    if len(rows) != len(y):
        raise SystemExit(f"{split}: {len(rows)} rectangles for {len(y)} photos")
    # every rectangle must lie on the counter marked in its own photo: a shifted list fails here
    off, usable = [], np.flatnonzero((rows[:, 2:] != 0).any(1))
    for i in range(0, len(usable), 128):
        k = usable[i:i + 128]
        on = inside(torch.from_numpy(rows[k]), S)[:, ::2, ::2].numpy()
        marked = np.stack([y[j][::2, ::2] for j in k]) > 127
        off += k[(on & marked).sum((1, 2)) < 0.5 * np.maximum(on.sum((1, 2)), 1)].tolist()
    if len(off) > 0.01 * len(usable):
        raise SystemExit(f"{split}: {len(off)} of {len(usable)} rectangles are not on the counter of their photo")
    rows[off] = 0
    print("not on their counter, left out", split, len(off), flush=True)
    np.save(path, rows)
    print("rectangles", split, len(rows), "unusable", int((rows[:, 2:] == 0).all(1).sum()), flush=True)
    return rows


# ---- model -----------------------------------------------------------------
class BoxFinder(f.Finder):
    """Mask plus, on a 64 x 64 grid: way to the centre (2), tilt as cos and sin of the double angle (2),
    log half-width, log half-height. The double angle is the same for a counter and its half turn.
    With ends, two more: the unit vector pointing the way the counter reads."""

    def __init__(self, ends=False):
        super().__init__()
        self.ends = ends
        self.box = nn.Sequential(conv(32, 32, 3, 1, 32), conv(32, 64, 1), conv(64, 64, 3, 1, 64),
                                 nn.Conv2d(64, 8 if ends else 6, 1))

    def forward(self, x):
        feats = []
        x = x * 2 - 1
        for stage in (self.d1, self.d2, self.d3, self.d4, self.d5):
            x = stage(x)
            feats.append(x)
        y = self.lat[4](feats[4])
        for i in (3, 2, 1, 0):
            y = self.lat[i](feats[i]) + F.interpolate(y, scale_factor=2.0, mode="nearest")
            if i == 1:
                box = self.box(y)
        return self.head(y), box


def load(path, device):
    """A trained BoxFinder, with or without the outputs for the reading direction."""
    state = torch.load(path, map_location=device)
    model = BoxFinder(ends=state["box.3.weight"].shape[0] == 8).to(device).eval()
    model.load_state_dict(state)
    return model


# ---- training --------------------------------------------------------------
def grid(n, dev):
    """Pixel centres of an n x n picture, (2, n, n) as x, y."""
    c = (torch.arange(n, device=dev) * 2 + 1) / n - 1
    return torch.stack([c.repeat(n, 1), c[:, None].repeat(1, n)])


def inside(g, n):
    """(b, n, n) booleans: which pixels lie on the counter."""
    d = grid(n, g.device)[None] - g[:, :2, None, None]
    a, b = g[:, 2:4], g[:, 4:6]
    det = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])[:, None, None]
    ok = det.abs() > 1e-7
    det = torch.where(ok, det, torch.ones_like(det))
    p = (d[:, 0] * b[:, 1, None, None] - d[:, 1] * b[:, 0, None, None]) / det
    q = (a[:, 0, None, None] * d[:, 1] - a[:, 1, None, None] * d[:, 0]) / det
    return ok & (p.abs() <= 1) & (q.abs() <= 1)


def glare(x, g, share):
    """Soft bright spots on or near the strip, for a share of the photos: the wheels under them still count."""
    n, dev = len(x), x.device
    for _ in range(2):
        along, across = (torch.empty(n, 1, device=dev).uniform_(-lim, lim) for lim in (1.0, 1.5))
        spot = (g[:, :2] + along * g[:, 2:4] + across * g[:, 4:6])[:, :, None, None]
        size = g[:, 2:4].norm(dim=1) * torch.empty(n, device=dev).uniform_(0.08, 0.35)
        far = ((grid(S, dev)[None] - spot) ** 2).sum(1) / size.clamp_min(0.01)[:, None, None] ** 2
        power = torch.empty(n, device=dev).uniform_(0.4, 1.0) * (torch.rand(n, device=dev) < share)
        x = x + (1 - x) * (torch.exp(-far) * power[:, None, None])[:, None]
    return x


def augment(x, g, longer=1.0, shine=0.0):
    """Any turn, distance, position, mirror and slight stretch. Returns photo, mask (S/2) and rectangles.

    longer: half of the strips are stretched along the wheels, by up to this factor. shine: see glare().
    A 7th column of g says that the width vector points the reading way. A mirrored photo loses it:
    mirrored digits have no reading way."""
    n, dev = len(x), x.device
    u = lambda lo, hi: torch.empty(n, device=dev).uniform_(lo, hi)
    a, z, sq = u(-math.pi, math.pi), torch.exp(u(math.log(0.7), math.log(1.7))), torch.exp(u(-0.12, 0.12))
    level = torch.rand(n, device=dev) < 0.5                     # half nearly level, as the second look sees it
    a = torch.where(level, u(-0.25, 0.25) - torch.atan2(g[:, 3], g[:, 2]), a)
    mirror = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    a = torch.where(level, -a, a)                               # theta maps new pixels to old ones
    if g.shape[1] > 6:                      # level ones both ways up, or "left to right" would always be right
        a = torch.where(level & (torch.rand(n, device=dev) < 0.5), a + math.pi, a)
    m = torch.stack([z * sq * a.cos() * mirror, -z * sq * a.sin(),
                     z / sq * a.sin() * mirror, z / sq * a.cos()], 1).view(n, 2, 2)
    if longer > 1:
        by = torch.where(torch.rand(n, device=dev) < 0.5, torch.exp(u(0, math.log(longer))), torch.ones(n, device=dev))
        ax = g[:, 2:4] / g[:, 2:4].norm(dim=1, keepdim=True).clamp_min(1e-6)
        squeeze = torch.eye(2, device=dev) + (1 / by - 1)[:, None, None] * ax[:, :, None] * ax[:, None, :]
        m = by.sqrt()[:, None, None] * squeeze @ m              # step back a little, so the strip stays in view
    shift = torch.stack([u(-0.25, 0.25), u(-0.25, 0.25)], 1)
    where = F.affine_grid(torch.cat([m, shift[:, :, None]], 2), (n, 3, S, S), align_corners=False)
    mask = inside(g, S)[:, None].float()
    x = F.grid_sample(x.float() / 255, where, padding_mode="reflection", align_corners=False)
    mask = F.grid_sample(mask, where, padding_mode="reflection", align_corners=False)
    back = torch.linalg.inv(m)
    new = torch.cat([(back @ v[:, :, None])[:, :, 0] for v in (g[:, :2] - shift, g[:, 2:4], g[:, 4:6])], 1)
    if g.shape[1] > 6:
        new = torch.cat([new, (g[:, 6] * (mirror > 0))[:, None]], 1)
    if shine:
        x = glare(x, new, shine)
    c = (n, 1, 1, 1)
    x = x.clamp(1e-4, 1) ** torch.exp(u(-0.5, 0.6)).view(c)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * u(0.6, 1.4).view(c) + mean * u(0.5, 1.3).view(c)
    x = x * torch.empty(n, 3, 1, 1, device=dev).uniform_(0.8, 1.2)
    x = torch.where((torch.rand(n, device=dev) < 0.3).view(c), F.avg_pool2d(x, 3, 1, 1), x)
    return (x + torch.randn_like(x) * u(0, 0.04).view(c)).clamp(0, 1), F.avg_pool2d(mask, 2), new


def shape(g):
    """Tilt (cos, sin of the double angle), half-width and half-height across the wheels."""
    a, b = g[:, 2:4], g[:, 4:6]
    w = a.norm(dim=1).clamp_min(1e-6)
    h = ((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).abs() / w).clamp_min(1e-6)
    c, s = a[:, 0] / w, a[:, 1] / w
    return torch.stack([c * c - s * s, 2 * c * s], 1), w, h


def box_loss(box, g):
    """Errors of every pixel on the counter, counted in counter heights (centre, tilt) or as ratios (size)."""
    n = box.shape[-1]
    on = inside(g, n).float()
    turn, w, h = shape(g)
    away = grid(n, g.device)[None] + box[:, :2] - g[:, :2, None, None]
    ax = (g[:, 2:4] / w[:, None])[:, :, None, None]
    along, across = (away * ax).sum(1), away[:, 1] * ax[:, 0] - away[:, 0] * ax[:, 1]
    v = lambda t: t[:, None, None]
    low = h.clamp_min(0.03)
    parts = [across / v(low), along / v(3 * low), (box[:, 4] - v(w.log())) * 2, box[:, 5] - v(h.log()),
             (box[:, 2] - v(turn[:, 0])) * v(w / low / 2), (box[:, 3] - v(turn[:, 1])) * v(w / low / 2)]
    err = sum(F.smooth_l1_loss(e, torch.zeros_like(e), reduction="none", beta=0.1) for e in parts)
    if box.shape[1] == 8:                                      # reading direction, where it is known
        way = F.smooth_l1_loss(box[:, 6:8], ax[:, :, 0, 0][:, :, None, None].expand_as(box[:, 6:8]),
                               reduction="none", beta=0.1).sum(1)
        err = err + way * v(g[:, 6])
    count = on.sum((1, 2))
    return ((err * on).sum((1, 2)) / count.clamp_min(1))[count > 0].sum() / max(len(g), 1)


def end_right(box, g):
    """(right, asked): photos of known direction on which most counter pixels point the reading way."""
    on = inside(g, box.shape[-1])
    agree = ((box[:, 6:8] * g[:, 2:4, None, None]).sum(1) > 0) & on
    asked = (g[:, 6] > 0) & on.any(2).any(1)
    return (asked & (2 * agree.sum((1, 2)) > on.sum((1, 2)))).sum().item(), asked.sum().item()


class Photos(Dataset):
    def __init__(self, split, ends=False):
        g = geometry(split)
        self.keep = np.flatnonzero((g[:, 2:] != 0).any(1))      # leave out photos with no usable rectangle
        if ends:                                                # turn the vectors to point the reading way
            end = np.load(f"{f.PREP}/{split}_end.npy")
            if len(end) != len(g):
                raise SystemExit(f"{split}: {len(end)} direction labels for {len(g)} photos")
            g = np.concatenate([g, (end != 0)[:, None]], 1).astype(np.float32)
            g[end < 0, 2:6] *= -1
        self.g = g[self.keep]
        self.path, self.x = f"{f.PREP}/{split}_x.npy", None

    def __len__(self):
        return len(self.keep)

    def __getitem__(self, i):
        if self.x is None:
            self.x = np.load(self.path, mmap_mode="r")
        return (torch.from_numpy(np.array(self.x[self.keep[i]])).permute(2, 0, 1), torch.from_numpy(self.g[i]))


LOW = 0.06                         # mask level that is enough for a piece in line with the main one


def vote(prob, box):
    """One rectangle (6 numbers, picture units) from the mask and the votes on it, or None.

    The votes give the tilt and a first size. The ends come from the mask: voted widths are too short
    on long counters, and glare can break the strip into pieces, which are joined here."""
    blob = f.largest_blob(prob > 0.5).astype(int)
    if len(blob) < 8:
        return None
    n, m = box.shape[-1], prob.shape[0]
    cells = np.unique(blob * n // m, axis=0)
    v = box[:, cells[:, 1], cells[:, 0]].T
    c2, s2 = np.median(v[:, 2:4], 0)
    t, h = math.atan2(s2, c2) / 2, math.exp(np.median(v[:, 5]))
    ax = np.array([math.cos(t), math.sin(t)])
    g = join(prob, blob, ax, h)
    if len(v[0]) == 8 and np.median(v[:, 6:8], 0) @ g[2:4] < 0:  # the width vector points the reading way
        g[2:] *= -1
    return g


def join(prob, blob, ax, h):
    """Rectangle round the main piece and the pieces in line with it, gaps up to one strip height (2 h)."""
    m, dn = prob.shape[0], np.array([-ax[1], ax[0]])
    p = (blob * 2 + 1) / m - 1
    r, c = np.nonzero(prob > LOW)
    z = (np.stack([c, r], 1) * 2 + 1) / m - 1
    z = z[np.abs(z @ dn - np.median(p @ dn)) < 1.1 * h]
    if len(z):
        u = np.sort(z @ ax)
        lo, hi = np.percentile(p @ ax, [2, 98])
        i, j = min(np.searchsorted(u, lo), len(u) - 1), min(np.searchsorted(u, hi), len(u) - 1)
        while i > 0 and u[i] - u[i - 1] < 2 * h:
            i -= 1
        while j < len(u) - 1 and u[j + 1] - u[j] < 2 * h:
            j += 1
        p = z[(z @ ax >= u[i]) & (z @ ax <= u[j])]
    a, b = np.percentile(p @ ax, [2, 98])                       # a few stray pixels must not move the edges
    lo, hi = np.percentile(p @ dn, [5, 95])
    return np.concatenate([ax * (a + b) / 2 + dn * (lo + hi) / 2, ax * max((b - a) / 1.92, 1 / m),
                           dn * max((hi - lo) / 1.8, 1 / m)])


# ---- finding ---------------------------------------------------------------
@torch.no_grad()
def locate(model, im, device):
    """finder.locate, by votes: (tilt in degrees, centre, width, height) in pixels, or None.

    The tilt is within a half turn, or within a full one if the model tells the two ends apart."""
    x = torch.from_numpy(np.array(im.convert("RGB").resize((S, S), Image.BILINEAR))).permute(2, 0, 1)[None].to(device)
    mask, box = model(x.float() / 255)
    g = vote(mask.float().sigmoid()[0, 0].cpu().numpy(), box.float()[0].cpu().numpy())
    if g is None:
        return None
    k = np.array([im.width, im.height]) / 2
    a, b = g[2:4] * k, g[4:6] * k                               # undo the squash; the area stays exact
    w = math.hypot(*a)
    h = abs(a[0] * b[1] - a[1] * b[0]) / w
    deg = math.degrees(math.atan2(a[1], a[0]))
    return wrap(deg, model.ends), (g[:2] + 1) * k, 2 * w, 2 * h


def wrap(deg, ends):
    half = 180 if ends else 90
    return (deg + half) % (2 * half) - half


def find(model, im, device, looks=(2.0, 2.0)):
    """Whole photo, then one level close-up per entry of looks (side of the square in counter widths)."""
    rect = locate(model, im, device)
    for zoom in looks if rect else ():
        deg, centre, w, _ = rect
        side = max(int(round(w * zoom)), 16)
        r = math.radians(deg)
        ax, dn = np.array([math.cos(r), math.sin(r)]), np.array([-math.sin(r), math.cos(r)])
        o = centre - (ax + dn) * side / 2
        view = im.transform((side, side), Image.AFFINE, (ax[0], dn[0], o[0], ax[1], dn[1], o[1]), Image.BILINEAR)
        got = locate(model, view, device)
        if got is None:
            break
        turn = wrap(deg + got[0], model.ends)
        rect = turn, o + ax * got[1][0] + dn * got[1][1], got[2], got[3]
    return rect


def kaggle(final):
    """Photos of the Kaggle test, clean ones or the others; read one at a time."""
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "kaggle_clean.txt"), encoding="utf8") as h:
        clean = set(h.read().split())
    d = "data/train/kaggle_toloka/"
    with open(d + "data.csv", encoding="utf8") as h:
        rows = [r for r in csv.DictReader(h) if (r["photo_name"] in clean) == final]
    for r in rows:
        im = ImageOps.exif_transpose(Image.open(d + "images/" + r["photo_name"])).convert("RGB")
        q = np.array([[a["x"] * im.width, a["y"] * im.height] for a in json.loads(r["location"].replace("'", '"'))["data"]])
        e = q.max(0) - q.min(0)
        if e[1] <= e[0]:
            yield r["photo_name"], im, q, r["value"]


READERS = ("attention_clean", "attention_clean_s1", "attention_clean_s2")     # those trained are scored


def test(name, final, looks, wider, taller, device):
    model = load(f"work/runs/{name}/last.pt", device)
    cuts, values, off, lost, misplaced, ends = [], [], [], 0, bad_outlines(), []
    for photo, im, q, value in kaggle(final):
        rect, true = find(model, im, device, looks), f.tight_rect(q)
        values.append(value)
        if rect is None:
            lost += 1
            cuts.append(np.zeros((f.p.H, f.p.W, 3), np.uint8))
            continue
        cuts.append(f.cut(im, (rect[0], rect[1], rect[2] * wider, rect[3] * taller)))
        if photo in misplaced:
            continue                                            # nothing to compare the rectangle with
        ends.append(math.cos(math.radians(rect[0] - true[0])) > 0)      # these photos are upright
        off.append((abs((rect[0] - true[0] + 90) % 180 - 90), np.linalg.norm(rect[1] - true[1]) / true[3],
                    rect[2] / true[2], rect[3] / true[3]))
    res = {"photos": len(values), "not_found": lost, "rule": "nearest", "looks": list(looks), "wider": wider,
           "taller": taller}
    for k, col in zip(("tilt_off_deg", "centre_off_heights", "width_ratio", "height_ratio"), np.array(off).T):
        res[k + "_10_50_90"] = np.percentile(col, [10, 50, 90]).round(3).tolist()
    if model.ends:
        res["end_right"] = round(float(np.mean(ends)), 4)
    for run in READERS:
        if not os.path.exists(f"work/runs/{run}/last.pt"):
            print(f"no reader {run}: not scored", flush=True)
            continue
        reader = MeterNet("attention", 1.0).to(device).eval()
        reader.load_state_dict(torch.load(f"work/runs/{run}/last.pt", weights_only=False, map_location=device)["model"])
        res[run] = round(float(np.mean([f.right(a[0], v) for a, v in zip(f.read(reader, cuts, device), values)])), 4)
    print("RESULT", json.dumps(res), flush=True)
    with open(f"work/runs/{name}/kaggle_{'final' if final else 'tuning'}.jsonl", "a") as h:
        h.write(json.dumps(res) + "\n")


def train(name, epochs, device, workers, seed=0, longer=1.0, shine=0.0, ends=False):
    out = f"work/runs/{name}"
    if os.path.exists(f"{out}/last.pt"):
        raise SystemExit(f"{out} already holds a model")
    torch.manual_seed(seed)
    np.random.seed(seed)
    os.makedirs(out, exist_ok=True)
    model = BoxFinder(ends).to(device)
    print(f"parameters {sum(q.numel() for q in model.parameters()):,}", flush=True)
    sets = [Photos(s, ends) for s in ("train", f.cache("full"), f.cache("near"))]
    weights = [share / len(d) for d, share in zip(sets, (0.25, 0.25, 0.5)) for _ in range(len(d))]
    loader = DataLoader(ConcatDataset(sets), 96, sampler=WeightedRandomSampler(weights, 32768, replacement=True),
                        num_workers=workers, pin_memory=device == "cuda", persistent_workers=workers > 0, drop_last=True)
    val = DataLoader(Photos("test", ends), 96, num_workers=min(workers, 2))
    settings = [epochs, seed, longer, shine] + ([True] if ends else [])
    opt = torch.optim.AdamW(model.parameters(), 3e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * len(loader), pct_start=0.08)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    first, state = 0, f"{out}/state.pt"                         # a stopped run goes on from its last epoch
    if os.path.exists(state):
        old = torch.load(state, map_location=device, weights_only=False)
        if old["settings"] != settings:
            raise SystemExit(f"{state} is from a run with other settings")
        for part, name_ in ((model, "model"), (opt, "opt"), (sched, "sched"), (scaler, "scaler")):
            part.load_state_dict(old[name_])
        first = old["epoch"]
        torch.manual_seed(seed + 1000 * first)                  # new random pictures, not the first ones again
        print(f"going on after epoch {first}", flush=True)
    for epoch in range(first, epochs):
        model.train()
        start, sums = time.time(), np.zeros(2)
        for x, g in loader:
            x, y, g = augment(x.to(device, non_blocking=True), g.to(device, non_blocking=True), longer, shine)
            with torch.autocast(device, enabled=device == "cuda"):
                mask, box = model(x)
            mask, box = mask.float(), box.float()
            prob = mask.sigmoid()
            dice = 1 - (2 * (prob * y).sum((1, 2, 3)) + 1) / (prob.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
            seg, geo = F.binary_cross_entropy_with_logits(mask, y) + dice.mean(), box_loss(box, g)
            opt.zero_grad(set_to_none=True)
            scaler.scale(seg + 0.3 * geo).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            sums += seg.item(), geo.item()
        model.eval()
        inter = union = geo = 0.0
        told = np.zeros(2)
        with torch.no_grad():
            for x, g in val:
                g = g.to(device)
                mask, box = model(x.to(device).float() / 255)
                true = inside(g, S // 2)[:, None]
                inter += ((mask > 0) & true).sum().item()
                union += ((mask > 0) | true).sum().item()
                geo += box_loss(box, g).item() / len(val)
                if ends:
                    told += end_right(box, g)
        line = {"epoch": epoch + 1, "mask_loss": round(sums[0] / len(loader), 4), "box_loss": round(sums[1] / len(loader), 4),
                "test_mask_iou": round(inter / max(union, 1), 4), "test_box_loss": round(geo, 4),
                "seconds": round(time.time() - start)}
        if ends:
            line["test_end_right"] = round(told[0] / max(told[1], 1), 4)
        print(json.dumps(line), flush=True)
        torch.save({"epoch": epoch + 1, "settings": settings, "model": model.state_dict(),
                    "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict()}, state + ".tmp")
        os.replace(state + ".tmp", state)
    torch.save(model.state_dict(), f"{out}/last.pt")            # only a finished run has this file
    os.remove(state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("train", "test"))
    ap.add_argument("run")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--longer", type=float, default=1.0, help="stretch half of the training strips by up to this")
    ap.add_argument("--shine", type=float, default=0.0, help="share of training photos with glare spots")
    ap.add_argument("--ends", action="store_true", help="also learn which end is left (tools/finder_ends.py)")
    ap.add_argument("--final", action="store_true", help="score the clean photos, once tuning is over")
    ap.add_argument("--looks", type=float, nargs="*", default=(2.0, 2.0))
    ap.add_argument("--wider", type=float, default=1.0)
    ap.add_argument("--taller", type=float, default=1.0)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.what == "train":
        train(a.run, a.epochs, device, a.workers, a.seed, a.longer, a.shine, a.ends)
    else:
        test(a.run, a.final, a.looks, a.wider, a.taller, device)


if __name__ == "__main__":
    main()
