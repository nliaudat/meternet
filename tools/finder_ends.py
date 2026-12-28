"""Which end of each finder training counter is the left one, for finder_box.py train --ends.

    docker compose run --rm meternet python tools/finder_ends.py

Digit boxes and masks say where a counter is, not which way it reads, so the up/down network
(tools/updown.py) is asked once per source photo, at full resolution. Writes {split}_end.npy next to
each prepared set: 1 if the rectangle's width vector already points the reading way, -1 if it points
back, 0 if unknown. Also writes work/merge/ends.png, a sheet of cuts to check by eye.
"""
import json, math, os, sys
from multiprocessing import Pool
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import finder as f, finder_box as fb, train as t, updown

SURE = 1.0          # least difference between the two ways round, in logits, for a label to count
TRAIN = f"{f.DET}train/"


def source_rect(src):
    """(image, centre, half-width vector, half-height vector) in pixels of a source photo, or None."""
    kind, item = src
    if kind == "boxes":
        got = fb.full_view(item)
        if got is None or got[2] is None:
            return None
        return (f.p.turned_picture(item[0], item[2]), *got[2])
    split, name = item
    im = Image.open(f"{f.DET}{split}/{split}_img/{name}").convert("RGB")
    mask = Image.open(f"{f.DET}{split}/{split}_seg_label/{name}").convert("L").resize((f.S, f.S), Image.BILINEAR)
    got = fb.rect_from_mask(np.asarray(mask))
    if got is None:
        return None
    k = np.array(im.size) / 2
    return im, (got[0] + 1) * k, got[1] * k, got[2] * k


class Cuts(Dataset):
    def __init__(self, sources):
        self.sources = sources

    def __len__(self):
        return len(self.sources)

    def __getitem__(self, i):
        got = source_rect(self.sources[i])
        if got is None:
            return np.zeros((f.p.H, f.p.W, 3), np.uint8), np.zeros(2)
        im, centre, a, b = got
        w = math.hypot(*a)
        h = abs(a[0] * b[1] - a[1] * b[0]) / w
        cut = f.cut(im, (math.degrees(math.atan2(a[1], a[0])), centre, 2 * w, 2 * h))
        return np.array(cut), a / w


def image_size(path):
    with Image.open(path) as im:
        return im.size


def has_mask(path):
    with Image.open(path) as m:
        return m.convert("L").point(lambda v: 255 if v > 127 else 0).getbbox() is not None


def rows():
    """{split: [(source, (x, y) scale of the prepared view) per prepared photo]}, in prepared order."""
    full = f.full_counters()
    boxes = [("boxes", item) for item in full]
    out = {}
    with Pool(8) as pool:                                       # opening the photos is the slow part
        for split in ("train", "test"):
            names = sorted(os.listdir(f"{f.DET}{split}/{split}_img"))
            if split == "test":
                names = [names[i] for i in np.linspace(0, len(names) - 1, 3000).astype(int)]
            sizes = pool.map(image_size, [f"{f.DET}{split}/{split}_img/{n}" for n in names], chunksize=32)
            out[split] = [(("mask", (split, n)), size) for n, size in zip(names, sizes)]
        views = pool.map(fb.full_view, full, chunksize=32)
        out[f.cache("full")] = [(s, got[0]) for s, got in zip(boxes, views) if got is not None]
        rng = np.random.default_rng(0)                              # as finder.prepare_near picks them
        dryad = sorted(os.listdir(f"{TRAIN}train_img"))
        first = [dryad[i] for i in rng.choice(len(dryad), min(12000, len(dryad)), replace=False)]
        marked = pool.map(has_mask, [f"{TRAIN}train_seg_label/{n}" for n in first], chunksize=32)
        near = [(("mask", ("train", n)), (1, 1)) for n, ok in zip(first, marked) if ok]
        pick = rng.choice(len(full), min(12000, len(full)), replace=False)
        made = pool.map(fb.near_view, [(full[i], int(i)) for i in pick], chunksize=32)
        near += [(boxes[i], (1, 1)) for i, got in zip(pick, made) if got is not None]
    out[f.cache("near")] = near
    print("sources listed", {k: len(v) for k, v in out.items()}, flush=True)
    return out


def key(src):
    kind, item = src
    return f"{kind} {item[0]}" if kind == "boxes" else f"{kind} {item[0]}/{item[1]}"


def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sets = rows()
    sources = list({key(s): s for v in sets.values() for s, _ in v}.values())
    print("source photos", len(sources), flush=True)
    model = updown.load(device)
    way, sure, sheet = {}, [], []
    loader = DataLoader(Cuts(sources), 128, num_workers=6)
    done = 0
    for cuts, axes in loader:
        with torch.no_grad():
            x = t.augment(cuts.permute(0, 3, 1, 2).to(device), False)
            score = (model(x) - model(x.flip(2, 3))).cpu().numpy()       # above 0: the cut is upside down
        for cut, axis, s in zip(cuts.numpy(), axes.numpy(), score):
            known = abs(s) >= SURE and axis.any()
            way[key(sources[done])] = -axis * np.sign(s) if known else np.zeros(2)
            if axis.any():
                sure.append(abs(float(s)))
                sheet.append((cut[::-1, ::-1] if s > 0 else cut, known))
            done += 1
        if done % 6400 < 128:
            print("asked", done, flush=True)

    for split, v in sets.items():
        g = fb.geometry(split)
        if len(g) != len(v):
            raise SystemExit(f"{split}: {len(v)} sources for {len(g)} prepared photos")
        dot = np.array([(g[i, 2:4] * np.array(scale)) @ way[key(s)] for i, (s, scale) in enumerate(v)])
        end = np.sign(dot).astype(np.int8)
        np.save(f"{f.PREP}/{split}_end.npy", end)
        used = (g[:, 2:] != 0).any(1)
        level = used & (end != 0) & (np.abs(g[:, 2] * [s[0] for _, s in v]) > np.abs(g[:, 3] * [s[1] for _, s in v]))
        right = np.mean((end * g[:, 2])[level] > 0)
        print("RESULT", json.dumps({"split": split, "photos": len(v), "with_rectangle": int(used.sum()),
                                    "labelled": int((used & (end != 0)).sum()),
                                    "of_level_ones_reading_left_to_right": round(float(right), 4)}), flush=True)

    os.makedirs("work/merge", exist_ok=True)
    print("score 1/5/10/50 percentile", np.percentile(sure, [1, 5, 10, 50]).round(2).tolist(), flush=True)
    pick = np.random.default_rng(1).choice(len(sheet), 80, replace=False)
    page = Image.new("RGB", (4 * 330, 20 * 58), "white")
    for n, i in enumerate(pick):
        cut, known = sheet[i]
        x, y = (n % 4) * 330, (n // 4) * 58
        page.paste(Image.fromarray(np.ascontiguousarray(cut)), (x, y))
        if not known:
            page.paste((255, 0, 0), (x + 320, y, x + 326, y + 48))
    page.save("work/merge/ends.png")


if __name__ == "__main__":
    main()
