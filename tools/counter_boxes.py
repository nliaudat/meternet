"""Merge the digit boxes of each photo into one counter box, for finder training.

    docker compose run --rm meternet python tools/counter_boxes.py [--min-wheels 6] [--preview 24]

Writes work/counters/counters.csv, one line per photo; data/ is only read. Columns:

    path, width, height          the photo
    class, xmin, ymin, xmax, ymax   one upright "counter" box
    from                         "label" (the set's own counter box) or "digits" (all digit boxes merged)
    cx, cy, w, h, angle          the tilted rectangle (finder_box.rect_from_boxes), empty if it cannot be
                                 worked out; angle in degrees, known only up to a half turn
    wheels                       digit boxes on the photo
    tight                        1 if the counter fills 60% or more of the picture (finder.py skips those)

A photo with a box of class "counter" (lquintero07) keeps that box: its digit boxes cover the black wheels
only. Any other photo needs --min-wheels digit boxes, so that a counter with unboxed wheels is not cut
short. Copies of Kaggle test photos (tools/test_copies.txt) are left out.

finder.py and finder_box.py do not read this file: they merge the boxes themselves as they load.
"""
import argparse, collections, csv, glob, math, os, sys
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prepare as p
import finder_box as fb

OUT = "work/counters"
FIELDS = "path width height class xmin ymin xmax ymax from cx cy w h angle wheels tight".split()


def labels():
    """{photo path: ((width, height), digit boxes, counter boxes)}"""
    out = {}
    for folder in p.ROBOFLOW + ("lquintero07",):
        for a in sorted(glob.glob(f"data/train/{folder}/*/_annotations.csv")):
            with open(a, encoding="utf8") as f:
                for r in csv.DictReader(f):
                    path = os.path.join(os.path.dirname(a), r["filename"]).replace("\\", "/")
                    size = (int(r["width"]), int(r["height"]))
                    _, digits, counters = out.setdefault(path, (size, [], []))
                    box = [int(r[k]) for k in ("xmin", "ymin", "xmax", "ymax")]
                    if r["class"] == "counter":
                        counters.append(box)
                    elif len(r["class"]) == 1 and r["class"].isdigit():
                        digits.append(box)
    return out


def one_box(size, digits, counters, min_wheels):
    """One line for a photo without its path, or a string saying why there is none."""
    if len(counters) > 1:
        return "several counter boxes"
    if not counters and len(digits) < min_wheels:
        return "too few wheels boxed"
    b = np.array(counters or digits)
    box = [max(int(b[:, 0].min()), 0), max(int(b[:, 1].min()), 0),
           min(int(b[:, 2].max()), size[0]), min(int(b[:, 3].max()), size[1])]
    if box[2] <= box[0] or box[3] <= box[1] or min(size) <= 0:
        return "box outside the picture"
    row = dict(zip(FIELDS[1:], [*size, "counter", *box, "label" if counters else "digits"]))
    # digit boxes that stop short of a labelled counter would give a rectangle that is too short
    rect = fb.rect_from_boxes(digits) if not counters and len(digits) >= 2 else None
    if rect is not None:
        centre, a, c = rect
        row.update(cx=round(float(centre[0]), 1), cy=round(float(centre[1]), 1),
                   w=round(2 * math.hypot(*a), 1), h=round(2 * math.hypot(*c), 1),
                   angle=round((math.degrees(math.atan2(a[1], a[0])) + 90) % 180 - 90, 1))
    row["wheels"] = len(digits)
    row["tight"] = int(max((box[2] - box[0]) / size[0], (box[3] - box[1]) / size[1]) >= 0.6)
    return row


def preview(rows, n):
    """A sheet of photos with both boxes drawn, to check by eye: green upright, red tilted."""
    page = Image.new("RGB", (4 * 400, -(-n // 4) * 400), "white")
    for k, i in enumerate(np.random.default_rng(0).permutation(len(rows))[:n]):
        r = rows[i]
        im = Image.open(r["path"]).convert("RGB")
        draw, line = ImageDraw.Draw(im), max(2, max(im.size) // 250)
        draw.rectangle([r["xmin"], r["ymin"], r["xmax"], r["ymax"]], outline=(0, 255, 0), width=line)
        if "cx" in r:
            t = math.radians(r["angle"])
            u, v = np.array([math.cos(t), math.sin(t)]) * r["w"] / 2, np.array([-math.sin(t), math.cos(t)]) * r["h"] / 2
            mid = np.array([r["cx"], r["cy"]])
            q = [tuple(mid + x) for x in (-u - v, u - v, u + v, -u + v)]
            draw.line(q + q[:1], fill=(255, 0, 0), width=line)
        im.thumbnail((400, 400))
        page.paste(im, ((k % 4) * 400, (k // 4) * 400))
    page.save(f"{OUT}/preview.jpg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-wheels", type=int, default=6, help="digit boxes needed where there is no counter box")
    ap.add_argument("--preview", type=int, default=24, help="photos on the check sheet, 0 for none")
    a = ap.parse_args()
    copies, rows, left = p.test_copies(), [], collections.Counter()
    for path, (size, digits, counters) in labels().items():
        if path in copies:
            left["copy of a test photo"] += 1
            continue
        row = one_box(size, digits, counters, a.min_wheels)
        if isinstance(row, str):
            left[row] += 1
        else:
            rows.append({"path": path, **row})
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/counters.csv", "w", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, FIELDS)
        out.writeheader()
        out.writerows(rows)
    print(f"{len(rows)} photos written to {OUT}/counters.csv")
    print("  box from", dict(collections.Counter(r["from"] for r in rows)))
    print("  with a tilted rectangle", sum("cx" in r for r in rows), "| tight crops", sum(r["tight"] for r in rows))
    print("  left out", dict(left))
    if a.preview and rows:
        preview(rows, a.preview)
        print(f"  check sheet {OUT}/preview.jpg")


if __name__ == "__main__":
    main()
