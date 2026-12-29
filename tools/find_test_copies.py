"""List training photos that are copies of Kaggle test photos.

    python tools/find_test_copies.py [output folder]

Every photo with digit boxes is checked, also the vertical and tilted ones only the finder uses.
Run it outside Docker, or give a folder under work/: the container mounts tools/ read-only.

Any one of these signs is enough:
- the file still carries the name of the Kaggle photo (id_632_value_1369_0...). This was missed until
  2026-12-27: 1,482 such files, copies of 64 of the 169 clean test photos among them, stayed in training;
- the picture looks the same (whole or centre square, any quarter turn, mirrored);
- its label is 7 or 8 digits in a row of a Kaggle reading (many labels leave out a leading zero). Shorter
  labels match by chance: of 7,587 windows with 5 digits and 4,105 with 6 that fit a Kaggle reading and
  carry no Kaggle name, the 24 viewed, best matches first, were all other meters.
Writes tools/test_copies.txt (training files to leave out) and tools/kaggle_clean.txt (test photos
with no copy found). Copies that were re-cropped and relabelled partly may still slip through.
"""
import csv, glob, json, os, re, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageOps

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import prepare as p
from reading import kaggle_digits

THRESHOLD = 0.90


def feat(im):
    a = np.asarray(im.convert("L").resize((24, 24), Image.BILINEAR), np.float32)
    a -= a.mean()
    return a / (np.linalg.norm(a) + 1e-6)


def train_one(path):
    return feat(Image.open(path))


def test_one(path):
    im = ImageOps.exif_transpose(Image.open(path))
    out = []
    for base in (im, ImageOps.mirror(im)):
        w, h = base.size
        s = min(w, h)
        for crop in (base, base.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))):
            out += [feat(crop.rotate(a, expand=True)) for a in (0, 90, 180, 270)]
    return np.stack(out)


def kaggle_name(path):
    """id_632_value_1369_0 from a file name that still holds it, else None."""
    m = re.search(r"id_\d+_value_\d+_\d+", os.path.basename(path.replace("\\", "/")))
    return m and m.group(0)


def pieces(value, shortest=7):
    """Every run of 7 or 8 digits in the 8 wheels of a Kaggle value; 302.18 shows 00302180."""
    whole, _, frac = str(round(float(value), 3)).partition(".")
    text = whole.zfill(5) + ("" if frac == "0" else frac).ljust(3, "0")
    return {text[i:j] for i in range(len(text)) for j in range(i + shortest, len(text) + 1)}


def readings(d):
    """Digits along the counter, both ways round: a turned photo may run right to left or upwards."""
    wide = max(v[3] for v in d) - min(v[1] for v in d) >= max(v[4] for v in d) - min(v[2] for v in d)
    text = "".join(v[0] for v in sorted(d, key=lambda v: v[1] + v[3] if wide else v[2] + v[4]))
    return text, text[::-1]


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else here
    labels = {path.replace("\\", "/"): readings(d) for path, d in p.boxed_photos() if len(d) >= 1}
    paths = sorted(labels)
    d = "data/train/kaggle_toloka/"
    photos = {r["photo_name"]: kaggle_digits(r["value"]) for r in csv.DictReader(open(d + "data.csv", encoding="utf8"))}
    names = sorted(photos)
    with Pool(8) as pool:
        tr = np.stack(pool.map(train_one, paths, chunksize=64)).reshape(len(paths), -1)
        te = np.stack(pool.map(test_one, [d + "images/" + n for n in names], chunksize=8))
    sim = np.stack([(one.reshape(-1, 576) @ tr.T).max(0) for one in te])       # photo by photo: less memory
    values = {r["photo_name"]: r["value"] for r in csv.DictReader(open(d + "data.csv", encoding="utf8"))}
    owner = {}                                                                  # piece of a reading -> photos
    for n in names:
        for piece in pieces(values[n]) | ({photos[n]} if len(photos[n]) >= 7 else set()):
            owner.setdefault(piece, set()).add(n)
    stem = {os.path.splitext(n)[0]: n for n in names}
    copied, by_name, by_label = set(), [], []
    for q in paths:
        n = kaggle_name(q)
        by_name.append(n is not None)
        copied |= {stem[n]} if n in stem else set()
        # the last wheel may be rounded the other way, so 8 digits also match without it
        fits = set().union(*(owner.get(t, set()) for a in labels[q] for t in ({a, a[:-1]} if len(a) >= 8 else {a})))
        by_label.append(bool(fits))
        copied |= fits
    by_picture = sim.max(0) > THRESHOLD
    drop = [q for i, q in enumerate(paths) if by_name[i] or by_picture[i] or by_label[i]]
    clean = [n for i, n in enumerate(names) if sim[i].max() <= THRESHOLD and n not in copied]
    open(os.path.join(out, "test_copies.txt"), "w", encoding="utf8", newline="\n").write("\n".join(drop) + "\n")
    open(os.path.join(out, "kaggle_clean.txt"), "w", encoding="utf8", newline="\n").write("\n".join(clean) + "\n")
    print(f"training photos {len(paths)}: leave out {len(drop)} ({sum(by_name)} by name, "
          f"{int(by_picture.sum())} by picture, {sum(by_label)} by label)")
    print(f"kaggle photos {len(names)}: {len(clean)} with no copy found")
