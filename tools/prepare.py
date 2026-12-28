"""Cut every source down to counter-window images of one size.

Out, in work/prepared/:
  <split>_x.npy   uint8 (n, 56, 352, 3)  window with a margin; training crops 48x320 from it
  <split>_y.npy   int16 (n, 10)          wheel position 0-99 (tenths), 100 blank, -1 not labelled
  <split>_s.npy   str   (n,)             reading to compare against (tests)
  <split>_c.npy   uint8 (n,)             1 if the label is coarse (whole digits only)
  crops_x.npy / crops_y.npy              single wheels for synthetic strips
"""
import collections, csv, glob, json, os, re, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import captures as c
from reading import bad_outlines, digit, kaggle_digits

H, W, SLOTS, BLANK, IGNORE = 56, 352, 10, 100, -1
MARGIN_X, MARGIN_Y = 0.045, 0.083          # (56-48)/48 / 2 and (352-320)/320 / 2, per side
OUT = "work/prepared"
DIGITS = "digits"                           # single-wheel datasets, mounted by compose.yaml
SHIFT = {"uploads_27.09.2026_decale_gauche": -0.0225}


def window(im, x0, y0, x1, y1):
    mx, my = (x1 - x0) * MARGIN_X, (y1 - y0) * MARGIN_Y
    im = im.crop((round(x0 - mx), round(y0 - my), round(x1 + mx), round(y1 + my)))
    return np.asarray(im.resize((W, H), Image.BILINEAR), np.uint8)


def slots(positions, rest):
    y = np.full(SLOTS, rest, np.int16)
    y[:len(positions)] = positions
    return y


# ---- own captures ----------------------------------------------------------
def own_one(row):
    im, m = c.load(os.path.join(c.ROOT, row["path"].replace("\\", "/")))   # labels may come from Windows
    dx = round(SHIFT.get(row["batch"], 0.0) * im.width)
    b = [d["box"] for d in m["digits"]]
    x = window(im, min(v[0] for v in b) + dx, min(v[1] for v in b),
               max(v[0] + v[2] for v in b) + dx, max(v[1] + v[3] for v in b))
    pos = [round(float(p) * 10) % 100 for p in row["positions"].split()]
    return x, slots(pos, BLANK), row["reading"], 0


def own_rows():
    rows = [r for r in csv.DictReader(open("work/labels/labels.csv", encoding="utf8"))
            if r["status"] == "anchor"]
    train, val = [], []
    for meter in ("coldwater", "hotwater"):
        m = sorted((r for r in rows if r["meter"] == meter), key=lambda r: int(r["time"]))
        cut = int(len(m) * 0.9)              # most recent 10% held out
        train += m[:cut]
        val += m[cut:]
    return train, val


# ---- box-annotated sets ----------------------------------------------------
# the Roboflow downloads with a box on each wheel, one folder each under data/train/
ROBOFLOW = ("d1_640x480", "d3_1024x1024", "d5_640x640", "d7", "pwa.v1i.tensorflow",
            "water-meter-detection.v1i.tensorflow")


def boxed_photos(folders=ROBOFLOW + ("lquintero07",)):
    """(image path, [[digit, x0, y0, x1, y1], ...]) for every photo with digit boxes."""
    for folder in folders:
        for a in glob.glob(f"data/train/{folder}/*/_annotations.csv"):
            per = collections.defaultdict(list)
            for r in csv.DictReader(open(a, encoding="utf8")):
                if r["class"].isdigit() and len(r["class"]) == 1:
                    per[r["filename"]].append([r["class"]] + [int(r[k]) for k in ("xmin", "ymin", "xmax", "ymax")])
            for name, d in per.items():
                yield os.path.join(os.path.dirname(a), name), d


def test_copies():
    """Training photos that are copies of Kaggle test photos (tools/find_test_copies.py)."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_copies.txt"), encoding="utf8") as f:
        return set(f.read().split("\n"))


def boxed_rows(skip_copies=True):
    """(image path, digit string, [x0, y0, x1, y1]) from TensorFlow-style csv annotations.

    Copies of Kaggle test photos (tools/find_test_copies.py) are left out.
    """
    out = []
    copies = test_copies() if skip_copies else set()
    for path, d in boxed_photos():
        d.sort(key=lambda v: v[1] + v[3])
        if not 4 <= len(d) <= SLOTS:
            continue
        x0, y0 = min(v[1] for v in d), min(v[2] for v in d)
        x1, y1 = max(v[3] for v in d), max(v[4] for v in d)
        h = np.median([v[4] - v[2] for v in d])
        if x1 - x0 < 2 * (y1 - y0) or y1 - y0 > 1.8 * h:    # vertical or strongly tilted
            continue
        if path.replace("\\", "/") in copies:
            continue
        out.append((path, "".join(v[0] for v in d), [x0, y0, x1, y1]))
    return out


def boxed_one(row):
    path, text, box = row
    x = window(Image.open(path).convert("RGB"), *box)
    # Where every wheel is labelled, the empty slots are blank, so the model learns where to stop.
    # lquintero07 boxes only the black wheels, and some short Roboflow readings miss one.
    complete = "lquintero07" not in path and len(text) >= 6
    return x, slots([10 * int(ch) for ch in text], BLANK if complete else IGNORE), text, 1


# ---- tests on unseen meters ------------------------------------------------
def test_item(x, text):
    return x, np.full(SLOTS, IGNORE, np.int16), text, 1


def kaggle():
    d, misplaced = "data/train/kaggle_toloka/", bad_outlines()
    for r in csv.DictReader(open(d + "data.csv", encoding="utf8")):
        if r["photo_name"] in misplaced:
            continue
        pts = json.loads(r["location"].replace("'", '"'))["data"]
        # the outlines refer to the upright picture, so apply the EXIF rotation first
        im = ImageOps.exif_transpose(Image.open(d + "images/" + r["photo_name"])).convert("RGB")
        xs, ys = [p["x"] * im.width for p in pts], [p["y"] * im.height for p in pts]
        if max(ys) - min(ys) > max(xs) - min(xs):            # counter lies on its side: not handled
            continue
        yield test_item(window(im, min(xs), min(ys), max(xs), max(ys)), r["value"])


def scut():
    d = "data/train/scut_wmn/"
    for lab, folder in (("easy_samples_labels.txt", "easy_samples"),
                        ("difficult_samples_test_labels.txt", "difficult_samples")):
        for line in open(d + lab, encoding="utf8"):
            if not line.strip():
                continue
            name, text = line.split()
            path = os.path.join(d, folder, name)
            if os.path.exists(path):
                im = Image.open(path).convert("RGB")
                yield test_item(window(im, 0, 0, im.width, im.height), text)


def ufpr():
    """UFPR-AMR counter crops with their 5-digit reading (research licence).

    Read from extracted_digits/ (extract_parquet.py writes it): <reading>.jpg, or <reading>_<row>.jpg.
    LCD and unreadable windows (tools/ufpr_lcd_rows.csv, marked by eye) are left out: not wheels.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "ufpr_lcd_rows.csv"), encoding="utf8") as f:
        lcd = {(r["split"], r["file"]) for r in csv.DictReader(f)}
    files = sorted(glob.glob("data/train/UFPR-AMR/extracted_digits/*/*.jpg"))
    if not files:
        raise SystemExit("no images in data/train/UFPR-AMR/extracted_digits: run extract_parquet.py there")
    for path in files:
        split, name = os.path.basename(os.path.dirname(path)), os.path.basename(path)
        if (split, name) in lcd:
            continue
        text = name[:-4].split("_")[0].zfill(5)             # the reading lost its leading zeros
        im = Image.open(path).convert("RGB")
        yield window(im, 0, 0, im.width, im.height), slots([10 * int(ch) for ch in text], BLANK), text, 1


def scut_train():
    d = "data/train/scut_wmn/"
    for line in open(d + "difficult_samples_train_labels.txt", encoding="utf8"):
        if not line.strip():
            continue
        name, text = line.split()
        path = d + "difficult_samples/" + name
        if os.path.exists(path):
            im = Image.open(path).convert("RGB")
            yield window(im, 0, 0, im.width, im.height), slots([10 * int(ch) for ch in text], BLANK), text, 1


def wmeter(split):
    """Counter windows of WMeter5K. In a window's code, v marks a wheel between two digits.

    The reading takes the lower digit. For the last wheel its first decimal tells how far it has turned,
    so from .7 the label is the next number, as in labels_10.txt (reading.digit).
    """
    d = "data/train/WMeter5K/"
    for line in open(d + f"label_{split}.txt", encoding="utf8").read().splitlines():
        name, entries, reading = line.split("\t")
        for e in entries.strip(";").split(";"):
            quad, code = e.rsplit("/", 1)
            n = len(code.replace("v", ""))
            if len(code) <= 2 or n < 4:
                continue
            q = np.array(list(map(int, quad.split(","))), float).reshape(4, 2)
            tl, tr, br, bl = q
            size = (int(np.linalg.norm(tr - tl)), int(np.linalg.norm(bl - tl)))
            if size[0] < size[1]:
                continue
            im = Image.open(d + "images/" + os.path.basename(name)).convert("RGB")
            flat = im.transform(size, Image.QUAD, tuple(np.concatenate([tl, bl, br, tr])), Image.BILINEAR)
            whole, _, frac = reading.partition(".")
            number = int(whole) + (code.endswith("v") and frac[:1] >= "7")
            yield test_item(window(flat, 0, 0, *size), str(number).zfill(n)[-n:])


def dryad(digits, split):
    """Dryad word-wheel windows (doi:10.5061/dryad.7d7wm3860), turned upright.

    The "reversed" column is right except in the 5-digit training set, where it is random. There
    the orientation comes from tools/dryad_orientation.csv (a model read each image both ways and
    the label chose); images it could not settle are left out.

    Training windows with a wrong label (tools/dryad_bad_windows.csv) are left out too.
    """
    d = "data/train/dryad_wordwheel/"
    base = f"{d}recognition/recognition_{digits}-digit/{split}/"
    labels = f"{base}{digits}-digit_{split}_rec_label_CSV.csv"
    studied = digits == 5 and split == "train"
    if studied:
        labels = d + "revised_recognition_5-digit_train_label/5-digit_train_rec_label_CSV.csv"
        here = os.path.dirname(os.path.abspath(__file__))
        turns = {r["file"]: r["turn_by_label"] == "1"
                 for r in csv.DictReader(open(os.path.join(here, "dryad_orientation.csv"), encoding="utf8"))
                 if r["digits"] == "5" and r["split"] == "train" and r["sure"] == "1"}
    bad = set()
    if split == "train":
        here = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(here, "dryad_bad_windows.csv"), encoding="utf8") as f:
            bad = {r["file"] for r in csv.DictReader(f) if r["digits"] == str(digits)}
    for row in csv.reader(open(labels, encoding="utf-8-sig")):
        name, text = row[0], row[1]
        if len(text) != digits or name in bad or (studied and name not in turns):
            continue
        im = Image.open(f"{base}{digits}-digit_{split}_img/{name}").convert("RGB")
        if turns[name] if studied else row[2] == "1":
            im = im.rotate(180)
        # the window shows only the labelled wheels, so the other slots are blank
        yield window(im, 0, 0, im.width, im.height), slots([10 * int(ch) for ch in text], BLANK), text, 1


# ---- badger-55 (one meter, fixed camera) -------------------------------------
BADGER = "data/train/badger55/"                  # captures.csv, slots.csv: unpacked from the parquet files
BADGER_BOX = (542, 408, 1192, 488)              # the 8 wheels in the first 1920x1080 frame
BADGER_VIEW = (450, 300, 1474, 556)             # part of the frame used to follow the camera


def badger_digit(theta, digit_):
    """Wheel angle (36 degrees a digit) by the .7 rule; the given digit where there is no angle."""
    return int(digit(round(theta / 3.6))) if theta is not None else digit_


def view(im):
    g = np.asarray(im.crop(BADGER_VIEW).convert("L"), np.float32)
    g = np.abs(np.diff(g, axis=1, prepend=g[:, :1])) + np.abs(np.diff(g, axis=0, prepend=g[:1]))
    return np.fft.rfft2(g - g.mean())


def badger():
    """(window, positions, reading, 1) of every full frame, cut where the camera then stood; ? = not checked."""
    rows = sorted(csv.DictReader(open(BADGER + "captures.csv", encoding="utf8")), key=lambda r: r["captured_at"])
    first = view(Image.open(BADGER + rows[0]["file"]))
    for r in rows:
        im = Image.open(BADGER + r["file"]).convert("RGB")
        h, w = BADGER_VIEW[3] - BADGER_VIEW[1], BADGER_VIEW[2] - BADGER_VIEW[0]
        corr = np.fft.irfft2(view(im) * np.conj(first), (h, w))
        dy, dx = np.unravel_index(corr.argmax(), corr.shape)
        dy, dx = (dy + h // 2) % h - h // 2, (dx + w // 2) % w - w // 2
        x0, y0, x1, y1 = BADGER_BOX
        digits = [badger_digit(a, d) for a, d in zip(json.loads(r["thetas_deg"]), json.loads(r["digits"]))]
        # only wheels a person checked: those taken from the meter's radio are sometimes wrong
        known = json.loads(r["truth_known"])
        yield (window(im, x0 + dx, y0 + dy, x1 + dx, y1 + dy),
               slots([10 * d if k else IGNORE for d, k in zip(digits, known)], BLANK),
               "".join(str(d) if k else "?" for d, k in zip(digits, known)), 1)


def badger_crops():
    """(path, digit, box) of the single wheels; the box cuts the white plate around the wheel away."""
    with open(BADGER + "slots.csv", encoding="utf8") as f:
        return [(BADGER + r["file"], badger_digit(float(r["theta_deg"]), int(r["digit"])), (0.24, 0.12, 0.76, 0.88))
                for r in csv.DictReader(f)]


# ---- single wheels ---------------------------------------------------------
def crop_rows():
    """(path, digit 0-9) for every labelled wheel of every dataset in DIGITS.

    DIGITS is the datasets/ folder of https://github.com/nliaudat/digit_recognizer, read only. The label
    files count, not the file names: in several sets they disagree. labels_10.txt is the source; a set
    that has only labels_100.txt is converted by the same rule. Images with no label are left out.
    """
    out = []
    for folder in sorted(glob.glob(f"{DIGITS}/*/")):
        for name in ("labels_10.txt", "labels_100.txt"):
            if os.path.exists(folder + name):
                break
        else:
            continue
        before = len(out)
        with open(folder + name, encoding="utf8") as f:
            for line in f:
                if not line.strip():
                    continue
                file, label = line.strip().rsplit(maxsplit=1)
                path = folder + file if os.path.exists(folder + file) else f"{folder}images/{file}"
                out.append((path, int(label) if name == "labels_10.txt" else digit(int(label))))
        print(f"  {os.path.basename(folder[:-1])}: {len(out) - before} wheels from {name}", flush=True)
    if not out:
        raise SystemExit(f"no labelled wheels under {DIGITS}/: set METERNET_DIGITS (docs/data.md)")
    return out


def crop_one(row):
    path, label, *box = row
    try:
        im = Image.open(path).convert("RGB")
        if box:
            a, b, c, d = box[0]
            im = im.crop((round(a * im.width), round(b * im.height), round(c * im.width), round(d * im.height)))
        im = im.resize((20, 32), Image.BILINEAR)
    except Exception:
        return None
    return np.asarray(im, np.uint8), label


def save_crops(pool):
    rows = crop_rows() + badger_crops()
    crops = [r for r in pool.map(crop_one, rows, chunksize=256) if r]
    np.save(f"{OUT}/crops_x.npy", np.stack([r[0] for r in crops]))
    np.save(f"{OUT}/crops_y.npy", np.array([r[1] for r in crops], np.int16))
    print("crops", len(crops), "of", len(rows), "labelled")


def save(name, items, total):
    """Stream windows to disk so they never sit in memory all at once."""
    x = np.lib.format.open_memmap(f"{OUT}/{name}_x.npy", "w+", np.uint8, (total, H, W, 3))
    y, s, k, n = [], [], [], 0
    for img, lab, text, coarse in items:
        x[n] = img
        y.append(lab)
        s.append(text)
        k.append(coarse)
        n += 1
    x.flush()
    np.save(f"{OUT}/{name}_y.npy", np.stack(y))
    np.save(f"{OUT}/{name}_s.npy", np.array(s))
    np.save(f"{OUT}/{name}_c.npy", np.array(k, np.uint8))
    print(name, n, flush=True)      # rows of _x past len(_y) are unused


def public_train(pool, boxed):
    """All other meters used for training, in one split."""
    items = list(pool.imap(boxed_one, boxed, chunksize=16))
    # one group per photograph: Roboflow exports extra copies as <name>.rf.<hash>.jpg
    groups = [os.path.basename(path).split(".rf.")[0] + " " + text for path, text, _ in boxed]
    for source, part in (("ufpr", ufpr()), ("scut", scut_train())):
        for item in part:
            groups.append(f"{source} {len(items)}")
            items.append(item)
    for x, _, text, _ in wmeter("shuffle"):        # both splits (tools/shuffle_wmeter.py)
        groups.append(f"wmeter {len(items)}")
        items.append((x, slots([10 * int(ch) for ch in text], BLANK), text, 1))
    for digits in (5, 6):
        for item in dryad(digits, "train"):
            groups.append(f"dryad {len(items)}")
            items.append(item)
    # the former test sets are trained on too; train.py holds its own split out (train.held)
    for value in kaggle():                      # the value names the first wheels only
        x, _, text, _ = value
        groups.append(f"kaggle {len(items)}")
        items.append((x, slots([10 * int(ch) for ch in kaggle_digits(text)], IGNORE), kaggle_digits(text), 1))
    for x, _, text, _ in scut():
        groups.append(f"scut {len(items)}")
        items.append((x, slots([10 * int(ch) for ch in text], BLANK), text, 1))
    days = sorted(r["captured_at"] for r in csv.DictReader(open(BADGER + "captures.csv", encoding="utf8")))
    for day, item in zip(days, badger()):       # one meter: a day counts like one photograph
        groups.append(f"badger {day[:10]}")
        items.append(item)
    save("public_train", items, len(items))
    np.save(f"{OUT}/public_train_g.npy", np.array(groups))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    others_only = "--others-only" in sys.argv          # keep the own-meter windows and crops
    if "--crops-only" in sys.argv:                     # only the single wheels
        with Pool(6) as pool:
            save_crops(pool)
        sys.exit()
    boxed = boxed_rows()
    with Pool(6) as pool:
        if not others_only:
            train, val = own_rows()
            save("own_train", pool.imap(own_one, train, chunksize=16), len(train))
            save("own_recent", pool.imap(own_one, val, chunksize=16), len(val))
        public_train(pool, boxed)
        if not others_only:
            save_crops(pool)
    save("test_kaggle", kaggle(), 2000)
    save("test_scut", scut(), 7000)
    save("test_wmeter", wmeter("val"), 1200)
    save("test_dryad5", dryad(5, "test"), 2000)
    save("test_dryad6", dryad(6, "test"), 400)
