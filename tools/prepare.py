"""Cut every source down to counter-window images of one size.

The labels come from data/train/<set>/labels.jsonl (tools/unify.py, docs/label_format.md): run that first.

Out, in work/prepared/:
  <split>_x.npy   uint8 (n, 56, 352, 3)  window with a margin; training crops 48x320 from it
  <split>_y.npy   int16 (n, 10)          wheel position 0-99 (tenths), 100 blank, -1 not labelled
  <split>_s.npy   str   (n,)             reading to compare against (tests)
  <split>_c.npy   uint8 (n,)             1 if the label is coarse (whole digits only)
  crops_x.npy / crops_y.npy              single wheels for synthetic strips

The cut windows are also kept beside their source, in data/train/<set>/prepared/, and reused by the next
run: only new or changed pictures are cut again. Labels are always read afresh. One run at a time.
"""
import collections, csv, glob, hashlib, json, os, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reading import digit

H, W, SLOTS, BLANK, IGNORE = 56, 352, 10, 100, -1
MARGIN_X, MARGIN_Y = 0.045, 0.083          # (56-48)/48 / 2 and (352-320)/320 / 2, per side
OUT = "work/prepared"
DIGITS = "digits"                           # single-wheel datasets, mounted by compose.yaml
SHIFT = {"uploads_27.09.2026_decale_gauche": -0.0225}


def window(im, x0, y0, x1, y1):
    mx, my = (x1 - x0) * MARGIN_X, (y1 - y0) * MARGIN_Y
    im = im.crop((round(x0 - mx), round(y0 - my), round(x1 + mx), round(y1 + my)))
    return np.asarray(im.resize((W, H), Image.BILINEAR), np.uint8)


def quad_window(im, quad):
    """The window of a counter given by its corners [top-left, top-right, bottom-right, bottom-left] as read."""
    tl, tr, br, bl = np.array(quad, float)
    if tl[1] == tr[1] and tl[0] == bl[0] and tr[0] > tl[0] and bl[1] > tl[1]:        # level and upright
        return window(im, tl[0], tl[1], tr[0], bl[1])
    ex, ey = (tr - tl) * MARGIN_X, (bl - tl) * MARGIN_Y
    tl, tr, br, bl = tl - ex - ey, tr + ex - ey, br + ex + ey, bl - ex + ey
    size = (max(int(round(np.linalg.norm(tr - tl))), 1), max(int(round(np.linalg.norm(bl - tl))), 1))
    # straighten at the picture's own scale, then resize, which averages where it shrinks
    flat = im.transform(size, Image.Transform.QUAD, tuple(np.concatenate([tl, bl, br, tr])), Image.BILINEAR)
    return np.asarray(flat.resize((W, H), Image.BILINEAR), np.uint8)


def turned_picture(path, turn):
    """The stored pixels turned clockwise, as the coordinates of a label record expect."""
    with Image.open(path) as im:
        im = im.convert("RGB")
    return im.rotate(-turn, expand=True) if turn else im


def slots(positions, rest):
    y = np.full(SLOTS, rest, np.int16)
    y[:len(positions)] = positions
    return y


# ---- label records -----------------------------------------------------------
def records(name):
    """The records of data/train/<name>/labels.jsonl, each with the path of its picture."""
    file = f"data/train/{name}/labels.jsonl"
    if not os.path.exists(file):
        raise SystemExit(f"no {file}: run tools/unify.py")
    with open(file, encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            r["path"] = f"data/train/{name}/{r['image']}"
            yield r


def usable(r):
    """A counter whose way up is known, round enough to cut, with nothing said against its values."""
    k = r["counter"]
    return bool(k and r["digits"] and k["direction"] != "unknown" and k.get("tight", True)
                and "exclude" not in r and "doubt" not in r)


def pixels(r):
    return quad_window(turned_picture(r["path"], r["turn"]), r["counter"]["quad"])


def labels(r):
    """(positions, reading, coarse) of one record; empty slots are blank if the wheel count is known."""
    pos = [IGNORE if d["value"] is None else d.get("position", 10 * d["value"]) for d in r["digits"]]
    text = "".join("?" if d["value"] is None else str(d["value"]) for d in r["digits"])
    return slots(pos, BLANK if r["wheels"] else IGNORE), text, 1


def cut_one(r):
    return (pixels(r), *labels(r))


# ---- windows kept beside their source ----------------------------------------
BYTES = H * W * 3


def store(r):
    """The folder that holds the cut windows of this record's dataset."""
    return "/".join(r["path"].split("/")[:3]) + f"/prepared/window_{H}x{W}"


def key(r):
    """Everything the pixels depend on: a change of any of it means a new cut."""
    what = [r["image"], os.path.getsize(r["path"]), r["turn"], r["counter"]["quad"], MARGIN_X, MARGIN_Y]
    return hashlib.md5(json.dumps(what).encode()).hexdigest()


def stored(folder):
    """{key: place} of the windows already there; drops whatever a stopped run left half written."""
    if not os.path.exists(f"{folder}/keys.txt"):
        if os.path.exists(f"{folder}/windows.bin"):           # stopped before its first key
            os.remove(f"{folder}/windows.bin")
        return {}
    with open(f"{folder}/keys.txt", encoding="ascii") as f:
        keys = [k for k in f.read().split("\n")[:-1]]
    keys = keys[:os.path.getsize(f"{folder}/windows.bin") // BYTES]
    os.truncate(f"{folder}/windows.bin", len(keys) * BYTES)
    with open(f"{folder}/keys.txt", "w", encoding="ascii", newline="\n") as f:
        f.writelines(k + "\n" for k in keys)
    return {k: i for i, k in enumerate(keys)}


def cut_all(pool, records_):
    """cut_one of every record, in order; windows cut before are read back instead."""
    where = [(store(r), key(r)) for r in records_]
    have = {folder: stored(folder) for folder in {f for f, _ in where}}
    todo = {w: r for w, r in zip(where, records_) if w[1] not in have[w[0]]}
    print(f"  {len(records_) - len(todo)} windows reused, {len(todo)} to cut", flush=True)
    for folder in have:
        os.makedirs(folder, exist_ok=True)
    for (folder, k), x in zip(todo, pool.imap(pixels, todo.values(), chunksize=16)):
        with open(f"{folder}/windows.bin", "ab") as f:            # the window first: its key marks it whole
            f.write(x.tobytes())
        with open(f"{folder}/keys.txt", "a", encoding="ascii", newline="\n") as f:
            f.write(k + "\n")
        have[folder][k] = len(have[folder])
    maps = {folder: np.memmap(f"{folder}/windows.bin", np.uint8, "r").reshape(-1, H, W, 3)
            for folder, got in have.items() if got}
    for r, (folder, k) in zip(records_, where):
        yield (maps[folder][have[folder][k]], *labels(r))


# ---- own captures ----------------------------------------------------------
def own_one(item):
    r, reading = item
    x, y, _, _ = cut_one(r)
    return x, y, reading, 0


def own_rows():
    rows = [r for r in csv.DictReader(open("work/labels/labels.csv", encoding="utf8"))
            if r["status"] == "anchor"]
    train, val = [], []
    for meter in ("coldwater", "hotwater"):
        m = sorted((r for r in rows if r["meter"] == meter), key=lambda r: int(r["time"]))
        cut = int(len(m) * 0.9)              # most recent 10% held out
        train += m[:cut]
        val += m[cut:]
    found = {r["image"]: r for r in records("real_integra_data_collector")}

    def pair(rows):
        return [(found[r["path"].replace("\\", "/")], r["reading"]) for r in rows
                if r["path"].replace("\\", "/") in found]

    return pair(train), pair(val)


# ---- box-annotated sets ----------------------------------------------------
# the Roboflow downloads with a box on each wheel, one folder each under data/train/
ROBOFLOW = ("d1_640x480", "d3_1024x1024", "d5_640x640", "d7", "pwa.v1i.tensorflow",
            "water-meter-detection.v1i.tensorflow", "digital_meter_water")


def is_wheel(name):
    """A box round one wheel: its digit, or N (digital_meter_water) for a wheel caught between two digits."""
    return name == "N" or (len(name) == 1 and name.isdigit())


def boxed_photos(folders=ROBOFLOW + ("lquintero07",)):
    """(image path, [[digit, x0, y0, x1, y1], ...]) for every photo with digit boxes."""
    for folder in folders:
        for a in glob.glob(f"data/train/{folder}/*/_annotations.csv"):
            per = collections.defaultdict(list)
            for r in csv.DictReader(open(a, encoding="utf8")):
                if is_wheel(r["class"]):
                    per[r["filename"]].append([r["class"]] + [int(r[k]) for k in ("xmin", "ymin", "xmax", "ymax")])
            for name, d in per.items():
                yield os.path.join(os.path.dirname(a), name), d


def test_copies():
    """Training photos that are copies of Kaggle test photos (tools/find_test_copies.py)."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_copies.txt"), encoding="utf8") as f:
        return set(f.read().split("\n"))


def boxed_rows():
    """Records of the box-annotated photos with 4 to 10 wheels, without the copies of Kaggle test photos."""
    copies = test_copies()
    return [r for name in ROBOFLOW + ("lquintero07",) for r in records(name)
            if usable(r) and 4 <= len(r["digits"]) <= SLOTS and r["path"] not in copies]


# ---- tests on unseen meters ------------------------------------------------
def test_item(item):
    x, _, text, coarse = item
    return x, np.full(SLOTS, IGNORE, np.int16), text, coarse


def of_split(name, split, under=""):
    return [r for r in records(name) if usable(r) and r.get("split") == split and r["image"].startswith(under)]


def dryad(digits, split):
    return of_split("dryad_wordwheel", split, f"recognition/recognition_{digits}-digit/")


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
    # the group says what must stay on one side of train.py's split: copies of a photograph, a badger day
    groups, todo = [r["group"] for r in boxed], list(boxed)
    # the former test sets are trained on too; train.py holds its own split out (train.held)
    for source, part in (("ufpr", [r for r in records("UFPR-AMR") if usable(r)]),
                         ("scut", of_split("scut_wmn", "train") + of_split("scut_wmn", "test")),
                         ("wmeter", [r for r in records("WMeter5K") if usable(r)]),
                         ("dryad", dryad(5, "train") + dryad(6, "train")),
                         ("kaggle", [r for r in records("kaggle_toloka") if usable(r)]),
                         ("badger", [r for r in records("badger55") if usable(r)])):
        groups += [r["group"] if r["group"].startswith(source) else f"{source} {r['group']}" for r in part]
        todo += part
    save("public_train", cut_all(pool, todo), len(todo))
    np.save(f"{OUT}/public_train_g.npy", np.array(groups))


def save_tests(pool):
    kaggle = [r for r in records("kaggle_toloka") if usable(r)]
    for name, part in (("test_scut", of_split("scut_wmn", "test")), ("test_wmeter", of_split("WMeter5K", "val")),
                       ("test_dryad5", dryad(5, "test")), ("test_dryad6", dryad(6, "test"))):
        save(name, map(test_item, cut_all(pool, part)), len(part))
    # the Kaggle reading is the whole value, not only the wheels it names
    read = (test_item((x, y, r["reading"], c))
            for r, (x, y, _, c) in zip(kaggle, cut_all(pool, kaggle)))
    save("test_kaggle", read, len(kaggle))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    others_only = "--others-only" in sys.argv          # keep the own-meter windows and crops
    if "--crops-only" in sys.argv:                     # only the single wheels
        with Pool(6) as pool:
            save_crops(pool)
        sys.exit()
    boxed = boxed_rows()
    with Pool(8) as pool:
        if not others_only:
            train, val = own_rows()
            save("own_train", pool.imap(own_one, train, chunksize=16), len(train))
            save("own_recent", pool.imap(own_one, val, chunksize=16), len(val))
        public_train(pool, boxed)
        save_tests(pool)
        if not others_only:
            save_crops(pool)
