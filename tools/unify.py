"""Write every dataset's labels in one format: data/train/<set>/labels.jsonl (docs/label_format.md).

    python tools/unify.py [set ...]        (on the host, from the project folder: data is read-only in Docker)

The original files are only read. Each set also gets a picture sheet in work/unify/, to check by eye.
Where only boxes say how a counter lies, the digit model MODEL decides which way up it reads.
"""
import collections, csv, glob, json, os, re, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prepare as p
from prepare import turned_picture
from geometry import min_area_rect, rect_from_boxes
from reading import bad_outlines, digit, kaggle_digits

TOOLS = os.path.dirname(os.path.abspath(__file__))
ROOT = "data/train/"
OUT = "work/unify"
COUNTER = ("counter", "border_water_meter_number")
MODEL = "teachers/10cls_RGB/digit_recognizer_v43.onnx"
EVIDENCE = 3.0       # log-likelihood by which one way up must beat the others (about 20 to 1)
RED = 0.15           # difference in the share of red pixels that counts as an end being red
LEVEL = 0.035        # slope (2 degrees) under which a row of wheels counts as level
TURN = {3: 180, 6: 90, 8: 270}                                  # EXIF orientation -> degrees clockwise


# ---- geometry: a quad is [top-left, top-right, bottom-right, bottom-left] as read --------------
def box_quad(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def rect_quad(centre, a, b):
    """From a centre, the half-width vector (reading direction) and the half-height vector (down)."""
    return [(centre + v).tolist() for v in (-a - b, a - b, a + b, -a + b)]


def parts(quad, n):
    """The quad cut into n equal wheels."""
    tl, tr, br, bl = np.array(quad, float)
    top = [tl + (tr - tl) * i / n for i in range(n + 1)]
    low = [bl + (br - bl) * i / n for i in range(n + 1)]
    return [[top[i].tolist(), top[i + 1].tolist(), low[i + 1].tolist(), low[i].tolist()] for i in range(n)]


def upright(a):
    """Turn a reading direction to point right (or down), and say how far it can be trusted."""
    if a[0] < 0 or (a[0] == 0 and a[1] < 0):
        a = -a
    steep = abs(np.degrees(np.arctan2(a[1], a[0]))) > 60       # near vertical: either end may come first
    return a, "unknown" if steep else "assumed"


def rounded(q):
    return [[round(float(x), 1), round(float(y), 1)] for x, y in q] if q else None


def wheel(quad, value, src, **more):
    return {"quad": rounded(quad), "value": value, "from": src, **more}


def record(image, size, kind, quad=None, src=None, direction=None, wheels=None, digits=(), group=None, turn=0, **more):
    counter = {"quad": rounded(quad), "from": src, "direction": direction} if quad else None
    return {"image": image, "size": list(size), "turn": turn, "kind": kind, "counter": counter, "wheels": wheels,
            "digits": list(digits), "group": group or os.path.splitext(os.path.basename(image))[0], **more}


def window(image, size, text, src="given", direction="given", turned=False, **more):
    """A picture that is the counter itself; the wheels are equal parts of it."""
    w, h = size
    quad = box_quad(0, 0, w, h)
    if turned:
        quad = quad[2:] + quad[:2]
    digits = [wheel(q, int(ch), src) for q, ch in zip(parts(quad, len(text)), text)] if text else []
    return record(image, size, "window", quad, "derived", direction, len(text) if text else None, digits, **more)


def size_of(path, exif=False):
    """(width, height) and the turn: the stored pixels, turned by it, are where the coordinates apply."""
    with Image.open(path) as im:
        w, h = im.size
        turn = TURN.get(im.getexif().get(0x0112, 1), 0) if exif else 0
        return ((h, w) if turn % 180 else (w, h)), turn


# ---- photos with a box round each wheel ---------------------------------------------------------
def one_per_wheel(digits):
    """digital_meter_water: one box for each wheel. A part-way wheel may carry a box for both its digits, and
    the H printed left of the counter is sometimes boxed as a wheel."""
    out = []
    for v, b in sorted(digits, key=lambda d: d[1][0] + d[1][2]):
        if out:
            w, a = out[-1]
            if min(a[2], b[2]) - max(a[0], b[0]) > 0.5 * min(a[2] - a[0], b[2] - b[0]):
                out[-1] = (v if v == w else None, [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])])
                continue
        out.append((v, b))
    if len(out) == 6 and out[0][0] != 0 and out[1][0] == 0:
        out = out[1:]
    return out


def boxed_jobs(name):
    for ann in sorted(glob.glob(f"{ROOT}{name}/*/_annotations.csv")):
        split = os.path.basename(os.path.dirname(ann))
        per = collections.defaultdict(lambda: ([], [], [0, 0]))
        with open(ann, encoding="utf8") as f:
            for r in csv.DictReader(f):
                digits, counters, size = per[r["filename"]]
                size[:] = int(r["width"]), int(r["height"])
                box = [int(r[k]) for k in ("xmin", "ymin", "xmax", "ymax")]
                if r["class"] in COUNTER:
                    counters.append(box)
                elif p.is_wheel(r["class"]):
                    digits.append((None if r["class"] == "N" else int(r["class"]), box))
        for file, (digits, counters, size) in per.items():
            if name == "digital_meter_water":
                digits = one_per_wheel(digits)
            yield name, f"{split}/{file}", tuple(size), digits, counters


def reading_direction(boxes):
    """Unit vector along the wheels, turned right or down, and whether that is a safe assumption."""
    mid = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in boxes])
    return upright(np.linalg.svd(mid - mid.mean(0), full_matrices=False)[2][0])


def boxed_record(name, image, size, turn, digits, counters, flip):
    black_only = name == "lquintero07"
    boxes = [b for _, b in digits]
    fit = rect_from_boxes(boxes) if len(boxes) >= 2 else None
    axis = direction = None
    if len(boxes) >= 2:
        axis, direction = reading_direction(boxes)
        axis = -axis if flip else axis
        mid = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in boxes])
        digits = [digits[i] for i in np.argsort((mid - mid.mean(0)) @ axis)]
    quad = src = None
    more = {}
    if len(counters) == 1 and (black_only or fit is None):        # a given box beats a partial row of wheels
        quad, src = box_quad(*counters[0]), "given"
        if axis is not None:                                      # start the corners at the top-left as read
            angle = np.degrees(np.arctan2(axis[1], axis[0]))
            k = int(round(angle / 90)) % 4
            quad = quad[k:] + quad[:k]
            if abs(angle - 90 * round(angle / 90)) > 8:
                more["tight"] = False
        elif flip:
            quad = quad[2:] + quad[:2]
        direction = direction or "unknown"
    elif fit is not None:
        centre, a, b = fit
        a = a if np.dot(a, axis) > 0 else -a
        b = np.array([-a[1], a[0]]) / np.linalg.norm(a) * np.linalg.norm(b)
        quad, src = rect_quad(centre, a, b), "derived"
        if abs(a[1]) < LEVEL * abs(a[0]):        # level: the box round all wheels, as the fit would trim it
            lo, hi = np.min(boxes, 0)[:2], np.max(boxes, 0)[2:]
            quad = box_quad(float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
            quad = quad if a[0] > 0 else quad[2:] + quad[:2]
    # 6 boxes or more are a whole counter; the meters of digital_meter_water have 5 wheels
    complete = not black_only and len(digits) >= (5 if name == "digital_meter_water" else 6)
    r = record(image, size, "photo", quad, src, direction if quad else None, len(digits) if complete else None,
               [wheel(box_quad(*b), v, "given") for v, b in digits],
               group=os.path.basename(image).split(".rf.")[0])
    r["turn"] = turn
    if quad:
        r["counter"].update(more)
    return r


def wheel_crops(im, boxes, flip, size):
    """Each wheel straightened as the model sees one, reading to the right."""
    mid = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in boxes])
    if len(boxes) >= 2:
        u = reading_direction(boxes)[0]
    else:
        u = np.array([1.0, 0.0])
    u = -u if flip else u
    v = np.array([-u[1], u[0]])
    fit = rect_from_boxes(boxes) if len(boxes) >= 2 else None
    out = []
    for b, c in zip(boxes, mid):
        bw, bh = b[2] - b[0], b[3] - b[1]
        w, h = (bh, bw) if abs(u[1]) > abs(u[0]) else (bw, bh)
        if fit is not None:
            h = 2 * np.linalg.norm(fit[2])
            w = min(w, np.median(np.diff(np.sort(mid @ u))))
        a, d = u * w / 2, v * h / 2
        quad = np.concatenate([c - a - d, c - a + d, c + a + d, c + a - d])
        out.append(np.asarray(im.transform(size, Image.Transform.QUAD, tuple(quad), Image.BILINEAR), np.uint8))
    return np.stack(out)


def red_end(crops):
    """How much redder the last two wheels are than the first two: decimal wheels are red and come last."""
    if len(crops) < 4:
        return 0.0
    r, g, b = (crops[..., i].astype(float) for i in range(3))
    red = ((r > 1.4 * g) & (r > 1.4 * b) & (r > 60)).mean((1, 2))
    return float(red[-2:].mean() - red[:2].mean())


def boxed_options(job):
    """The ways one photo's boxes can be meant: (record, wheel crops, labels) for each."""
    name, image, size, digits, counters, crop = job
    path = f"{ROOT}{name}/{image}"
    with Image.open(path) as im:
        stored = im.size
    size = size if all(size) else stored
    if size == stored:
        turns = [0]
    elif size == stored[::-1]:                     # the boxes were drawn on the picture turned a quarter
        turns = [90, 270]
    else:
        turns = []
    out = []
    for turn in turns:
        im = turned_picture(path, turn) if digits else None
        for flip in (False, True):
            r = boxed_record(name, image, size, turn, digits, counters, flip)
            if digits:
                boxes = [b for _, b in digits]
                mid = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in boxes])
                axis = reading_direction(boxes)[0] if len(boxes) >= 2 else np.array([1.0, 0.0])
                order = np.argsort((mid - mid.mean(0)) @ (-axis if flip else axis))        # as read
                out.append((r, wheel_crops(im, boxes, flip, crop)[order], [digits[i][0] for i in order]))
            elif not out:
                out.append((r, None, []))
    lost = record(image, stored, "photo", group=os.path.basename(image).split(".rf.")[0], exclude="boxes do not fit")
    return out, len(turns) == 1, {**lost, "turn": 0}


def boxed(name, pool):
    import onnxruntime as ort
    session = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    crop = (inp.shape[3], inp.shape[2])
    jobs = [(*j, crop) for j in boxed_jobs(name)]
    for k in range(0, len(jobs), 500):
        done = pool.map(boxed_options, jobs[k:k + 500], chunksize=10)
        crops = [c for options, _, _ in done for _, c, _ in options if c is not None]
        probs = np.zeros((0, 10))
        if crops:
            x = np.concatenate(crops).transpose(0, 3, 1, 2).astype(np.float32) / 255
            probs = np.concatenate([session.run(None, {inp.name: x[i:i + 1024]})[0] for i in range(0, len(x), 1024)])
            if not np.allclose(probs[:100].sum(1), 1, atol=1e-3):
                probs = np.exp(probs - probs.max(1, keepdims=True))
                probs /= probs.sum(1, keepdims=True)
        at = 0
        for options, sure_frame, lost in done:
            scores = []
            for r, c, values in options:
                if c is None:
                    scores.append((0.0, 0.0, r, 0.0))
                    continue
                q = probs[at:at + len(c)]
                at += len(c)
                known = [i for i, v in enumerate(values) if v is not None]      # an N wheel says nothing
                got = q[known, [values[i] for i in known]]
                share = float((q[known].argmax(1) == [values[i] for i in known]).mean()) if known else 0.0
                scores.append((float(np.log(got + 1e-3).sum()), share, r, red_end(c)))
            if not scores:
                yield lost
                continue
            best = max(range(len(scores)), key=lambda i: scores[i][0])
            if name == "digital_meter_water" and scores[0][2]["counter"]:
                scores[0][2]["counter"]["direction"] = "assumed"       # every photo of this set is upright
                yield scores[0][2]
                continue
            total, share, r, red = scores[best]
            rest = max((s[0] for i, s in enumerate(scores) if i != best), default=total)
            if share >= 0.5 and total - rest >= EVIDENCE:
                if r["counter"]:
                    r["counter"]["direction"] = "model"
                if red < -RED:                      # upside down after all: the annotator read it that way
                    r["doubt"] = "red wheels come first"
                yield r
            elif sure_frame:                        # the frame is certain, the way up is not
                by_colour = [s for s in scores if s[3] > RED and s[1] >= 0.5]
                r = (by_colour or scores)[0][2]
                if r["counter"]:
                    r["counter"]["direction"] = "colour" if by_colour else "unknown"
                yield r
            else:
                yield lost


# ---- own captures ---------------------------------------------------------------------------------
def capture(row):
    rel = row["path"].replace("\\", "/")
    name = "real_integra_data_collector"
    path = f"{ROOT}{name}/{rel}"
    try:
        with Image.open(path) as im:
            raw = im.getexif().get_ifd(0x8769)[37510]
            w, h = im.size
        text = raw.decode("latin1") if isinstance(raw, bytes) else str(raw)
        meta = json.loads(text[text.index("{"):text.rindex("}") + 1])
    except (OSError, KeyError, ValueError):
        return None
    tall = h > w                               # stored with the digits stacked: boxes are in the turned picture
    wide = h if tall else w
    dx = round(p.SHIFT.get(row["batch"], 0.0) * wide)
    back = (lambda q: [[w - y, x] for x, y in q]) if tall else (lambda q: q)
    boxes = [(x + dx, y, x + dx + bw, y + bh) for x, y, bw, bh in (d["box"] for d in meta["digits"])]
    pos = [round(float(v) * 10) % 100 for v in row["positions"].split()]
    known = row["status"] == "anchor"          # only these were labelled with enough agreement
    digits = [wheel(back(box_quad(*b)), int(digit(pos[i])) if known and i < len(pos) else None,
                    "model" if known else "given", **({"position": pos[i]} if known and i < len(pos) else {}))
              for i, b in enumerate(boxes)]
    around = box_quad(min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
    return record(rel, (w, h), "photo", back(around), "derived", "given", len(boxes), digits,
                  group=f"{row['meter']} {row['reading']}" if known else None)


def own(pool):
    with open("work/labels/labels.csv", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in pool.map(capture, rows, chunksize=200) if r]


# ---- other sets -------------------------------------------------------------------------------------
def kaggle(pool):
    d, misplaced = ROOT + "kaggle_toloka/", bad_outlines()
    for r in csv.DictReader(open(d + "data.csv", encoding="utf8")):
        image = "images/" + r["photo_name"]
        (w, h), turn = size_of(d + image, exif=True)
        pts = np.array([[q["x"] * w, q["y"] * h] for q in json.loads(r["location"].replace("'", '"'))["data"]])
        quad = direction = src = None
        if r["photo_name"] not in misplaced:
            centre, a, b = min_area_rect(pts)
            a, direction = upright(a)
            b = np.array([-a[1], a[0]]) / np.linalg.norm(a) * np.linalg.norm(b)
            quad, src = rect_quad(centre, a, b), "given"
        yield record(image, (w, h), "photo", quad, src, direction, turn=turn,
                     digits=[wheel(None, int(ch), "given") for ch in kaggle_digits(r["value"])], reading=r["value"])


def scut(pool):
    d = ROOT + "scut_wmn/"
    for lab, folder in (("easy_samples_labels.txt", "easy_samples"),
                        ("difficult_samples_train_labels.txt", "difficult_samples"),
                        ("difficult_samples_test_labels.txt", "difficult_samples")):
        for line in open(d + lab, encoding="utf8"):
            if line.strip():
                name, text = line.split()
                if os.path.exists(f"{d}{folder}/{name}"):
                    yield window(f"{folder}/{name}", size_of(f"{d}{folder}/{name}")[0], text,
                                 split="train" if "train" in lab else "test")


def wmeter(pool):
    d = ROOT + "WMeter5K/"
    val = {os.path.basename(line.split("\t")[0]) for line in open(d + "label_val.txt", encoding="utf8") if line.strip()}
    for line in open(d + "label_shuffle.txt", encoding="utf8").read().splitlines():
        name, entries, reading = line.split("\t")
        image = "images/" + os.path.basename(name)
        quad, digits, wheels = None, [], None
        for e in entries.strip(";").split(";"):
            q, code = e.rsplit("/", 1)
            n = len(code.replace("v", ""))
            if len(code) <= 2 or n < 4:                        # a pointer dial
                continue
            quad = np.array(list(map(int, q.split(","))), float).reshape(4, 2).tolist()
            whole, _, frac = reading.partition(".")
            text = str(int(whole) + (code.endswith("v") and frac[:1] >= "7")).zfill(n)[-n:]    # as prepare.py
            digits, wheels = [wheel(s, int(ch), "given") for s, ch in zip(parts(quad, n), text)], n
        yield record(image, size_of(d + image)[0], "photo", quad, "given" if quad else None,
                     "given" if quad else None, wheels, digits, reading=reading,
                     split="val" if os.path.basename(name) in val else "train")


def dryad(pool):
    d = ROOT + "dryad_wordwheel/"
    turns = {r["file"]: r["turn_by_label"] == "1"
             for r in csv.DictReader(open(TOOLS + "/dryad_orientation.csv", encoding="utf8"))
             if r["digits"] == "5" and r["split"] == "train" and r["sure"] == "1"}
    bad = {(r["digits"], r["file"]) for r in csv.DictReader(open(TOOLS + "/dryad_bad_windows.csv", encoding="utf8"))}
    for n in (5, 6):
        for split in ("train", "test"):
            base = f"recognition/recognition_{n}-digit/{split}/"
            studied = n == 5 and split == "train"
            labels = d + ("revised_recognition_5-digit_train_label/5-digit_train_rec_label_CSV.csv" if studied
                          else f"{base}{n}-digit_{split}_rec_label_CSV.csv")
            for row in csv.reader(open(labels, encoding="utf-8-sig")):
                name, text = row[0], row[1]
                image = f"{base}{n}-digit_{split}_img/{name}"
                if not os.path.exists(d + image):
                    continue
                turned = turns.get(name) if studied else row[2] == "1"
                usable = len(text) == n and turned is not None and not (split == "train" and (str(n), name) in bad)
                r = window(image, size_of(d + image)[0], text if usable else "", turned=bool(turned),
                           direction="given" if turned is not None else "unknown", group=f"dryad{n} {split} {name}")
                yield {**r, "split": split}
    for split in ("train", "test"):                            # detection: a mask of the counter, no digits
        for path in sorted(glob.glob(f"{d}detection/{split}/{split}_img/*")):
            name = os.path.basename(path)
            mask = np.array(Image.open(f"{d}detection/{split}/{split}_seg_label/{name}").convert("L")) > 127
            quad = direction = None
            if mask.any():
                rows = np.flatnonzero(mask.any(1))
                pts = []                                       # the two ends of every row are enough for the hull
                for y in rows:
                    xs = np.flatnonzero(mask[y])
                    pts += [(xs[0], y), (xs[-1] + 1, y), (xs[0], y + 1), (xs[-1] + 1, y + 1)]
                centre, a, b = min_area_rect(np.array(pts, float))
                a, direction = upright(a)
                b = np.array([-a[1], a[0]]) / np.linalg.norm(a) * np.linalg.norm(b)
                quad = rect_quad(centre, a, b)
            yield record(f"detection/{split}/{split}_img/{name}", size_of(path)[0], "photo", quad,
                         "derived" if quad else None, direction, group=f"dryad-detection {split} {name}")


def ufpr(pool):
    d = ROOT + "UFPR-AMR/"
    with open(TOOLS + "/ufpr_lcd_rows.csv", encoding="utf8") as f:
        lcd = {(r["split"], r["file"]) for r in csv.DictReader(f)}
    for path in sorted(glob.glob(d + "extracted_digits/*/*.jpg")):
        split, name = os.path.basename(os.path.dirname(path)), os.path.basename(path)
        skip = (split, name) in lcd
        r = window(f"extracted_digits/{split}/{name}", size_of(path)[0], "" if skip else name[:-4].split("_")[0].zfill(5),
                   group=f"ufpr {split} {name[:-4]}")
        yield {**r, "exclude": "not wheels"} if skip else r


def badger(pool):
    rows = sorted(csv.DictReader(open(p.BADGER + "captures.csv", encoding="utf8")), key=lambda r: r["captured_at"])
    first = p.view(Image.open(p.BADGER + rows[0]["file"]))
    h, w = p.BADGER_VIEW[3] - p.BADGER_VIEW[1], p.BADGER_VIEW[2] - p.BADGER_VIEW[0]
    for r in rows:
        im = Image.open(p.BADGER + r["file"])
        corr = np.fft.irfft2(p.view(im.convert("RGB")) * np.conj(first), (h, w))
        dy, dx = np.unravel_index(corr.argmax(), corr.shape)
        dy, dx = int((dy + h // 2) % h - h // 2), int((dx + w // 2) % w - w // 2)
        x0, y0, x1, y1 = p.BADGER_BOX
        quad = box_quad(x0 + dx, y0 + dy, x1 + dx, y1 + dy)
        known = json.loads(r["truth_known"])
        theta, given = json.loads(r["thetas_deg"]), json.loads(r["digits"])
        digits = []
        for q, k, a, v in zip(parts(quad, 8), known, theta, given):
            more = {"position": round(a / 3.6) % 100} if k and a is not None else {}
            digits.append(wheel(q, p.badger_digit(a, v) if k else None, "checked" if k else "derived", **more))
        yield record(r["file"], im.size, "photo", quad, "derived", "given", 8, digits,
                     group=f"badger {r['captured_at'][:10]}")


SETS = {**{name: (lambda pool, name=name: boxed(name, pool)) for name in p.ROBOFLOW + ("lquintero07",)},
        "real_integra_data_collector": own, "kaggle_toloka": kaggle, "scut_wmn": scut, "WMeter5K": wmeter,
        "dryad_wordwheel": dryad, "UFPR-AMR": ufpr, "badger55": badger}


def checked_directions(name, records):
    """Apply tools/direction_fixes.csv: the doubtful counters, looked at by eye ("turn": the other way up)."""
    with open(TOOLS + "/direction_fixes.csv", encoding="utf8") as f:
        fixes = {r["image"]: r["action"] for r in csv.DictReader(f) if r["set"] == name}
    for r in records:
        action = fixes.get(r["image"])
        if action and r["counter"]:
            if action == "turn":
                r["counter"]["quad"] = r["counter"]["quad"][2:] + r["counter"]["quad"][:2]
                r["digits"] = r["digits"][::-1]
            r["counter"]["direction"] = "checked"
            r.pop("doubt", None)
    return records


def sheet(name, records, n=12):
    """Random records with the counter (red, its first corner a dot), the wheels (green) and their values."""
    page = Image.new("RGB", (3 * 520, -(-n // 3) * 380), "white")
    pick = [r for r in records if r["counter"]]
    for k, i in enumerate(np.random.default_rng(0).permutation(len(pick))[:n]):
        r = pick[i]
        im = turned_picture(f"{ROOT}{name}/{r['image']}", r["turn"])
        q = np.array(r["counter"]["quad"])
        lo, hi = q.min(0), q.max(0)
        pad = (hi - lo).max() * 0.12
        crop = [max(lo[0] - pad, 0), max(lo[1] - pad, 0), min(hi[0] + pad, im.width), min(hi[1] + pad, im.height)]
        scale = min(510 / (crop[2] - crop[0]), 340 / (crop[3] - crop[1]))
        view = im.crop(tuple(map(int, crop)))
        view = view.resize((max(1, int(view.width * scale)), max(1, int(view.height * scale))))
        draw = ImageDraw.Draw(view)
        at = lambda pt: ((pt[0] - int(crop[0])) * scale, (pt[1] - int(crop[1])) * scale)
        for d in r["digits"]:
            if d["quad"]:
                pts = [at(v) for v in d["quad"]]
                draw.line(pts + pts[:1], fill=(0, 200, 0), width=1)
        pts = [at(v) for v in r["counter"]["quad"]]
        draw.line(pts + pts[:1], fill=(255, 0, 0), width=2)
        x, y = pts[0]
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(255, 0, 0))
        a, b = (k % 3) * 520, (k // 3) * 380
        page.paste(view, (a, b))
        text = "".join("?" if d["value"] is None else str(d["value"]) for d in r["digits"])
        ImageDraw.Draw(page).text((a, b + 350), f"{text}   wheels {r['wheels']}   {r['counter']['direction']}", fill="black")
    page.save(f"{OUT}/{name}.png")


def main():
    names = sys.argv[1:] or list(SETS)
    os.makedirs(OUT, exist_ok=True)
    with Pool(8) as pool:
        for name in names:
            records = checked_directions(name, list(SETS[name](pool)))
            with open(f"{ROOT}{name}/labels.jsonl", "w", encoding="utf8", newline="\n") as f:
                f.writelines(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
            count = collections.Counter(r["counter"]["direction"] if r["counter"] else "no counter" for r in records)
            # upside down: decided by the model, with the top-left corner right of or below the bottom-right one
            count["doubtful"] = sum("doubt" in r for r in records)
            count["of which upside down"] = sum(
                r["counter"]["direction"] in ("model", "colour") and r["counter"]["quad"][1][0] < r["counter"]["quad"][0][0]
                for r in records if r["counter"])
            digits = [d for r in records for d in r["digits"]]
            print(f"{name}: {len(records)} pictures, {dict(count)}, {len(digits)} wheels, "
                  f"{sum(d['value'] is None for d in digits)} without value", flush=True)
            sheet(name, records)


if __name__ == "__main__":
    main()
