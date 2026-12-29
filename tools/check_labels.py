"""Compare the labelled wheels of every data/train/<set>/labels.jsonl with the 10-class teachers.

    python tools/check_labels.py [set ...]        (on the host or in Docker, from the project folder)

Each wheel is cut from its quad, turned the way the counter reads. Left out: pictures with "exclude" or an
unknown direction, and wheels without a value or a quad.

Out, in work/validate/10cls/: <set>.csv, one row per wheel that any teacher reads differently from its
label (the ones all teachers agree on first, surest first), <set>.png, a picture of the first ones, and
summary.csv. No dataset is changed.
"""
import csv, glob, json, os, sys
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import teachers
import unify
from prepare import ROBOFLOW, turned_picture

OUT = "work/validate/10cls"
BEST = "v43"                                   # the 10-class model the other label scripts use
SIZE = (20, 32)


def wheel_boxes(d):
    x, y = zip(*d["quad"])
    return [min(x), min(y), max(x), max(y)]


def cut(job):
    """(crops, [(image, wheel number, label)]) of one picture."""
    folder, r = job
    im = turned_picture(f"{folder}/{r['image']}", r["turn"])
    wheels = [(i, d) for i, d in enumerate(r["digits"]) if d["quad"]]
    if os.path.basename(folder) in ROBOFLOW + ("lquintero07",):
        # upright boxes round the wheels: straighten them along the counter, as unify.py does
        boxes = [wheel_boxes(d) for _, d in wheels]
        a, b = np.array(r["counter"]["quad"][:2], float)
        u = unify.reading_direction(boxes)[0] if len(boxes) >= 2 else np.array([1.0, 0.0])
        crops = unify.wheel_crops(im, boxes, bool(np.dot(u, b - a) < 0), SIZE)
    else:                                        # the quads already say how each wheel lies
        crops = []
        for _, d in wheels:
            tl, tr, br, bl = d["quad"]
            data = tuple(np.concatenate([tl, bl, br, tr]).astype(float))
            crops.append(np.asarray(im.transform(SIZE, Image.Transform.QUAD, data, Image.BILINEAR), np.uint8))
    keep = [k for k, (_, d) in enumerate(wheels) if d["value"] is not None]
    return np.stack([crops[k] for k in keep]), [(r["image"], wheels[k][0], wheels[k][1]["value"]) for k in keep]


def usable(r):
    return (r["counter"] and r["counter"]["direction"] != "unknown" and "exclude" not in r
            and any(d["value"] is not None and d["quad"] for d in r["digits"]))


def probabilities(session, x):
    name = session.get_inputs()[0].name
    out = np.concatenate([session.run(None, {name: x[i:i + 1024].transpose(0, 3, 1, 2).astype(np.float32) / 255})[0]
                          for i in range(0, len(x), 1024)])
    if not np.allclose(out[:100].sum(1), 1, atol=1e-3):      # logits, not probabilities
        out = np.exp(out - out.max(1, keepdims=True))
        out /= out.sum(1, keepdims=True)
    return out


def sheet(path, x, rows, order):
    page = Image.new("RGB", (16 * 70, 8 * 112), "white")
    for n, i in enumerate(order[:128]):
        a, b = (n % 16) * 70, (n // 16) * 112
        page.paste(Image.fromarray(x[i]).resize((60, 96), Image.BICUBIC), (a + 5, b))
        ImageDraw.Draw(page).text((a + 5, b + 98), rows[i], fill="black")
    page.save(path)


def check(name, pool, models):
    folder = f"data/train/{name}"
    with open(f"{folder}/labels.jsonl", encoding="utf8") as f:
        records = [json.loads(line) for line in f]
    jobs = [(folder, r) for r in records if usable(r)]
    if not jobs:
        print(f"{name}: no wheel with a box, a value and a known direction", flush=True)
        return None
    done = pool.map(cut, jobs, chunksize=20)
    x = np.concatenate([c for c, _ in done])
    rows = [row for _, part in done for row in part]
    y = np.array([row[2] for row in rows])
    probs = {m: probabilities(s, x) for m, s in models.items()}
    read = np.stack([p.argmax(1) for p in probs.values()], 1)          # (wheels, models)
    best = list(models).index(BEST)
    differ = read != y[:, None]
    agreed = differ.all(1) & (read == read[:, :1]).all(1)             # all teachers, the same other digit
    sure = probs[BEST].max(1)
    order = sorted(np.flatnonzero(differ.any(1)), key=lambda i: (not agreed[i], -sure[i]))
    with open(f"{OUT}/{name}.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["image", "wheel", "label", *models, f"{BEST}_confidence", "all_agree"])
        for i in order:
            w.writerow([rows[i][0], rows[i][1], rows[i][2], *read[i], f"{sure[i]:.3f}", int(agreed[i])])
    sheet(f"{OUT}/{name}.png", x, {i: f"{y[i]} > {read[i, best]}" for i in order[:128]}, order)
    off = (read[:, best] - y) % 10
    result = {"set": name, "pictures": len(jobs), "wheels": len(y),
              **{f"{m}_differ": int(differ[:, k].sum()) for k, m in enumerate(models)},
              f"{BEST}_by_one": int(np.isin(off, (1, 9)).sum()), "all_agree": int(agreed.sum())}
    print(json.dumps(result), flush=True)
    with open(f"{OUT}/{name}.json", "w", encoding="utf8") as f:
        json.dump(result, f)
    return result


def main():
    names = sys.argv[1:] or sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob("data/train/*/labels.jsonl"))
    models = teachers.load(10)
    os.makedirs(OUT, exist_ok=True)
    with Pool(8) as pool:
        for n in names:
            check(n, pool, models)
    results = []                                  # of this run and earlier ones, so a few sets can be redone
    for path in sorted(glob.glob(f"{OUT}/*.json")):
        with open(path, encoding="utf8") as f:
            results.append(json.load(f))
    if not results:
        print("no results: no summary written", flush=True)
        return
    with open(f"{OUT}/summary.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    main()
