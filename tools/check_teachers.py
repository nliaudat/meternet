"""Compare every teacher: labelled single wheels, and the own captures that have an anchor label.

    docker compose run --rm meternet python tools/check_teachers.py

Also checks the preprocessing: pixels / 255 (scale 255) should score far above raw pixels (scale 1).
The anchor labels were themselves made by teachers, so that column shows agreement, not accuracy.
"""
import csv, os, random, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import captures as c
import teachers
from reading import decode

S = {f"{name} ({n} classes)": (s, n) for n in (100, 10) for name, s in teachers.load(n).items()}


def run(s, x):
    return np.concatenate([s.run(None, {"input": x[i:i + 512]})[0] for i in range(0, len(x), 512)])


for ds in ("failed_predictions_100", "real_integra_bad_predictions"):
    d = f"data/train/{ds}/"
    rows = [l.rsplit(maxsplit=1) for l in open(d + "labels_100_shuffle.txt") if l.strip()]
    rows = random.Random(0).sample(rows, min(600, len(rows)))
    X = np.stack([np.asarray(Image.open(d + f if os.path.exists(d + f) else d + "images/" + f).convert("RGB")
                             .resize((20, 32), Image.BILINEAR), np.float32).transpose(2, 0, 1) for f, _ in rows])
    y = np.array([int(lab) for _, lab in rows])            # tenths
    print(f"\n{ds}, {len(rows)} wheels: share within half a digit, and within 0.1 (100 classes)")
    for name, (s, n) in S.items():
        for scale in (1, 255):
            p = run(s, X / scale).argmax(1) * (100 // n)
            far = np.abs((p - y + 50) % 100 - 50)
            print(f"  {name:20} scale {scale:3}  {np.mean(far <= 5):.3f}"
                  + (f"  {np.mean(far <= 1):.3f}" if n == 100 else ""))

LABELS = "work/labels/labels.csv"
if os.path.exists(LABELS):
    rows = [r for r in csv.DictReader(open(LABELS, encoding="utf8")) if r["status"] == "anchor"]
    rows = random.Random(1).sample(rows, min(800, len(rows)))
    X = []
    for r in rows:
        im, m = c.load(os.path.join(c.ROOT, r["path"].replace("\\", "/")))
        dx = round((-0.0225 if r["batch"] == "uploads_27.09.2026_decale_gauche" else 0) * im.width)
        X.append(c.crops(im, m, dx=dx) / 255)
    X = np.concatenate(X)
    y = np.array([[int(ch) for ch in r["reading"]] for r in rows])
    print(f"\n{len(rows)} anchor captures: agreement with the label: wheels 1-7, last wheel, last wheel or one up")
    for name, (s, n) in S.items():
        d = run(s, X).argmax(1).reshape(-1, 8)
        if n == 100:
            d = np.array([[int(ch) for ch in decode(p.tolist(), slack=0)] for p in d])
        same = d == y
        up = d[:, 7] == (y[:, 7] + 1) % 10
        print(f"  {name:20} {same[:, :7].mean():.3f}  {same[:, 7].mean():.3f}  {(same[:, 7] | up).mean():.3f}")
