"""Check the v43 teacher's preprocessing on crops that already have 100-class labels."""
import os, random, sys
import numpy as np, onnxruntime as ort
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import captures as c

S = ort.InferenceSession("teachers/digit_recognizer_v43.onnx")
for ds in ("failed_predictions_100", "real_integra_bad_predictions"):
    d = f"data/train/{ds}/"
    rows = [l.rsplit(maxsplit=1) for l in open(d + "labels_100_shuffle.txt") if l.strip()]
    rows = random.Random(0).sample(rows, min(600, len(rows)))
    X, y = [], []
    for f, lab in rows:
        p = d + f if os.path.exists(d + f) else d + "images/" + f
        im = Image.open(p).convert("RGB").resize((20, 32), Image.BILINEAR)
        X.append(np.asarray(im, np.float32).transpose(2, 0, 1))
        y.append(int(lab))
    X, y = np.stack(X), np.array(y)
    for scale in (1, 255):
        p = S.run(None, {"input": X / scale})[0].argmax(1)          # a digit; labels are tenths
        dist = np.abs((10 * p - y + 50) % 100 - 50)
        print(ds, "scale", scale, "lower digit", round((p == y // 10).mean(), 3),
              "within half a digit", round((dist <= 5).mean(), 3))

r = c.list_captures()[::2000][5]
im, m = c.load(r[2])
x = c.crops(im, m)
p = S.run(None, {"input": x / 255})[0]
print("v43", p.argmax(1).tolist(), np.round(p.max(1), 2).tolist())
print([(d["val"], d["conf"]) for d in m["digits"]])
