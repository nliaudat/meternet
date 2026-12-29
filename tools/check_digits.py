"""Check every single-wheel label against a 10-class per-digit model.

    docker compose run --rm meternet python tools/check_digits.py [model.onnx]

Reads work/prepared/crops_*.npy (run prepare.py --crops-only first if the datasets changed).
Out, in work/validate/: <model>.csv, one row per wheel the model reads differently from its label, the
surest first, and <model>.png, a picture of the first ones. No dataset is changed.
"""
import collections, csv, os, sys
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prepare as p

model = sys.argv[1] if len(sys.argv) > 1 else "teachers/10cls_RGB/digit_recognizer_v43.onnx"
name = os.path.splitext(os.path.basename(model))[0]
x, y = np.load(f"{p.OUT}/crops_x.npy"), np.load(f"{p.OUT}/crops_y.npy")
rows = p.crop_rows() + p.badger_crops()                  # the order the crops were built in
if len(rows) != len(y) or any(int(r[1]) != int(v) for r, v in zip(rows, y)):
    raise SystemExit("the crops no longer match the label files: run prepare.py --crops-only")

s = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
out = np.concatenate([s.run(None, {"input": x[i:i + 1024].transpose(0, 3, 1, 2).astype(np.float32) / 255})[0]
                      for i in range(0, len(x), 1024)])
if not np.allclose(out[:100].sum(1), 1, atol=1e-3):      # logits, not probabilities
    out = np.exp(out - out.max(1, keepdims=True))
    out /= out.sum(1, keepdims=True)
read, sure = out.argmax(1), out.max(1)


def source(path):
    return "badger55" if path.startswith(p.BADGER) else path.split("/")[1]


total, wrong, near = collections.Counter(), collections.Counter(), collections.Counter()
for r, a, b in zip(rows, y, read):
    k = source(r[0])
    total[k] += 1
    wrong[k] += int(a != b)
    near[k] += int((int(a) - int(b)) % 10 in (1, 9))
print(f"{name}: {len(y)} wheels, {int((read != y).sum())} read differently from their label")
print(f"{'dataset':34}{'wheels':>8}{'differ':>8}{'%':>7}{'by one':>8}")
for k in sorted(total):
    print(f"{k:34}{total[k]:8}{wrong[k]:8}{100 * wrong[k] / total[k]:7.2f}{near[k]:8}")
bad = sorted(np.flatnonzero(read != y), key=lambda i: -sure[i])
print("model sure (0.99 or more) and differing:", int((sure[bad] >= 0.99).sum()))

os.makedirs("work/validate", exist_ok=True)
with open(f"work/validate/{name}.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f)
    w.writerow(["dataset", "file", "label", "model", "confidence"])
    for i in bad:
        w.writerow([source(rows[i][0]), rows[i][0], int(y[i]), int(read[i]), f"{sure[i]:.3f}"])
page = Image.new("RGB", (16 * 70, 8 * 112), "white")
for n, i in enumerate(bad[:128]):
    a, b = (n % 16) * 70, (n // 16) * 112
    page.paste(Image.fromarray(x[i]).resize((60, 96), Image.BICUBIC), (a + 5, b))
    ImageDraw.Draw(page).text((a + 5, b + 98), f"{y[i]} > {read[i]}", fill="black")
page.save(f"work/validate/{name}.png")
