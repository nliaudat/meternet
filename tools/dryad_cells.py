"""Dryad word-wheel training windows cut into single wheels, 10 classes only.

For the old per-digit project: python tools/dryad_cells.py <output folder>
Dryad labels whole digits, so there are no tenth positions and no labels_100 file.
The last wheel is left out (often between two digits, labelled by another rule).
Also writes work/dryad_cells_disagree.png, the wheels the teacher model disputes most.
"""
import csv, random, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, onnxruntime as ort
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parent))
import teachers

root = Path(__file__).resolve().parents[1]
data = root / "data/train/dryad_wordwheel"
out = Path(sys.argv[1])
(out / "images").mkdir(parents=True)          # fails rather than overwrite

with open(root / "work/dryad_orientation.csv", encoding="utf8") as f:
    turns = {r["file"]: r["turn_by_label"] == "1" for r in csv.DictReader(f)
             if r["digits"] == "5" and r["split"] == "train" and r["sure"] == "1"}

wheels = []                                   # (window path, turn, wheel, digits, label, name)
for n in (5, 6):
    base = data / f"recognition/recognition_{n}-digit/train"
    labels = (data / "revised_recognition_5-digit_train_label/5-digit_train_rec_label_CSV.csv" if n == 5
              else base / "6-digit_train_rec_label_CSV.csv")
    with open(labels, encoding="utf-8-sig") as f:
        for r in csv.reader(f):
            if len(r[1]) != n or (n == 5 and r[0] not in turns):
                continue
            turn = turns[r[0]] if n == 5 else r[2] == "1"
            for i in range(n - 1):
                name = f"{r[1][i]}.0_dryad{n}_{Path(r[0]).stem}_w{i}.jpg"
                wheels.append((base / f"{n}-digit_train_img" / r[0], turn, i, n, int(r[1][i]), name))

def cut(w):
    path, turn, i, n = w[:4]
    im = Image.open(path).convert("RGB")
    if turn:
        im = im.rotate(180)
    width, height = im.size
    return im.crop((round(i * width / n), 0, round((i + 1) * width / n), height))


wheels.sort(key=lambda w: w[5])
with ThreadPoolExecutor(8) as pool:
    cells = list(pool.map(cut, wheels))
unique = {}                                   # Dryad repeats many windows: keep one of each crop
for w, c in zip(wheels, cells):
    unique.setdefault(c.tobytes(), (w, c))
pairs = list(unique.values())

random.seed(0)
cap = max(sum(w[4] == d for w, _ in pairs) for d in range(1, 10))
zeros = [p for p in pairs if p[0][4] == 0]
pairs = [p for p in pairs if p[0][4] != 0] + random.sample(zeros, min(cap, len(zeros)))
pairs.sort(key=lambda p: p[0][5])
wheels, cells = [p[0] for p in pairs], [p[1] for p in pairs]
with ThreadPoolExecutor(8) as pool:
    list(pool.map(lambda p: p[1].save(out / "images" / p[0][5], quality=95), pairs))

lines = [f"{w[5]}\t{w[4]}\n" for w in wheels]
(out / "labels_10.txt").write_text("".join(lines), encoding="utf-8", newline="\r\n")
random.shuffle(lines)
(out / "labels_10_shuffle.txt").write_text("".join(lines), encoding="utf-8", newline="\r\n")
(out / "README.txt").write_text(
    "Dryad word-wheel wheels (doi:10.5061/dryad.7d7wm3860), training splits only.\n"
    "10 CLASSES ONLY. Labels are whole digits: do not generate labels_100 for this folder.\n"
    "Built by D:\\meternet\\tools\\dryad_cells.py\n", encoding="utf-8", newline="\r\n")

s = ort.InferenceSession(str(root / teachers.BEST))
x = np.stack([np.asarray(c.resize((20, 32), Image.BILINEAR), np.float32).transpose(2, 0, 1) for c in cells]) / 255
ys = np.concatenate([s.run(None, {"input": x[i:i + 512]})[0] for i in range(0, len(x), 512)])
disputed, slips = [], 0
for k, (w, y) in enumerate(zip(wheels, ys)):
    p = int(y.argmax())
    if abs((p / 10 - w[4] + 5) % 10 - 5) > 0.75:
        if p == w[4]:                          # the teacher answering with a 10-class index
            slips += 1
            continue
        prob = y if y.min() >= 0 and abs(y.sum() - 1) < 1e-3 else np.exp(y - y.max()) / np.exp(y - y.max()).sum()
        disputed.append((float(prob[p]), p / 10, k))
disputed.sort(reverse=True)

sheet = Image.new("RGB", (20 * 90, 10 * 80), "white")
for j, (_, p, k) in enumerate(disputed[:200]):
    x0, y0 = j % 20 * 90, j // 20 * 80
    sheet.paste(cells[k], (x0 + 25, y0))
    ImageDraw.Draw(sheet).text((x0 + 8, y0 + 64), f"label {wheels[k][4]} the teacher {p}", fill="black")
sheet.save(root / "work/dryad_cells_disagree.png")

print("cells", len(wheels), "zero cap", cap)
print("per class", [sum(w[4] == d for w in wheels) for d in range(10)])
print("the teacher index slips:", slips)
print("the teacher disagrees by more than 0.75:", len(disputed), f"({len(disputed) / len(wheels):.1%})")
