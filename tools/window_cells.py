"""SCUT-WMN or UFPR-AMR training windows cut into single wheels, 10 classes only.

python tools/window_cells.py scut|ufpr <D:/digit_images> <output folder>
Labels follow the lower-digit rule. Test splits are left out. UFPR's LCD windows are not wheels:
their cells go to work/ufpr_lcd instead. Neither source folder is written to.
"""
import collections, glob, hashlib, os, random, sys
from pathlib import Path
import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[1]
which, source, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])

windows = []                                  # (id, path, 5 digits)
if which == "scut":
    d = source / "SCUT-WMN_DataSet"
    for line in open(d / "difficult_samples_for_train.txt", encoding="utf-8"):
        if line.strip():
            path, codes = line.split()
            path = d / path                   # codes 10-19 mean between d and d+1: the lower digit d
            windows.append((path.stem, path, "".join(str(int(c) % 10) for c in codes.split(","))))
else:
    for split in ("train", "valid"):
        for p in sorted(glob.glob(str(source / f"UFPR-AMR/extracted_digits/{split}/*.jpg"))):
            stem = Path(p).stem               # reading, leading zeros lost, maybe _<row>
            windows.append((f"{split}-{stem}", Path(p), stem.split("_")[0].zfill(5)))


# LCD or unreadable windows, confirmed by eye (colour alone missed many)
NOT_WHEELS = set((root / "tools/ufpr_not_wheels.txt").read_text().split())


wheels, lcd, seen = [], [], set()
for wid, path, text in windows:
    if not path.exists() or len(text) != 5 or not text.isdigit():
        continue
    im = Image.open(path).convert("RGB")
    w, h = im.size
    screen = f"{which}_{wid}" in NOT_WHEELS
    for i in range(5):
        cell = im.crop((round(i * w / 5), 0, round((i + 1) * w / 5), h))
        key = hashlib.md5(cell.tobytes()).digest()
        if key in seen:
            continue
        seen.add(key)
        (lcd if screen else wheels).append((f"{text[i]}.0_{which}_{wid}_w{i}.jpg", int(text[i]), cell))

random.seed(0)
cap = max(sum(y == d for _, y, _ in wheels) for d in range(1, 10))
zeros = [v for v in wheels if v[1] == 0]
wheels = sorted([v for v in wheels if v[1] != 0] + random.sample(zeros, min(cap, len(zeros))), key=lambda v: v[0])

(out / "images").mkdir(parents=True)          # fails rather than overwrite
for name, _, cell in wheels:
    cell.save(out / "images" / name, quality=95)
lines = [f"{name}\t{y}\n" for name, y, _ in wheels]
(out / "labels_10.txt").write_text("".join(lines), encoding="utf-8", newline="\r\n")
random.shuffle(lines)
(out / "labels_10_shuffle.txt").write_text("".join(lines), encoding="utf-8", newline="\r\n")
licence = "UFPR-AMR is for non-commercial research only.\n" if which == "ufpr" else ""
(out / "README.txt").write_text(
    f"{'SCUT-WMN' if which == 'scut' else 'UFPR-AMR'} wheels, training split only.\n"
    "10 CLASSES ONLY, lower-digit rule: do not generate labels_100 for this folder.\n"
    f"{licence}Built by D:\\meternet\\tools\\window_cells.py\n", encoding="utf-8", newline="\r\n")
if lcd:
    (root / "work/ufpr_lcd").mkdir(exist_ok=True)
    for name, _, cell in lcd:
        cell.save(root / "work/ufpr_lcd" / name, quality=95)

print(which, "wheels", len(wheels), "| lcd set aside", len(lcd), "| zero cap", cap,
      "| per class", [sum(y == d for _, y, _ in wheels) for d in range(10)])
