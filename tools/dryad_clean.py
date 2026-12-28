"""Move suspect wheels (work/<name>_judge.csv) out of the wheel folder. Nothing is deleted.

python tools/dryad_clean.py <wheel folder> [name] [lower]   (as given to dryad_judge.py)
wrong:  flagged by dryad_judge.py
window: the other wheels of a window with two or more flagged
unsure: the judge and the teacher both fail to back the label, but not surely enough to flag
"""
import csv, shutil, sys
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parents[1]
folder = Path(sys.argv[1])
tag = sys.argv[2] if len(sys.argv) > 2 else "dryad"
lower = "lower" in sys.argv[3:]
out = root / f"work/{tag}_cells_rejected"


def window(name):
    return name.split(".0_", 1)[1].rsplit("_w", 1)[0]


with open(root / f"work/{tag}_judge.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
flags = Counter(window(r["file"]) for r in rows if r["flag"] == "1")
moved = {}
for r in rows:
    y, v = int(r["label"]), round(float(r["teacher"]) * 10)
    diff = (v / 10 - y + 5) % 10 - 5
    backs = -0.75 <= diff <= (1.25 if lower else 0.75) or v == y
    backs = backs or (lower and int(r["judge"]) == (y + 1) % 10)
    if r["flag"] == "1":
        moved[r["file"]] = "wrong"
    elif flags[window(r["file"])] >= 2:
        moved[r["file"]] = "window"
    elif int(r["judge"]) != y and not backs:
        moved[r["file"]] = "unsure"

for name, why in moved.items():
    (out / why).mkdir(parents=True, exist_ok=True)
    shutil.move(folder / "images" / name, out / why / name)
for labels in ("labels_10.txt", "labels_10_shuffle.txt"):
    lines = (folder / labels).read_text(encoding="utf-8").splitlines()
    keep = [l for l in lines if l.split("\t")[0] not in moved]
    (folder / labels).write_text("".join(l + "\n" for l in keep), encoding="utf-8", newline="\r\n")

left = {p.name for p in (folder / "images").iterdir()}
listed = [l.split("\t")[0] for l in (folder / "labels_10.txt").read_text(encoding="utf-8").splitlines()]
print(Counter(moved.values()))
print("images left", len(left), "| labels", len(listed), "| match", set(listed) == left)
