"""Merge WMeter5K's label_train.txt and label_val.txt into label_shuffle.txt, the file trained on.

    python tools/shuffle_wmeter.py        (on the host: the container mounts data read-only)

The two splits do not overlap. train.py holds its own split out (train.held).
"""
import random

D = "data/train/WMeter5K/"
lines = [l for s in ("train", "val") for l in open(D + f"label_{s}.txt", encoding="utf8").read().splitlines() if l.strip()]
names = [l.split("\t")[0] for l in lines]
if len(set(names)) != len(names):
    raise SystemExit("an image is listed twice")
random.Random(0).shuffle(lines)
with open(D + "label_shuffle.txt", "w", encoding="utf8", newline="\n") as f:
    f.write("\n".join(lines) + "\n")
print(len(lines), "lines written to", D + "label_shuffle.txt")
