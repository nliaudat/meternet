"""Save every labelled wheel of data/train/ as a picture of its own, to train a single-digit model on.

    python tools/check_labels.py                 (first: it lists the labels the teachers reject)
    python tools/export_wheels.py [set ...]      (on the host: data is read-only in Docker)

Out, in data/digits/<set>/, the layout of the digit_recognizer datasets:
  images/<picture>_<wheel>.png   20 x 32 RGB, straightened and turned the way the counter reads
  labels_10.txt                  file and digit
  suspect.csv                    the wheels every 10-class teacher reads as one same other digit
  source.csv                     the picture and wheel each file was cut from
Suspect wheels are NOT in labels_10.txt. Also left out: the pictures held out from training (train.held,
the Dryad test sets), copies of Kaggle test photos, pictures with "doubt", "exclude" or an unknown
direction, and wheels without a value.
"""
import csv, glob, json, os, sys
from multiprocessing import Pool
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_labels as c
from prepare import test_copies
from train import held

OUT = "data/digits"
# the first word of a picture's key in the split, as prepare.py writes it
SOURCE = {"UFPR-AMR": "ufpr", "scut_wmn": "scut", "WMeter5K": "wmeter", "dryad_wordwheel": "dryad",
          "kaggle_toloka": "kaggle", "badger55": "badger"}


def training(name, r, copies):
    """Whether the reader may train on this picture."""
    group, source = r["group"], SOURCE.get(name)
    if source and not group.startswith(source):
        group = f"{source} {group}"
    return (c.usable(r) and "doubt" not in r and not held(group) and f"data/train/{name}/{r['image']}" not in copies
            and not (name == "dryad_wordwheel" and r.get("split") == "test"))


def save(job):
    number, folder, r, suspects, out = job
    crops, rows = c.cut((folder, r))
    done = []
    for crop, (image, wheel, label) in zip(crops, rows):
        file = f"{number:06d}_{wheel}.png"
        Image.fromarray(crop).save(f"{out}/images/{file}")
        done.append((file, image, wheel, label, suspects.get((image, wheel))))
    return done


def export(name, pool, copies):
    folder, out = f"data/train/{name}", f"{OUT}/{name}"
    listed = f"{c.OUT}/{name}.csv"
    if not os.path.exists(listed):
        print(f"{name}: not checked, nothing exported (tools/check_labels.py)", flush=True)
        return
    if os.path.exists(out):
        raise SystemExit(f"{out} exists: move it away first")
    with open(listed, encoding="utf8") as f:
        suspects = {(r["image"], int(r["wheel"])): r[c.BEST] for r in csv.DictReader(f) if r["all_agree"] == "1"}
    with open(f"{folder}/labels.jsonl", encoding="utf8") as f:
        records = [json.loads(line) for line in f]
    jobs = [(n, folder, r, suspects, out) for n, r in enumerate(records) if training(name, r, copies)]
    os.makedirs(f"{out}/images")
    rows = [row for part in pool.map(save, jobs, chunksize=20) for row in part]
    good = [row for row in rows if row[4] is None]
    with open(f"{out}/labels_10.txt", "w", encoding="utf8", newline="\n") as f:
        f.writelines(f"{file} {label}\n" for file, _, _, label, _ in good)
    with open(f"{out}/suspect.csv", "w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "label", "teachers"])
        w.writerows((file, label, other) for file, _, _, label, other in rows if other is not None)
    with open(f"{out}/source.csv", "w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "image", "wheel"])
        w.writerows(row[:3] for row in rows)
    print(f"{name}: {len(good)} wheels from {len(jobs)} pictures, {len(rows) - len(good)} suspect", flush=True)


def main():
    names = sys.argv[1:] or sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob("data/train/*/labels.jsonl"))
    copies = test_copies()
    with Pool(8) as pool:
        for name in names:
            export(name, pool, copies)


if __name__ == "__main__":
    main()
