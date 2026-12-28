"""Find wrong labels in a wheel folder (report only).

python tools/dryad_judge.py <wheel folder> <trusted folder with labels_10.txt> [name] [lower]
name (default dryad) names the output files. lower: the folder follows the lower-digit rule, so
reading the next digit up (a half-turned wheel) is never held against a label.
Five small classifiers, each scoring the windows it did not train on. A wheel is flagged when the
classifier is sure of another digit and the teacher model does not back the label.
Writes work/<name>_judge.csv (every wheel) and two sheets of examples.
"""
import csv, os, random, sys, zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import teachers

root = Path(__file__).resolve().parents[1]
FOLDS, EPOCHS, SURE = 5, 8, 0.9


def read(folder, limit=None):
    rows = [l.rstrip("\r\n").split("\t") for l in open(Path(folder) / "labels_10.txt", encoding="utf-8") if l.strip()]
    if limit:
        rows = random.Random(0).sample(rows, min(limit, len(rows)))
    x = np.stack([np.asarray(Image.open(Path(folder) / "images" / r[0]).convert("RGB").resize((20, 32), Image.BILINEAR),
                             np.uint8).transpose(2, 0, 1) for r in rows])
    return [r[0] for r in rows], x, np.array([int(r[1]) for r in rows], np.int64)


def window(name):
    return name.split(".0_", 1)[1].rsplit("_w", 1)[0]


def fold(job):
    k, x, y, fold_of, tx, ty, threads = job
    import torch
    from torch import nn
    torch.set_num_threads(threads)
    torch.manual_seed(k)

    def norm(a):                                   # per image: brightness and contrast removed
        a = a.float()
        return (a - a.mean((1, 2, 3), keepdim=True)) / (a.std((1, 2, 3), keepdim=True) + 5)

    def block(i, o):
        return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]

    net = nn.Sequential(*block(3, 24), *block(24, 48), *block(48, 96), nn.Flatten(),
                        nn.Dropout(0.3), nn.Linear(96 * 4 * 2, 10))
    train = fold_of != k
    a = torch.from_numpy(np.concatenate([x[train], tx]))
    b = torch.from_numpy(np.concatenate([y[train], ty]))
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=EPOCHS * (len(a) // 256))
    for _ in range(EPOCHS):
        order = torch.randperm(len(a))
        for s in range(len(a) // 256):
            i = order[s * 256:(s + 1) * 256]
            batch = norm(a[i])
            batch = torch.roll(batch, tuple(random.randint(-2, 2) for _ in range(2)), (2, 3))
            loss = nn.functional.cross_entropy(net(batch), b[i], label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    net.eval()
    with torch.no_grad():
        return k, net(norm(torch.from_numpy(x[~train]))).softmax(1).numpy()


def sheet(rows, images, path):
    s = Image.new("RGB", (20 * 90, 10 * 80), "white")
    for j, r in enumerate(rows[:200]):
        x0, y0 = j % 20 * 90, j // 20 * 80
        s.paste(Image.open(images / r["file"]).convert("RGB").resize((40, 60)), (x0 + 25, y0))
        ImageDraw.Draw(s).text((x0 + 8, y0 + 64), f"label {r['label']} judge {r['judge']}", fill="black")
    s.save(path)


def main():
    import onnxruntime as ort
    wheels = Path(sys.argv[1])
    names, x, y = read(wheels)
    _, tx, ty = read(sys.argv[2], limit=8000)
    tag = sys.argv[3] if len(sys.argv) > 3 else "dryad"
    lower = "lower" in sys.argv[4:]
    fold_of = np.array([zlib.crc32(window(n).encode()) % FOLDS for n in names])
    threads = max(1, (os.cpu_count() or 8) // FOLDS)
    prob = np.zeros((len(y), 10), np.float32)
    with ProcessPoolExecutor(FOLDS) as pool:
        for k, p in pool.map(fold, [(k, x, y, fold_of, tx, ty, threads) for k in range(FOLDS)]):
            prob[fold_of == k] = p
    judge = prob.argmax(1)

    s = ort.InferenceSession(str(root / teachers.BEST))
    a = x.astype(np.float32) / 255
    v = np.concatenate([s.run(None, {"input": a[i:i + 512]})[0].argmax(1) for i in range(0, len(a), 512)])
    # the teacher backs the label if within 0.75 of it, or if it answered with a 10-class index
    diff = (v / 10 - y + 5) % 10 - 5
    backs = ((diff >= -0.75) & (diff <= (1.25 if lower else 0.75))) | (v == y)
    if lower:
        backs |= judge == (y + 1) % 10

    rows = [{"file": n, "label": int(y[i]), "judge": int(judge[i]), "p_judge": round(float(prob[i].max()), 3),
             "p_label": round(float(prob[i, y[i]]), 3), "teacher": int(v[i]) / 10,
             "flag": int(judge[i] != y[i] and prob[i].max() >= SURE and not backs[i])}
            for i, n in enumerate(names)]
    with open(root / f"work/{tag}_judge.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    flagged = sorted((r for r in rows if r["flag"]), key=lambda r: r["p_label"])
    doubt = [r for r in rows if not r["flag"] and r["judge"] != r["label"]]
    random.Random(0).shuffle(doubt)
    random.Random(0).shuffle(mixed := list(flagged))
    sheet(mixed, wheels / "images", root / f"work/{tag}_judge_flagged.png")
    sheet(doubt, wheels / "images", root / f"work/{tag}_judge_doubt.png")

    print("judge agrees with label:", f"{(judge == y).mean():.1%}")
    print("flagged:", len(flagged), "| judge differs but not flagged:", len(doubt))
    counts = {}
    for r in flagged:
        counts[window(r["file"])] = counts.get(window(r["file"]), 0) + 1
    print("windows with 1 flagged wheel:", sum(c == 1 for c in counts.values()),
          "| with 2 or more:", sum(c >= 2 for c in counts.values()))
    for r in rows:
        if r["file"] in ("9.0_dryad6_train2206_w0.jpg", "9.0_dryad6_train2272_w4.jpg"):
            print(r)


if __name__ == "__main__":
    main()
