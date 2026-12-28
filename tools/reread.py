"""Re-read every capture with all teachers. Output: work/labels/{manifest.csv,probs.npz}."""
import csv, os, sys
from multiprocessing import Pool
import numpy as np, onnxruntime as ort
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import captures as c
import teachers

CLASSES = (100, 10)
# The device boxes sit to the right of the wheels in the September batch (measured on samples).
SHIFT = {"uploads_27.09.2026_decale_gauche": -0.0225}
S = None


def init():
    global S
    o = ort.SessionOptions()
    o.intra_op_num_threads = o.inter_op_num_threads = 1
    S = [list(teachers.load(n, o).values()) for n in CLASSES]


def read(row):
    meter, ts, path, val, conf = row
    batch = os.path.basename(os.path.dirname(os.path.dirname(path)))
    info = [os.path.relpath(path, c.ROOT), meter, batch, ts, val, conf, ""]
    try:
        im, m = c.load(path)
        dx = round(SHIFT.get(batch, 0.0) * im.width)
        x = c.crops(im, m, dx=dx) / 255
        if len(x) != 8:
            raise ValueError(f"{len(x)} boxes")
        P = [np.stack([s.run(None, {"input": x})[0] for s in group]).astype(np.float16) for group in S]
    except Exception as e:
        info[-1] = f"{type(e).__name__}: {e}"
        P = [np.zeros((len(teachers.paths(n)), 8, n), np.float16) for n in CLASSES]
    return info, P


if __name__ == "__main__":
    rows = c.list_captures()
    os.makedirs("work/labels", exist_ok=True)
    names = [[teachers.name(p) for p in teachers.paths(n)] for n in CLASSES]
    print("100 classes:", names[0], "| 10 classes:", names[1], flush=True)
    infos = []
    probs = [np.zeros((len(rows), len(m), 8, n), np.float16) for m, n in zip(names, CLASSES)]
    with Pool(10, initializer=init) as pool:
        for i, (info, P) in enumerate(pool.imap(read, rows, chunksize=64)):
            infos.append(info)
            probs[0][i], probs[1][i] = P
            if i % 10000 == 0:
                print(i, "/", len(rows), flush=True)
    with open("work/labels/manifest.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["path", "meter", "batch", "time", "device_value", "device_conf", "error"])
        w.writerows(infos)
    np.savez("work/labels/probs.npz", probs=probs[0], models=np.array(names[0]),
             probs10=probs[1], models10=np.array(names[1]))
    print("done", len(rows), "errors", sum(bool(r[-1]) for r in infos))
