"""Re-read every capture with the v43 teacher (10 classes: whole digits). Output: work/labels/{manifest.csv,probs.npz}."""
import csv, os, sys
from multiprocessing import Pool
import numpy as np, onnxruntime as ort
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import captures as c

MODELS = ("v43",)
# The device boxes sit to the right of the wheels in the September batch (measured on samples).
SHIFT = {"uploads_27.09.2026_decale_gauche": -0.0225}
S = None


def init():
    global S
    o = ort.SessionOptions()
    o.intra_op_num_threads = o.inter_op_num_threads = 1
    S = [ort.InferenceSession(f"teachers/digit_recognizer_{n}.onnx", o) for n in MODELS]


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
        P = np.stack([s.run(None, {"input": x})[0] for s in S]).astype(np.float16)
    except Exception as e:
        info[-1] = f"{type(e).__name__}: {e}"
        P = np.zeros((len(MODELS), 8, 10), np.float16)
    return info, P


if __name__ == "__main__":
    rows = c.list_captures()
    os.makedirs("work/labels", exist_ok=True)
    infos, probs = [], np.zeros((len(rows), len(MODELS), 8, 10), np.float16)
    with Pool(10, initializer=init) as pool:
        for i, (info, P) in enumerate(pool.imap(read, rows, chunksize=64)):
            infos.append(info)
            probs[i] = P
            if i % 10000 == 0:
                print(i, "/", len(rows), flush=True)
    with open("work/labels/manifest.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["path", "meter", "batch", "time", "device_value", "device_conf", "error"])
        w.writerows(infos)
    np.savez("work/labels/probs.npz", probs=probs, models=np.array(MODELS))
    print("done", len(rows), "errors", sum(bool(r[-1]) for r in infos))
