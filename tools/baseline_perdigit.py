"""The current method on the same test windows: cut equal cells, read each with the per-digit teacher.

The number of wheels is taken from the truth (8 for Kaggle), which favours this baseline,
while equal cells (no per-wheel boxes) work against it.
"""
import json, os, sys
import numpy as np, onnxruntime as ort
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reading import decode, nearest, right


def read(session, window, n, rule=decode):
    content = Image.fromarray(window[4:52, 16:336])
    pitch = 320 / n
    x = np.stack([np.asarray(content.crop((round(i * pitch), 0, round((i + 1) * pitch), 48))
                             .resize((20, 32), Image.BILINEAR), np.float32).transpose(2, 0, 1)
                  for i in range(n)]) / 255
    return rule([10 * int(p) for p in session.run(None, {"input": x})[0].argmax(1)])   # digit -> tenths


s = ort.InferenceSession("teachers/digit_recognizer_v43.onnx")
results = {}
for name in ("own_recent", "test_kaggle", "test_scut", "test_wmeter", "test_dryad5", "test_dryad6"):
    truth = np.load(f"work/prepared/{name}_s.npy")
    x = np.load(f"work/prepared/{name}_x.npy", mmap_mode="r")
    exact = digits = total = 0
    for i, t in enumerate(map(str, truth)):
        if name == "test_kaggle":
            exact += right(read(s, np.array(x[i]), 8, nearest), t)
            continue
        p = read(s, np.array(x[i]), len(t))
        exact += p == t
        digits += sum(a == b for a, b in zip(p, t))
        total += len(t)
    results[name] = {"whole": round(exact / len(truth), 4), "n": len(truth)}
    if total:
        results[name]["digit"] = round(digits / total, 4)
    print(name, results[name], flush=True)
os.makedirs("work/runs", exist_ok=True)
json.dump(results, open("work/runs/baseline_perdigit.json", "w"), indent=2)
