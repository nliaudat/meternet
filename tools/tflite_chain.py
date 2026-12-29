"""The whole chain of tools/read.py with all three networks as int8 .tflite, against float, on the CPU.

    docker compose run -d --rm tflite python tools/tflite_export.py serve uint8
    docker compose run --rm -e CUDA_VISIBLE_DEVICES= meternet python tools/tflite_chain.py uint8
    docker compose run --rm -e CUDA_VISIBLE_DEVICES= meternet python tools/tflite_chain.py float

Every third Kaggle tuning photo, as it is and turned upside down (which the up/down network has to
undo). Out: work/tflite/chain_<kind>.json
"""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import finder_box as fb
import read
from reading import bad_outlines, nearest, right

OUT = "work/tflite"


def served(name, d):
    """A stand-in for a torch network: x in [0, 1], NCHW, answered by `tflite_export.py serve`."""
    def run(x):
        np.save(f"{d}/part.npy", (x * 255).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy())
        os.replace(f"{d}/part.npy", f"{d}/ask_{name}.npy")
        start = time.time()
        while not os.path.exists(f"{d}/answer.npz"):
            assert time.time() - start < 120, "no answer: is the serve container running?"
            time.sleep(0.005)
        with np.load(f"{d}/answer.npz") as a:
            out = [torch.from_numpy(a[k]) for k in sorted(a.files)]
        os.remove(f"{d}/answer.npz")
        if name == "finder":                                    # NHWC -> NCHW
            return tuple(o.permute(0, 3, 1, 2) for o in out)
        return out[0]
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["float", "uint8"])
    kind = ap.parse_args().kind
    torch.set_num_threads(4)
    model = read.MeterReader(device="cpu")
    d = f"{OUT}/serve_{kind}"
    if kind == "uint8":
        ends = model.finder.ends
        model.finder, model.updown, model.reader = (served(n, d) for n in ("finder", "updown", "reader"))
        model.finder.ends = ends                        # finder_box.locate and read.py ask for it
    bad = bad_outlines()
    photos = [p for p in fb.kaggle(False) if p[0] not in bad][::3]
    res = {"n": len(photos)}
    for tag, turn in (("upright", 0), ("upside_down", 180)):
        ok, flagged = [], []
        with torch.no_grad():
            for _, im, _, value in photos:
                digits, sure, _ = model.read(im.rotate(turn, expand=True) if turn else im, nearest)
                ok.append(digits is not None and right(digits, value))
                flagged.append(sure < read.SURE)
        ok, flagged = np.array(ok), np.array(flagged)
        res[tag] = {"right": round(float(ok.mean()), 4), "flagged": round(float(flagged.mean()), 4),
                    "wrong_unflagged": round(float((~ok[~flagged]).mean()), 4)}
        print(kind, tag, json.dumps(res[tag]), flush=True)
    with open(f"{OUT}/chain_{kind}.json", "w") as h:
        json.dump(res, h, indent=2)
    if kind == "uint8":
        open(f"{d}/stop", "w").close()


if __name__ == "__main__":
    main()
