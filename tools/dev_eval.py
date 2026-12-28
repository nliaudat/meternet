"""Score readers on the development Kaggle photos (those not on the clean list).

  python tools/dev_eval.py run [run ...]        a run is a folder of work/runs; a+b+c averages several

Reads work/reader_errors/all.pkl: the windows cut by the drawn outline and by finder_long.
The clean photos are not in it, so nothing here may be tuned on them.

--known-count reads at least as many wheels as the Kaggle value has digits, taken from the truth.
It shows what knowing the meter's wheel count could give; it is not a score of the reader alone.
--argmax stops at the first slot where blank is the likeliest class, the rule of the older tables.
"""
import collections, os, pickle, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as t
from model import MeterNet
from reading import BLANK_SURE, bad_outlines, kaggle_digits, nearest


def mistakes(reads, need):
    """Shares of the readings that fail in the two commonest ways, and at all."""
    c = collections.Counter()
    for r, n in zip(reads, need):
        if r.startswith(n):
            continue
        c["wrong"] += 1
        k = len(n)
        if len(r) < k:
            c["too few"] += 1
        elif r[:k - 1] == n[:k - 1]:
            c["last by one" if (int(r[k - 1]) - int(n[k - 1])) % 10 in (1, 9) else "last other"] += 1
    return {key: 100 * c[key] / len(need) for key in ("wrong", "last by one", "last other", "too few")}


def main():
    a = pickle.load(open("work/reader_errors/all.pkl", "rb"))
    bad, device = bad_outlines(), "cuda" if torch.cuda.is_available() else "cpu"
    good = np.array([n not in bad for n in a["names"]])       # a misplaced outline only spoils the outline cut
    need = [kaggle_digits(v) for v in a["values"]]
    cache = {}

    def probs(run, key):
        if (run, key) not in cache:
            saved = torch.load(f"work/runs/{run}/last.pt", weights_only=False, map_location=device)
            m = MeterNet(saved["args"].get("head", "attention"), saved["args"].get("width", 1.0)).to(device).eval()
            m.load_state_dict(saved["model"])
            x = a[key]
            with torch.no_grad():
                cache[run, key] = np.concatenate([
                    m(t.augment(torch.from_numpy(x[i:i + 256]).permute(0, 3, 1, 2).to(device), False))
                    .float().softmax(-1).cpu().numpy() for i in range(0, len(x), 256)])
        return cache[run, key]

    def reads(p, count=None):
        out = []
        for i, q in enumerate(t.wheels(torch.from_numpy(p), sure)):
            if count and len(q) < count[i]:                   # too few: take the best position in each slot
                q = (p[i, :count[i], :-1].argmax(-1) * (100 // (p.shape[-1] - 1))).tolist()
            out.append(nearest(q))
        return out

    sure = None if "--argmax" in sys.argv else BLANK_SURE     # --argmax: the rule up to 2026-12-27

    known = "--known-count" in sys.argv                       # as if the meter's number of wheels were given
    count = [len(n) for n in need] if known else None
    for spec in (v for v in sys.argv[1:] if not v.startswith("--")):
        for key, name, keep in (("cuts", "outline", good), ("finder_cuts", "finder", np.ones(len(need), bool))):
            p = np.mean([probs(run, key) for run in spec.split("+")], 0)
            m = mistakes([r for r, k in zip(reads(p, count), keep) if k], [n for n, k in zip(need, keep) if k])
            print(f"{spec:40.40s} {name:8s} n {keep.sum()}  right {100 - m['wrong']:5.1f}  |  last by one "
                  f"{m['last by one']:4.1f}  last other {m['last other']:4.1f}  too few {m['too few']:4.1f}", flush=True)


if __name__ == "__main__":
    main()
