"""Which end of a level counter cut is the left one. The finder gives the tilt only up to a half turn.

    docker compose run --rm meternet python tools/updown.py          train, work/runs/updown/
    ... python tools/updown.py --no-own --run updown_data            public_train only, work/runs/updown_data/

--no-own reads no own capture (work/prepared/own_*), for training or testing. --run names the run; a
named run that already exists is not overwritten.
--more WEIGHTS adds what public_train leaves out of the MORE sets (see unused()). Many of these are upside
down whatever their label says, so the network in WEIGHTS says which way up; unsure ones are left out.

--balance fills half of the public part of each batch with readings that do not start with 0. Most do
(85%), and the network then takes the leading zeros for the left end.
SCUT-WMN is not trained on: its windows all have the same rotation.

upright(model, im, rect) returns the rectangle the right way round; cut it with finder.cut.
"""
import argparse, json, os, sys
from collections import Counter
from multiprocessing import Pool
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import finder as f, prepare as p, train as t
from model import Inverted, conv

OUT = "work/runs/updown"
MORE = ("dryad_wordwheel", "lquintero07", "pwa.v1i.tensorflow", "d7")


class UpDown(nn.Module):
    """One number per window: above 0 means upside down. Four columns are kept, as the ends differ."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(conv(3, 16, 3, 2), Inverted(16, 16, 2), Inverted(16, 24, 2), Inverted(24, 32, 2),
                                 conv(32, 32, 1), nn.AdaptiveAvgPool2d((1, 4)), nn.Flatten(), nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x * 2 - 1)[:, 0]


def load(device="cuda", path=f"{OUT}/last.pt"):
    m = UpDown().to(device).eval()
    m.load_state_dict(torch.load(path, map_location=device))
    return m


@torch.no_grad()
def upright(model, im, rect, device="cuda"):
    x = torch.from_numpy(np.array(f.cut(im, rect))).permute(2, 0, 1)[None].to(device)
    x = t.augment(x, False)
    down = model(x).item() > model(x.flip(2, 3)).item()       # both ways round, a little surer
    return (rect[0] + 180, *rect[1:]) if down else rect


def unused():
    """Records of the MORE sets that public_train lacks but that have a counter outline lying flat.

    Dryad detection photos, way up unknown, loose outline, under 4 or over 10 wheels, copies of Kaggle test
    photos. The Dryad test sets and the 1 in 10 of train.held stay out.
    """
    used = {r["path"] for r in p.boxed_rows() + p.dryad(5, "train") + p.dryad(6, "train")}
    out = []
    for name in MORE:
        for r in p.records(name):
            k = r["counter"]
            if not k or r["path"] in used or "exclude" in r or "doubt" in r:
                continue
            if r.get("split") == "test" or r["image"].startswith("detection/test/"):    # detection has no split
                continue
            tl, tr, _, bl = np.array(k["quad"], float)
            key = f"dryad {r['group']}" if name == "dryad_wordwheel" else r["group"]
            if np.linalg.norm(tr - tl) > np.linalg.norm(bl - tl) and not t.held(key):
                out.append(r)
    return out


@torch.no_grad()
def more_windows(weights):
    """The windows of unused(), turned upright by the network in weights; unsure ones left out."""
    records = unused()
    with Pool(8) as pool:
        x = torch.from_numpy(np.stack(pool.map(p.pixels, records, chunksize=16))).permute(0, 3, 1, 2)
    model = load("cuda", weights)
    kept, names, turned = [], [], 0
    for i in range(0, len(x), 512):
        w = x[i:i + 512]
        b = t.augment(w.cuda(), False)
        a, c = model(b), model(b.flip(2, 3))
        sure = (((a > 0) != (c > 0)) & ((a - c).abs() > 2)).cpu()
        down = (a > c).cpu()
        turned += int((sure & down).sum())
        kept.append(torch.where(down[:, None, None, None], w.flip(2, 3), w)[sure])
        names += [r["path"].split("/")[2] for r, ok in zip(records[i:i + 512], sure.tolist()) if ok]
    out = torch.cat(kept)
    print("more photos", len(x), "kept", len(out), "of them turned", turned, dict(Counter(names)), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-own", action="store_true", help="train and test without the own captures")
    ap.add_argument("--balance", action="store_true", help="half the public batch: readings not starting with 0")
    ap.add_argument("--run", help="write work/runs/<run>/, which must not exist yet")
    ap.add_argument("--more", metavar="WEIGHTS", help="add the unused photos of MORE, way up from WEIGHTS")
    args = ap.parse_args()
    out = OUT
    if args.run:
        out = f"work/runs/{args.run}"
        if os.path.exists(out):
            raise SystemExit(f"{out} exists: choose another --run")
    torch.manual_seed(0)
    g = np.load(f"{t.DATA}/public_train_g.npy")
    public, _, text, _ = t.load("public_train")
    use = np.array([not (t.held(k) or str(k).startswith("scut ")) for k in g])
    public, zero = public[use], np.char.startswith(text[use], "0")
    # a quarter own meters: two meters only, so more would teach their look
    parts = [(public, 256)] if args.no_own else [(public, 192), (t.load("own_train")[0], 64)]
    parts = [(torch.from_numpy(a).permute(0, 3, 1, 2), n) for a, n in parts]
    if args.balance:
        a, n = parts[0]
        parts[:1] = [(a[torch.from_numpy(zero)], n - n // 2), (a[torch.from_numpy(~zero)], n // 2)]
    if args.more:                        # the batch is shared out by the number of windows
        more = more_windows(args.more)
        a, n = parts[0]
        share = round(n * len(more) / (len(a) + len(more)))
        parts[0] = (a, n - share)
        parts.append((more, share))
    model = UpDown().cuda()
    print("parameters", sum(q.numel() for q in model.parameters()), "windows", *(len(a) for a, _ in parts), flush=True)
    epochs, steps = 12, 100
    opt = torch.optim.AdamW(model.parameters(), 5e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-3, total_steps=epochs * steps)
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for _ in range(steps):
            x = torch.cat([a[torch.randint(len(a), (n,))] for a, n in parts]).cuda()
            x = t.augment(x, True, loose=0.5)
            down = torch.rand(len(x), device="cuda") < 0.5
            x = torch.where(down[:, None, None, None], x.flip(2, 3), x)
            loss = F.binary_cross_entropy_with_logits(model(x), down.float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        print(f"epoch {epoch + 1} loss {total / steps:.4f}", flush=True)
    model.eval()
    res = {}
    # test_scut and test_dryad5 and 6 are never trained on; of test_wmeter all but 1 in 10 are
    tests = ("test_scut", "test_wmeter", "test_dryad5", "test_dryad6")
    for name in tests if args.no_own else ("own_recent", *tests):
        x = torch.from_numpy(t.load(name)[0]).permute(0, 3, 1, 2)
        with torch.no_grad():
            right = []
            for i in range(0, len(x), 512):
                b = t.augment(x[i:i + 512].cuda(), False)
                right += (model(b) <= 0).tolist() + (model(b.flip(2, 3)) > 0).tolist()
        res[name] = round(float(np.mean(right)), 4)
    print("RESULT", json.dumps(res), flush=True)
    os.makedirs(out, exist_ok=True)
    torch.save(model.state_dict(), f"{out}/last.pt")
    json.dump(res, open(f"{out}/results.json", "w"))


if __name__ == "__main__":
    main()
