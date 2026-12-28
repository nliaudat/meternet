"""Which end of a level counter cut is the left one. The finder gives the tilt only up to a half turn.

    docker compose run --rm meternet python tools/updown.py          train, work/runs/updown/

upright(model, im, rect) returns the rectangle the right way round; cut it with finder.cut.
"""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import finder as f, train as t
from model import Inverted, conv

OUT = "work/runs/updown"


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


def main():
    torch.manual_seed(0)
    g = np.load(f"{t.DATA}/public_train_g.npy")
    public = t.load("public_train")[0][np.array([not t.held(k) for k in g])]
    own = t.load("own_train")[0]
    public, own = (torch.from_numpy(a).permute(0, 3, 1, 2) for a in (public, own))
    model = UpDown().cuda()
    print("parameters", sum(q.numel() for q in model.parameters()), "windows", len(public), len(own), flush=True)
    epochs, steps = 12, 100
    opt = torch.optim.AdamW(model.parameters(), 5e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-3, total_steps=epochs * steps)
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for _ in range(steps):
            # a quarter own meters: two meters only, so more would teach their look
            x = torch.cat([a[torch.randint(len(a), (n,))] for a, n in ((public, 192), (own, 64))]).cuda()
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
    for name in ("own_recent", "test_scut", "test_wmeter", "test_dryad5", "test_dryad6"):   # never trained on
        x = torch.from_numpy(t.load(name)[0]).permute(0, 3, 1, 2)
        with torch.no_grad():
            right = []
            for i in range(0, len(x), 512):
                b = t.augment(x[i:i + 512].cuda(), False)
                right += (model(b) <= 0).tolist() + (model(b.flip(2, 3)) > 0).tolist()
        res[name] = round(float(np.mean(right)), 4)
    print("RESULT", json.dumps(res), flush=True)
    os.makedirs(OUT, exist_ok=True)
    torch.save(model.state_dict(), f"{OUT}/last.pt")
    json.dump(res, open(f"{OUT}/results.json", "w"))


if __name__ == "__main__":
    main()
