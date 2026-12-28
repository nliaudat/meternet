"""MeterNet: window (3, 48, 320) in [0, 1] -> (10 slots, 11 classes).

Classes 0-9 are digits; 10 is "no wheel here". Weights trained before 2026-12-29 have 101 classes
(wheel positions in tenths, then "no wheel") and still load.
"""
import math
import torch
from torch import nn

SLOTS, CLASSES = 10, 11
BLANK = CLASSES - 1


def conv(cin, cout, k=3, stride=1, groups=1, act=True):
    pad = (k - 1) // 2
    layers = [nn.Conv2d(cin, cout, k, stride, pad, groups=groups, bias=False), nn.BatchNorm2d(cout)]
    if act:
        layers.append(nn.ReLU6(inplace=True))
    return nn.Sequential(*layers)


class Inverted(nn.Module):
    def __init__(self, cin, cout, stride=1, expand=4):
        super().__init__()
        mid = cin * expand
        self.body = nn.Sequential(conv(cin, mid, 1), conv(mid, mid, 3, stride, mid),
                                  conv(mid, cout, 1, act=False))
        self.skip = stride in (1, (1, 1)) and cin == cout

    def forward(self, x):
        y = self.body(x)
        return x + y if self.skip else y


class Backbone(nn.Module):
    def __init__(self, width=1.0):
        super().__init__()
        a, b, c, d = (int(v * width) for v in (32, 48, 64, 96))
        self.net = nn.Sequential(
            conv(3, a, 3, 2),                                    # 24 x 160
            Inverted(a, b, 2), Inverted(b, b),                   # 12 x 80
            Inverted(b, c, (2, 1)), Inverted(c, c), Inverted(c, c),     # 6 x 80
            Inverted(c, d, (2, 1)), Inverted(d, d), Inverted(d, d),     # 3 x 80
        )
        self.collapse = nn.Sequential(nn.Conv2d(d, d, (3, 1), bias=False), nn.BatchNorm2d(d),
                                      nn.ReLU6(inplace=True))    # 1 x 80
        self.dim = d

    def forward(self, x):
        return self.collapse(self.net(x * 2 - 1)).squeeze(2)     # (n, d, 80)


class AttentionHead(nn.Module):
    """One learned query per possible wheel looks across the width. Plain MatMul/Softmax ops."""

    def __init__(self, d, heads=4, columns=80):
        super().__init__()
        self.heads = heads
        self.context = nn.Sequential(nn.Conv1d(d, d, 5, padding=2, groups=d), nn.Conv1d(d, d, 1), nn.ReLU6())
        self.position = nn.Parameter(torch.randn(1, columns, d) * 0.02)
        self.query = nn.Parameter(torch.randn(1, SLOTS, d) * 0.02)
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU6(), nn.Linear(2 * d, d))
        self.out = nn.Linear(d, CLASSES)

    def forward(self, f):
        f = f + self.context(f)
        f = f.transpose(1, 2) + self.position
        n, w, d = f.shape
        h = self.heads

        def split(t):
            return t.reshape(t.shape[0], t.shape[1], h, d // h).transpose(1, 2)

        q = split(self.q(self.query)).expand(n, -1, -1, -1)
        k, v = split(self.k(f)), split(self.v(f))
        a = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(d // h), dim=-1)
        y = (a @ v).transpose(1, 2).reshape(n, SLOTS, d)
        y = self.norm1(self.query + self.o(y))
        return self.out(self.norm2(y + self.ffn(y)))


class ConvHead(nn.Module):
    """Baseline without attention: pool the width into 10 equal parts."""

    def __init__(self, d):
        super().__init__()
        self.mix = nn.Sequential(nn.Conv1d(d, d, 5, padding=2), nn.BatchNorm1d(d), nn.ReLU6(),
                                 nn.Conv1d(d, d, 5, padding=2), nn.BatchNorm1d(d), nn.ReLU6())
        self.pool = nn.AvgPool1d(8)
        self.out = nn.Conv1d(d, CLASSES, 1)

    def forward(self, f):
        return self.out(self.pool(self.mix(f))).transpose(1, 2)


class MeterNet(nn.Module):
    def __init__(self, head="attention", width=1.0):
        super().__init__()
        self.backbone = Backbone(width)
        d = self.backbone.dim
        self.head = AttentionHead(d) if head == "attention" else ConvHead(d)

    def load_state_dict(self, state, *args, **kwargs):
        classes, old = len(state["head.out.bias"]), self.head.out
        if classes != len(old.bias):                          # weights with another number of classes
            new = nn.Linear(old.in_features, classes) if isinstance(old, nn.Linear) \
                else nn.Conv1d(old.in_channels, classes, 1)
            self.head.out = new.to(old.weight.device).train(self.training)
        return super().load_state_dict(state, *args, **kwargs)

    def forward(self, x):
        return self.head(self.backbone(x))
