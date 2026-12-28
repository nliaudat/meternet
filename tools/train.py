"""Train MeterNet on work/prepared/.  python tools/train.py --head attention"""
import argparse, json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import MeterNet, SLOTS
from reading import BLANK_SURE, decode, nearest, right

DATA = "work/prepared"
H, W = 56, 352                       # stored window; the network sees 48 x 320
OWN, PUBLIC, SYNTH = 0, 1, 2
MIXES = {"v1": {OWN: 0.40, PUBLIC: 0.25, SYNTH: 0.35},
         # v2: pick a reading (own) or a photograph (public) first, then one of its images, so
         # repeats do not dominate; no UFPR (electricity meters).
         "v2": {OWN: 0.15, PUBLIC: 0.50, SYNTH: 0.35}}


def grouped(keys, skip=None):
    """Indices of each distinct key, leaving out keys that start with `skip`."""
    out = {}
    for i, k in enumerate(keys):
        k = str(k)
        if not (skip and k.startswith(skip)):
            out.setdefault(k, []).append(i)
    return list(out.values())


def load(name):
    y = np.load(f"{DATA}/{name}_y.npy")
    x = np.array(np.load(f"{DATA}/{name}_x.npy", mmap_mode="r")[:len(y)])
    return x, y, np.load(f"{DATA}/{name}_s.npy"), np.load(f"{DATA}/{name}_c.npy")


def recolour(crop, paper, ink):
    """A wheel crop (h, w, 3) redrawn with the given wheel and digit colours."""
    lum = crop.mean(2)
    lo, mid, hi = np.percentile(lum, (5, 50, 95))
    if mid > (lo + hi) / 2:                                   # dark digit on a light wheel
        a = (mid - lum) / max(mid - lo, 20)
    else:                                                     # light digit on a dark wheel
        a = (lum - mid) / max(hi - mid, 20)
    a = np.clip((a - 0.15) / 0.7, 0, 1)[..., None]
    return paper * (1 - a) + ink * a


def colour(lo, hi):
    """A nearly grey colour with a brightness between lo and hi."""
    return random.uniform(lo, hi) + np.random.uniform(-12, 12, 3)


def red():
    return np.array([random.uniform(140, 230), random.uniform(20, 80), random.uniform(30, 100)])


class Mixed(Dataset):
    def __init__(self, length, mix, meter=0.5, last_range=False, hard=0.0):
        self.hard = hard
        self.meter = meter                                    # share of synthetic strips drawn as a counter
        self.own, self.public = load("own_train"), load("public_train")
        self.mix, self.groups = MIXES[mix], None
        if mix == "v2":
            self.groups = {OWN: grouped(self.own[2]),
                           PUBLIC: grouped(np.load(f"{DATA}/public_train_g.npy"), skip="ufpr ")}
            print("own readings", len(self.groups[OWN]), " public photographs", len(self.groups[PUBLIC]), flush=True)
        if last_range:                                        # 2: labelled by the lower-digit rule
            g = np.load(f"{DATA}/public_train_g.npy")
            lower = np.char.startswith(g, "scut ") | np.char.startswith(g, "ufpr ")
            self.public[3][lower] = 2
        self.crops_x = np.load(f"{DATA}/crops_x.npy")
        self.crops_y = np.load(f"{DATA}/crops_y.npy")
        if hard:                                              # wheels standing between two digits
            tenth = self.crops_y % 10
            self.partway = np.flatnonzero((tenth >= 2) & (tenth <= 8))
            print("part-way wheel crops", len(self.partway), "of", len(self.crops_y), flush=True)
        self.length = length

    def wheel(self, last):
        """Index of a random single-wheel crop; with --hard the last wheel is more often part-way."""
        if self.hard and last and random.random() < 0.5:
            return int(random.choice(self.partway))
        return random.randrange(len(self.crops_y))

    def __len__(self):
        return self.length

    def strip(self):
        """Random wheels side by side: numbers the model cannot have memorised."""
        n = 8 if random.random() < 0.4 else random.randint(4, SLOTS)
        base = np.array([random.randint(30, 235) for _ in range(3)], np.int16)
        img = np.clip(base + np.random.randint(-12, 13, (H, W, 3)), 0, 255).astype(np.uint8)
        pitch = 320 / n
        wheel_w = int(min(pitch, 40) * random.uniform(0.6, 0.95))
        wheel_h = random.randint(36, 52)
        top = (H - wheel_h) // 2
        gain = np.random.uniform(0.6, 1.3, 3)          # one light source for the whole strip
        y = np.full(SLOTS, 100, np.int16)
        for i in range(n):
            j = self.wheel(i == n - 1)
            crop = torch.from_numpy(self.crops_x[j].copy()).permute(2, 0, 1)[None].float()
            crop = F.interpolate(crop, (wheel_h, wheel_w), mode="bilinear", align_corners=False)
            left = int(16 + i * pitch + (pitch - wheel_w) / 2 + random.uniform(-2, 2))
            left = max(0, min(W - wheel_w, left))
            t = max(0, min(H - wheel_h, top + random.randint(-2, 2)))
            patch = crop[0].permute(1, 2, 0).numpy() * gain
            img[t:t + wheel_h, left:left + wheel_w] = np.clip(patch, 0, 255)
            y[i] = self.crops_y[j]
        return img, y, 0

    def counter(self):
        """Random wheels drawn like a water meter: a frame, gaps between wheels, red decimals."""
        n = 8 if random.random() < 0.7 else random.randint(5, 8)
        decimals = n - 5
        img = np.zeros((H, W, 3), np.float32) + colour(40, 230)              # dial round the counter
        pitch = 320 / n
        wheel_w = int(min(pitch, 40) * random.uniform(0.65, 0.97))
        wheel_h = random.randint(34, 48)
        top = (H - wheel_h) // 2 + random.randint(-2, 2)
        frame = random.choice((colour(10, 60), colour(150, 245), colour(150, 245), red()))
        pad_y, pad_x = random.randint(1, 7), random.randint(0, 10)
        img[max(top - pad_y, 0):top + wheel_h + pad_y, max(16 - pad_x, 0):336 + pad_x] = frame
        light = random.random() < 0.75                                       # wheel style of this meter
        paper, ink = (colour(175, 245), colour(10, 70)) if light else (colour(15, 70), colour(180, 250))
        red_paper = random.random() < 0.3                                    # white digits on red wheels
        accent = red()
        shade = 1 - random.uniform(0, 0.5) * np.linspace(-1, 1, wheel_h)[:, None, None] ** 2  # round wheel
        y = np.full(SLOTS, 100, np.int16)
        for i in range(n):
            j = self.wheel(i == n - 1)
            crop = torch.from_numpy(self.crops_x[j].copy()).permute(2, 0, 1)[None].float()
            crop = F.interpolate(crop, (wheel_h, wheel_w), mode="bilinear", align_corners=False)
            is_red = i >= n - decimals
            colours = ((accent, colour(190, 250)) if red_paper else (paper if light else colour(180, 245), accent)) \
                if is_red else (paper, ink)
            left = int(16 + i * pitch + (pitch - wheel_w) / 2 + random.uniform(-1.5, 1.5))
            left = max(0, min(W - wheel_w, left))
            t = max(0, min(H - wheel_h, top + random.randint(-1, 1)))
            img[t:t + wheel_h, left:left + wheel_w] = recolour(crop[0].permute(1, 2, 0).numpy(), *colours) * shade
            y[i] = self.crops_y[j]
        if decimals:
            edge = int(16 + (n - decimals) * pitch)
            if random.random() < 0.4:                                        # red box round the decimals
                y0, y1, x1 = max(top - 3, 0), min(top + wheel_h + 3, H - 3), min(int(16 + n * pitch) + 1, W - 3)
                for ys, xs in ((slice(y0, y0 + 3), slice(edge, x1)), (slice(y1, y1 + 3), slice(edge, x1)),
                               (slice(y0, y1), slice(x1, x1 + 3))):
                    img[ys, xs] = accent
            if random.random() < 0.6:                                        # decimal comma
                cy = min(top + wheel_h - 2, H - 7)
                img[cy:cy + 6, edge - 2:edge + 2] = colour(10, 60)
        light_source = random.uniform(0.65, 1.1) * np.random.uniform(0.92, 1.08, 3)
        img = img * light_source + np.random.normal(0, random.uniform(2, 9), img.shape)
        return np.clip(img, 0, 255).astype(np.uint8), y, 0

    def __getitem__(self, _):
        source = random.choices(list(self.mix), list(self.mix.values()))[0]
        if source == SYNTH:
            img, y, coarse = self.counter() if random.random() < self.meter else self.strip()
        else:
            x, ys, _, k = self.own if source == OWN else self.public
            i = random.choice(random.choice(self.groups[source])) if self.groups else random.randrange(len(ys))
            img, y, coarse = x[i].copy(), ys[i].copy(), k[i]
        return torch.from_numpy(img).permute(2, 0, 1), torch.from_numpy(y).long(), source, int(coarse)


def swap_wheels(x, y, source, p=0.6):
    """Exchange wheel columns between own-meter windows (8 wheels of 40 px each)."""
    own = torch.nonzero(source == OWN).flatten()
    if len(own) < 2:
        return x, y
    x0, y0 = x.clone(), y.clone()
    for wheel in range(8):
        donor = own[torch.randperm(len(own), device=own.device)]
        use = torch.rand(len(own), device=own.device) < p
        a, b = own[use], donor[use]
        left = 16 + 40 * wheel
        x[a, :, :, left:left + 40] = x0[b, :, :, left:left + 40]
        y[a, wheel] = y0[b, wheel]
    return x, y


def tilt_matrix(n, dev, degrees, share=0.5):
    """What a tilted counter looks like once boxed upright, as a map from output to level window.

    The counter (aspect A, height 1) is turned by an angle, its upright bounding box is taken and
    stretched to 320x48, like the crops of a camera that is not level.
    """
    a = torch.deg2rad(torch.empty(n, device=dev).uniform_(-degrees, degrees))
    a = a * (torch.rand(n, device=dev) < share)
    aspect = torch.empty(n, device=dev).uniform_(3.5, 6.5)
    c, s = torch.cos(a), torch.sin(a)
    wide, high = aspect * c + s.abs(), aspect * s.abs() + c
    return torch.stack([c * wide / aspect, s * high / aspect, -s * wide, c * high], 1).view(n, 2, 2)


def augment(x, train, tilt=0.0, loose=0.0):
    """uint8 (n,3,56,352) -> float (n,3,48,320); geometry and light jitter when training."""
    x = x.float() / 255
    n, dev = x.shape[0], x.device

    def u(lo, hi):
        return torch.empty(n, device=dev).uniform_(lo, hi) if train else torch.full((n,), (lo + hi) / 2, device=dev)

    angle, zoom = u(-0.03, 0.03), u(0.94, 1.08)
    cut = (torch.rand(n, device=dev) < loose).float() if train else torch.zeros(n, device=dev)
    angle = angle + cut * u(-0.06, 0.06)
    stretch, shear = u(0.95, 1.05), u(-0.08, 0.08)
    theta = torch.zeros(n, 2, 3, device=dev)
    sx, sy = zoom * stretch * 320 / W, zoom * 48 / H
    theta[:, 0, 0] = sx * torch.cos(angle)
    theta[:, 0, 1] = (-sx * torch.sin(angle) + shear) * 48 / 320
    theta[:, 1, 0] = sy * torch.sin(angle) * 320 / 48
    theta[:, 1, 1] = sy * torch.cos(angle)
    theta[:, 0, 2], theta[:, 1, 2] = u(-0.03, 0.03), u(-0.08, 0.08)
    if train and tilt:
        theta[:, :, :2] = theta[:, :, :2] @ tilt_matrix(n, dev, tilt)
    if train and loose:
        # the counter as a finder cuts it: mostly too tall, sometimes wider, off centre
        wide, high = torch.exp(u(math.log(0.95), math.log(1.2))), torch.exp(u(math.log(0.85), math.log(1.7)))
        theta[:, 0, :2] *= (1 + cut * (wide - 1))[:, None]
        theta[:, 1, :2] *= (1 + cut * (high - 1))[:, None]
        theta[:, 0, 2] += cut * u(-0.05, 0.05)
        theta[:, 1, 2] += cut * u(-0.4, 0.4)
    grid = F.affine_grid(theta, (n, 3, 48, 320), align_corners=False)
    outside = (grid.abs() > 1).any(-1, keepdim=True).permute(0, 3, 1, 2)
    edge = torch.cat([x[:, :, :3].flatten(2), x[:, :, -3:].flatten(2)], 2).mean(2)     # surround colour
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    if train and (tilt or loose):
        # a tilted or loose box reaches past the stored window: fill that with a plain, noisy surround
        surround = edge[:, :, None, None] * torch.empty(n, 1, 1, 1, device=dev).uniform_(0.6, 1.3)
        surround = surround + torch.randn_like(x) * 0.06
        x = torch.where(outside, surround.clamp(0, 1), x)
    if not train:
        return x
    c = (n, 1, 1, 1)
    gamma = torch.exp(u(-0.5, 0.7)).view(c)
    x = x.clamp(1e-4, 1) ** gamma
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * u(0.6, 1.4).view(c) + mean * u(0.35, 1.2).view(c)     # includes dark frames
    x = x * torch.empty(n, 3, 1, 1, device=dev).uniform_(0.85, 1.15)
    blur = (torch.rand(n, device=dev) < 0.3).view(c)
    x = torch.where(blur, F.avg_pool2d(x, 3, 1, 1), x)
    x = x + torch.randn_like(x) * u(0, 0.04).view(c)
    return x.clamp(0, 1)


def fade_last(x, y, p):
    """In a share p of the stored windows, lower the contrast of the last wheel.

    Only where every slot is labelled, so that the number of wheels, and with it the place of the
    last one, is known.
    """
    n = ((y >= 0) & (y < 100)).sum(1)
    pick = (torch.rand(len(x), device=x.device) < p) & (y >= 0).all(1) & (n > 0)
    if not pick.any():
        return x
    cols = torch.arange(W, device=x.device) + 0.5
    pitch = 320 / n.clamp(min=1).float()
    left = 16 + 320 - pitch
    # soft edges, 3 pixels wide
    m = ((cols - left[:, None]) / 3 + 0.5).clamp(0, 1) * ((16 + 320 - cols) / 3 + 0.5).clamp(0, 1)
    m = (m * pick[:, None])[:, None, None, :]
    f = x.float()
    inside = m.expand_as(f[:, :1])
    mean = (f * inside).sum((2, 3), keepdim=True) / inside.sum((2, 3), keepdim=True).clamp(min=1)
    keep = torch.empty(len(x), 1, 1, 1, device=x.device).uniform_(0.2, 0.6)
    faint = mean + (f - mean) * keep
    return (f + (faint - f) * m).round().clamp(0, 255).to(torch.uint8)


def glare(x, p):
    """Soft bright spots, as from a shiny cover, on a share p of the augmented windows (48 x 320)."""
    n, dev = len(x), x.device

    def u(lo, hi):
        return torch.empty(n, 1, 1, device=dev).uniform_(lo, hi)

    ys = torch.arange(48, device=dev).view(1, 48, 1) + 0.5
    xs = torch.arange(320, device=dev).view(1, 1, 320) + 0.5
    pick = u(0, 1) < p
    clear = torch.ones(n, 48, 320, device=dev)
    for spot in range(3):
        # a third of the first spots sit over the last wheels, where faint digits get missed
        cx = torch.where((u(0, 1) < 0.33) & (spot == 0), u(260, 320), u(0, 320))
        cy, a = u(0, 48), u(-1.2, 1.2)
        long, short = torch.exp(u(math.log(8), math.log(45))), torch.exp(u(math.log(3), math.log(14)))
        dx, dy = xs - cx, ys - cy
        r = ((dx * torch.cos(a) + dy * torch.sin(a)) / long) ** 2 + ((dy * torch.cos(a) - dx * torch.sin(a)) / short) ** 2
        on = pick & ((u(0, 1) < 0.5) | (spot == 0))
        clear = clear * (1 - on * u(0.35, 0.95) * torch.exp(-r))
    return 1 - (1 - x) * clear[:, None]


def teacher_probs(teachers, x):
    """Mean of the teachers' class probabilities, (n, slots, classes)."""
    with torch.no_grad():
        return sum(t(x).float().softmax(-1) for t in teachers) / len(teachers)


def soft_targets(y, coarse):
    """Positions are circular: 9.9 is next to 0.0."""
    cls = torch.arange(100, device=y.device)
    d = (cls - y.clamp(0, 99).unsqueeze(-1)).abs()
    d = torch.minimum(d, 100 - d).float()
    sigma = torch.where(coarse.bool(), 3.5, 1.5).view(-1, 1, 1)
    t = torch.exp(-0.5 * (d / sigma) ** 2)
    t = torch.cat([t / t.sum(-1, keepdim=True), torch.zeros(*y.shape, 1, device=y.device)], -1)
    blank = F.one_hot(torch.full_like(y, 100), 101).float()
    return torch.where((y == 100).unsqueeze(-1), blank, t)


def loss_fn(logits, y, coarse):
    known = y >= 0
    logp = F.log_softmax(logits.float(), -1)
    per = -(soft_targets(y, coarse) * logp).sum(-1)
    if (coarse == 2).any():
        # lower-digit rule: a last wheel labelled 3 stands anywhere from 3.0 to 3.9
        wheel = (y >= 0) & (y < 100)
        last = wheel & (wheel.flip(1).cumsum(1).flip(1) == 1) & (coarse == 2)[:, None]
        digit = torch.logsumexp(logp[..., :100].unflatten(-1, (10, 10)), -1)
        per = torch.where(last, -digit.gather(-1, (y.clamp(0, 99) // 10).unsqueeze(-1)).squeeze(-1), per)
    return (per * known).sum() / known.sum().clamp(min=1)


def wheels(prob, sure=BLANK_SURE):
    """Wheel positions of each window, from class probabilities (n, slots, 101).

    Reading stops at the first slot whose blank probability reaches `sure`. A slot before that takes
    its likeliest position, even where blank is the likeliest class. sure=None stops at the first
    slot where blank is the likeliest class (the rule up to 2026-12-27).
    """
    empty = prob.argmax(-1) == 100 if sure is None else prob[..., 100] >= sure
    count = (empty.long().cumsum(1) == 0).sum(1)
    return [row[:n] for row, n in zip(prob[..., :100].argmax(-1).tolist(), count.tolist())]


def predictions(model, x, device, rule=decode):
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(x), 256):
            b = torch.from_numpy(x[i:i + 256]).permute(0, 3, 1, 2).to(device)
            out += [rule(q) for q in wheels(model(augment(b, False)).float().softmax(-1))]
    return out


def score(name, preds, truth):
    exact = digits = total = 0
    for p, t in zip(preds, truth):
        t = str(t)
        if name == "test_kaggle":          # value like 595.825
            exact += right(p, t)
            continue
        exact += p == t
        digits += sum(a == b for a, b in zip(p, t)) if len(p) == len(t) else 0
        total += len(t)
    out = {"whole": round(exact / len(truth), 4), "n": len(truth)}
    if total:
        out["digit"] = round(digits / total, 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="attention", choices=["attention", "conv"])
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--name")
    ap.add_argument("--tilt", type=float, default=0.0,
                    help="largest counter tilt in degrees; 22 helped tilted counters and hurt level ones")
    ap.add_argument("--mix", default="v2", choices=sorted(MIXES))
    ap.add_argument("--loose", type=float, default=0.0,
                    help="share of training windows cut loosely and off centre, as the finder cuts them")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--meter", type=float, default=0.5,
                    help="share of synthetic windows drawn as a counter with frame and red decimals")
    ap.add_argument("--last-range", action="store_true",
                    help="SCUT and UFPR last wheels: accept d.0 to d.9 for label d (not trained with yet)")
    ap.add_argument("--hard", type=float, default=0.0,
                    help="share of windows given a faint last wheel, and share given glare; part-way last wheels too")
    ap.add_argument("--distil", type=float, default=0.0,
                    help="weight of the teachers' averaged output in the loss")
    ap.add_argument("--teachers", default="attention_red,attention_red_s1,attention_red_s2,"
                                          "attention_loose,attention_loose_s1,attention_loose_s2")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = f"work/runs/{args.name or args.head}"
    os.makedirs(out, exist_ok=True)

    data = Mixed(args.steps * args.batch, args.mix, args.meter, args.last_range, args.hard)
    loader = DataLoader(data, args.batch, num_workers=args.workers, pin_memory=device == "cuda",
                        persistent_workers=args.workers > 0, drop_last=True,
                        worker_init_fn=lambda i: (random.seed(torch.initial_seed()),
                                                  np.random.seed(torch.initial_seed() % 2**32)))
    val = load("own_recent")
    model = MeterNet(args.head, args.width).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"device {device}  head {args.head}  parameters {params:,}", flush=True)
    teachers = []
    if args.distil:
        for run in args.teachers.split(","):
            t = MeterNet("attention", 1.0).to(device).eval()
            t.load_state_dict(torch.load(f"work/runs/{run}/last.pt", weights_only=False, map_location=device)["model"])
            teachers.append(t)
    opt = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * args.steps,
                                                pct_start=0.08)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    open(f"{out}/log.jsonl", "w").close()              # a restarted run starts its log again
    for epoch in range(args.epochs):
        model.train()
        start, running = time.time(), 0.0
        for x, y, source, coarse in loader:
            x, y, source, coarse = (t.to(device, non_blocking=True) for t in (x, y, source, coarse))
            x, y = swap_wheels(x, y, source)
            if args.hard:
                # the teachers see the window before it is made harder, under the same geometry and light
                state = torch.cuda.get_rng_state() if device == "cuda" else torch.get_rng_state()
                faded = fade_last(x, y, args.hard)
                after = torch.cuda.get_rng_state() if device == "cuda" else torch.get_rng_state()
                restore = torch.cuda.set_rng_state if device == "cuda" else torch.set_rng_state
                clean = None
                if teachers:
                    restore(state)
                    clean = augment(x, True, args.tilt, args.loose)
                    restore(state)
                x = augment(faded, True, args.tilt, args.loose)
                restore(after)                         # the fade's own draws must not repeat next step
                torch.rand(len(x), device=device)
                x = glare(x, args.hard)
            else:
                x = augment(x, True, args.tilt, args.loose)
                clean = x
            with torch.autocast(device, enabled=device == "cuda"):
                logits = model(x)
                target = teacher_probs(teachers, clean) if teachers else None
            loss = loss_fn(logits, y, coarse)
            if teachers:
                soft = -(target * F.log_softmax(logits.float(), -1)).sum(-1).mean()
                loss = (1 - args.distil) * loss + args.distil * soft
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
        metrics = score("own_recent", predictions(model, val[0], device), val[2])
        line = {"epoch": epoch, "loss": round(running / len(loader), 4), "own_recent": metrics,
                "seconds": round(time.time() - start)}
        print(json.dumps(line), flush=True)
        with open(f"{out}/log.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")
        torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch}, f"{out}/last.pt")

    # The final epoch is the model. own_recent is only two meters, so picking the best epoch on it
    # can keep an early one that has not learned to read other meters.
    results = {"parameters": params}
    for name in ("own_recent", "test_kaggle", "test_scut", "test_wmeter", "test_dryad5", "test_dryad6"):
        x, _, s, _ = load(name)
        results[name] = score(name, predictions(model, x, device, nearest if name == "test_kaggle" else decode), s)
        print(name, results[name], flush=True)
    with open(f"{out}/results.json", "w") as f:
        json.dump(results, f, indent=2)
    model.eval().cpu()
    torch.onnx.export(model, torch.zeros(1, 3, 48, 320), f"{out}/meternet.onnx",
                      input_names=["window"], output_names=["slots"], opset_version=18, dynamo=False)
    print("exported", f"{out}/meternet.onnx")


if __name__ == "__main__":
    main()
