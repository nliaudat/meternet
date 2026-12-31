"""Test model: an anchor-free YOLOv8-style digit detector (ten classes) on whole meter photos, for the
tflite_detection component of esphome_ai_component (output_format: yolov8). Own code, no pretrained weights.

    docker compose run --rm meternet python tools/ssdyolo.py prepare
    docker compose run --rm --name mn_ssdyolo meternet python tools/ssdyolo.py train ssdyolo_s1
    docker compose run --rm meternet python tools/ssdyolo.py export ssdyolo_s1
    docker compose run --rm tflite  python tools/ssdyolo.py convert ssdyolo_s1
    docker compose run -d --rm -v ./models:/workspace/models:ro tflite python tools/ssdyolo.py serve
    docker compose run --rm meternet python tools/ssdyolo.py test ssdyolo_s1

`export` also writes work/ssdyolo/<run name>_signed.onnx, the graph to publish as models/ssdyolo.onnx
(input [-1, 1]).
Same pictures, augmentation and row reading as tools/onepass.py; only the network and its losses differ.
The .tflite takes uint8 RGB and gives one uint8 tensor [1, 14, candidates]: centre x, centre y, width,
height (all 0..1 of the input) and ten digit scores, scale 1/255. Boxes are wheel sized (width along the
row), not the upright bounds of a tilted wheel. Writes only work/prepared/ssdyolo/, work/ssdyolo/ and
work/runs/<run name>/.
"""
import argparse, copy, io, json, math, os, sys, time
from multiprocessing import Pool
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PREP = "work/prepared/ssdyolo"
OUT = "work/ssdyolo"
STRIDES = (8, 16, 32)
MOST = 16
ONEPASS = (("onepass_s1", 416), ("onepass_640_s1", 640))   # run, trained size


# ---- the tflite container (no torch) ---------------------------------------
def interpreter(path, reference=False):
    import tensorflow as tf
    kw = {"num_threads": os.cpu_count()}
    if reference:
        kw = {"experimental_op_resolver_type": tf.lite.experimental.OpResolverType.BUILTIN_REF}
    it = tf.lite.Interpreter(model_path=path, **kw)
    it.allocate_tensors()
    return it


def invoke(it, image):
    """Outputs of one picture, dequantized."""
    it.set_tensor(it.get_input_details()[0]["index"], image[None])
    it.invoke()
    out = []
    for d in it.get_output_details():
        y = it.get_tensor(d["index"])
        if d["dtype"] != np.float32:
            y = (y.astype(np.float32) - d["quantization"][1]) * d["quantization"][0]
        out.append(y[0])
    return out


def live_bytes(it):
    """Largest sum of tensors alive at one step: a lower bound of the TensorFlow Lite Micro arena."""
    ops = [o for o in it._get_ops_details() if o["op_name"] != "DELEGATE"]
    size = {d["index"]: int(np.prod(d["shape"])) * np.dtype(d["dtype"]).itemsize for d in it.get_tensor_details()}
    born = {i: 0 for i in (d["index"] for d in it.get_input_details())}
    for n, o in enumerate(ops):
        for i in o["outputs"]:
            born[int(i)] = n
    dies = dict(born)
    for n, o in enumerate(ops):
        for i in o["inputs"]:
            if int(i) in born:
                dies[int(i)] = n
    for d in it.get_output_details():
        dies[d["index"]] = len(ops)
    return max(sum(size[i] for i in born if born[i] <= n <= dies[i]) for n in range(len(ops)))


def decoding(saved):
    """onnx2tf's model followed by Export's arithmetic: one [1, 14, n] tensor."""
    import tensorflow as tf
    model = tf.saved_model.load(saved)
    heads = model.signatures["serving_default"]
    (key, spec), = heads.structured_input_signature[1].items()
    size = int(spec.shape[1])

    @tf.function(input_signature=[tf.TensorSpec(spec.shape, tf.float32)])
    def detect(x):
        got = list(heads(**{key: x}).values())
        flat = lambda ch: [tf.reshape(v, [1, -1, ch]) for v in sorted(
            (v for v in got if v.shape[-1] == ch), key=lambda v: -v.shape[1])]      # finest level first
        t, cls = tf.concat(flat(4), 1), tf.concat(flat(10), 1)
        at, stride = [], []
        for s in STRIDES:
            c = (np.arange(size // s, dtype=np.float32) + 0.5) * s
            at.append(np.stack(np.meshgrid(c, c), -1).reshape(-1, 2))
            stride += [s] * len(c) ** 2
        at, stride = np.concatenate(at)[None] / size, np.array(stride, np.float32)[None, :, None] / size
        centre = tf.constant(at - 4 * stride) + t[..., :2] * tf.constant(8 * stride)
        wide = t[..., 2:] * t[..., 2:] * tf.constant(16 * stride)
        box = tf.minimum(tf.maximum(tf.concat([centre, wide], 2), 0.0), 1.0)
        return tf.transpose(tf.concat([box, cls], 2), [0, 2, 1])

    return model, detect.get_concrete_function()


def convert(name):
    os.environ["TF_ENABLE_XNNPACK"] = "0"
    import shutil
    import tensorflow as tf
    import onnx2tf
    import tflite_export                # noqa: F401  stops onnx2tf fetching its sample photos

    saved, path = f"{OUT}/{name}_saved", f"{OUT}/{name}_uint8.tflite"
    shutil.rmtree(saved, ignore_errors=True)
    onnx2tf.convert(input_onnx_file_path=f"{OUT}/{name}.onnx", output_folder_path=saved,
                    output_signaturedefs=True, not_use_onnxsim=True, non_verbose=True)
    calib = np.load(f"{OUT}/{name}_calib.npy")          # uint8 pictures
    model, detect = decoding(saved)
    c = tf.lite.TFLiteConverter.from_concrete_functions([detect], model)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = lambda: ([calib[i:i + 1].astype(np.float32) / 255] for i in range(len(calib)))
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    c.inference_input_type = c.inference_output_type = tf.uint8
    c.experimental_new_quantizer = True
    with open(path, "wb") as h:
        h.write(c.convert())
    c = tf.lite.TFLiteConverter.from_concrete_functions([detect], model)       # a float one, to check the graph
    exact = tf.lite.Interpreter(model_content=c.convert())
    exact.allocate_tensors()
    np.save(f"{OUT}/{name}_graph.npy", invoke(exact, calib[0].astype(np.float32) / 255))
    shutil.rmtree(saved)

    it = interpreter(path, reference=True)
    ops = [o["op_name"] for o in it._get_ops_details()]
    left = [d["name"] for d in it.get_tensor_details() if d["dtype"] == np.float32]
    assert not left, f"not full integer: {left[:5]}"
    i, outs = it.get_input_details()[0], it.get_output_details()
    fmt = lambda d: [d["shape"].tolist(), d["dtype"].__name__, float(d["quantization"][0]), int(d["quantization"][1])]
    res = {"file": path, "bytes": os.path.getsize(path), "input": fmt(i), "outputs": [fmt(d) for d in outs],
           "live_tensor_bytes": live_bytes(it), "ops": sorted(set(ops))}
    print("FORMAT", json.dumps(res), flush=True)
    # what tflite_detection asks of a yolov8 model (its __init__.py, _validate_yolo_output)
    s = outs[0]["shape"]
    assert len(outs) == 1 and len(s) == 3 and s[0] == 1 and s[1] == 14 and s[2] > s[1], f"not yolov8: {s}"
    assert i["dtype"] == np.uint8 and outs[0]["dtype"] == np.uint8
    with open(f"{OUT}/{name}_format.json", "w") as h:
        json.dump(res, h, indent=2)


def serve():
    """Run .tflite files for `test`, which holds the photos but has no TensorFlow. Ends on serve/stop."""
    d, nets = f"{OUT}/serve", {}
    os.makedirs(d, exist_ok=True)
    for f in ("stop", "ask.npz", "answer.npz"):
        if os.path.exists(f"{d}/{f}"):
            os.remove(f"{d}/{f}")
    print("serving", flush=True)
    while not os.path.exists(f"{d}/stop"):
        if not os.path.exists(f"{d}/ask.npz"):
            time.sleep(0.003)
            continue
        with np.load(f"{d}/ask.npz") as a:
            path, x = str(a["path"]), a["x"]
        os.remove(f"{d}/ask.npz")
        if path not in nets:
            nets[path] = interpreter(path)
        got = [invoke(nets[path], v) for v in x]
        np.savez(f"{d}/part.npz", *(np.stack(y) for y in zip(*got)))
        os.replace(f"{d}/part.npz", f"{d}/answer.npz")


def ask(path, x):
    """The outputs of `serve` for uint8 pictures (n, h, w, 3)."""
    d = f"{OUT}/serve"
    np.savez(f"{d}/q.npz", path=path, x=x)
    os.replace(f"{d}/q.npz", f"{d}/ask.npz")
    start = time.time()
    while not os.path.exists(f"{d}/answer.npz"):
        if time.time() - start > 300:
            raise SystemExit("no answer: is the serve container running?")
        time.sleep(0.003)
    with np.load(f"{d}/answer.npz") as a:
        out = [a[f"arr_{i}"] for i in range(len(a.files))]
    os.remove(f"{d}/answer.npz")
    return out


if __name__ == "__main__" and sys.argv[1:2] in (["convert"], ["serve"]):
    convert(sys.argv[2]) if sys.argv[1] == "convert" else serve()
    sys.exit()


import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from PIL import Image, ImageDraw
import onepass as o
import train as t
from model import Inverted, conv


# ---- data ------------------------------------------------------------------
# Kept in work/prepared/ssdyolo/, with onepass's selection (rows) and picture maker (one).
def prepare():
    if os.path.exists(f"{PREP}/index.npz"):
        print(f"{PREP} is already there", flush=True)
        return
    os.makedirs(PREP, exist_ok=True)
    todo = [r for name in o.PHOTOS + o.WINDOWS for r in o.rows(name)]
    wheels = np.zeros((len(todo), MOST, 5), np.float32)
    start, count, tilt, ignore = [0], [], [], []
    with Pool(6) as pool, open(f"{PREP}/photos.bin", "wb") as out:
        for n in range(0, len(todo), 500):                     # in parts: results must not pile up in memory
            for i, (x, w, a, q) in enumerate(pool.map(o.one, todo[n:n + 500], chunksize=8), n):
                out.write(x)
                start.append(start[-1] + len(x))
                wheels[i, :len(w)] = w
                count.append(len(w))
                tilt.append(a)
                ignore.append(q)
            print(min(n + 500, len(todo)), "of", len(todo), flush=True)
    np.savez(f"{PREP}/index.tmp.npz", start=start, count=count, tilt=tilt, wheels=wheels, ignore=ignore,
             held=np.array([t.held(r["group"]) for r, _ in todo]), window=np.array([w for _, w in todo]))
    os.replace(f"{PREP}/index.tmp.npz", f"{PREP}/index.npz")          # written last: marks "done"


class Stored:
    """The prepared pictures, with the fields onepass.Train reads."""

    def __init__(self):
        with np.load(f"{PREP}/index.npz") as i:
            for k in ("start", "count", "tilt", "wheels", "held", "ignore", "window"):
                setattr(self, k, i[k])
        self.bytes = None

    def photo(self, i):
        if self.bytes is None:
            self.bytes = np.memmap(f"{PREP}/photos.bin", np.uint8, "r")
        return Image.open(io.BytesIO(self.bytes[self.start[i]:self.start[i + 1]].tobytes())).convert("RGB")


# ---- model -----------------------------------------------------------------
class Detector(nn.Module):
    """onepass's backbone (one layer narrower), a path down and up the three coarse levels, and a box and a digit head on each."""

    def __init__(self):
        super().__init__()
        self.d1 = conv(3, 24, 3, 2)
        # no widening before the first halving: 96 channels at 208 x 208 alone took 8 MB of tensor memory
        self.d2 = nn.Sequential(Inverted(24, 32, 2, expand=1), Inverted(32, 32))
        self.d3 = nn.Sequential(Inverted(32, 56, 2), Inverted(56, 56), Inverted(56, 56))
        self.d4 = nn.Sequential(Inverted(56, 96, 2), Inverted(96, 96), Inverted(96, 96))
        self.d5 = nn.Sequential(Inverted(96, 128, 2), Inverted(128, 128))
        self.lat = nn.ModuleList(conv(c, 64, 1) for c in (56, 96, 128))
        dw = lambda: nn.Sequential(conv(64, 64, 3, 1, 64), conv(64, 64, 1))
        self.down = nn.ModuleList(dw() for _ in range(2))
        self.up = nn.ModuleList(dw() for _ in range(2))
        self.box = nn.ModuleList(nn.Sequential(dw(), nn.Conv2d(64, 4, 1)) for _ in STRIDES)
        self.cls = nn.ModuleList(nn.Sequential(dw(), dw(), nn.Conv2d(64, 10, 1)) for _ in STRIDES)
        for head in self.cls:
            nn.init.constant_(head[-1].bias, -4.6)
        for head in self.box:
            nn.init.normal_(head[-1].weight, std=0.01)
            nn.init.zeros_(head[-1].bias)

    def heads(self, x):
        """x in [0, 1] -> per level: box values 0..1 (b, 4, h, w) and digit logits (b, 10, h, w)."""
        x = self.d3(self.d2(self.d1(x * 2 - 1)))
        c4 = self.d4(x)
        c5 = self.d5(c4)
        p3, p4, p5 = (lat(c) for lat, c in zip(self.lat, (x, c4, c5)))
        p4 = self.down[0](p4 + F.interpolate(p5, scale_factor=2.0, mode="nearest"))
        p3 = self.down[1](p3 + F.interpolate(p4, scale_factor=2.0, mode="nearest"))
        p4 = self.up[0](p4 + F.max_pool2d(p3, 2))
        p5 = self.up[1](p5 + F.max_pool2d(p4, 2))
        return [(box(p).sigmoid(), cls(p)) for p, box, cls in zip((p3, p4, p5), self.box, self.cls)]

    def forward(self, x):
        """x in [0, 1] -> digit logits (b, n, 10) and boxes (b, n, 4) as cx, cy, w, h in input pixels."""
        raw, logits = zip(*self.heads(x))
        t = torch.cat([v.permute(0, 2, 3, 1).flatten(1, 2) for v in raw], 1)
        logits = torch.cat([v.permute(0, 2, 3, 1).flatten(1, 2) for v in logits], 1)
        at, stride = anchors(int(x.shape[-1]), x.device)
        stride = stride[None, :, None]
        centre = at[None] + (t[..., :2] * 8 - 4) * stride              # up to four cells from the cell's centre
        size = t[..., 2:] * t[..., 2:] * (16 * stride)                 # up to sixteen cells; starts at four
        return logits, torch.cat([centre, size], 2)


class Heads(nn.Module):
    """What goes through ONNX: onnx2tf turns 4D tensors round correctly, but not the flat ones after them."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return tuple(v if i == 0 else v.sigmoid() for level in self.model.heads(x) for i, v in enumerate(level))


class Export(nn.Module):
    """The single YOLOv8 tensor (b, 14, n), everything 0..1. `convert` builds the same in TensorFlow."""

    def __init__(self, model, size):
        super().__init__()
        self.model, self.size = model, size

    def forward(self, x):
        logits, boxes = self.model(x)
        return torch.cat([(boxes * (1 / self.size)).clamp(0, 1), logits.sigmoid()], 2).transpose(1, 2)


class Signed(nn.Module):
    """The published ONNX file: Export with input in [-1, 1]."""

    def __init__(self, model, size):
        super().__init__()
        self.decoded = Export(model, size)

    def forward(self, x):
        return self.decoded((x + 1) * 0.5)


def anchors(size, device):
    """(n, 2) centres in input pixels and (n,) strides, in the model's order."""
    at, st = [], []
    for s in STRIDES:
        c = (torch.arange(size // s, device=device, dtype=torch.float32) + 0.5) * s
        at.append(torch.stack([c.repeat(len(c)), c.repeat_interleave(len(c))], 1))
        st.append(torch.full((len(c) ** 2,), float(s), device=device))
    return torch.cat(at), torch.cat(st)


# ---- targets and losses ----------------------------------------------------
def targets(wheels, ignore=None):
    """(MOST, 6) wheels and (n,) candidates that are judged. Takes the place of onepass.targets."""
    m = o.S // STRIDES[0]
    care = np.ones((m, m), np.float32)
    if ignore is not None:
        seen = Image.new("L", (m, m), 1)
        ImageDraw.Draw(seen).polygon([tuple(v) for v in (ignore / STRIDES[0]).tolist()], fill=0)
        care = np.array(seen, np.float32)
        for cx, cy, w, h, _, _ in wheels:
            x0, y0, x1, y1 = (int(round(v / STRIDES[0]))
                              for v in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
            care[max(y0, 0):max(y1 + 1, 0), max(x0, 0):max(x1 + 1, 0)] = 1
    yy, xx = (np.mgrid[0:m, 0:m].astype(np.float32) + 0.5) * STRIDES[0]
    gt = np.zeros((MOST, 6), np.float32)
    n = 0
    for cx, cy, w, h, digit, whole in wheels:
        if digit < 0 or not whole:                              # a wheel with no digit, or cut by the edge
            care[(xx - cx) ** 2 + (yy - cy) ** 2 <= (max(w, h) / 2) ** 2] = 0
            continue
        gt[n] = cx, cy, w, h, digit, 1
        n += 1
    return gt, np.concatenate([care.ravel(), care[1::2, 1::2].ravel(), care[2::4, 2::4].ravel()])


def corners(b):
    return torch.cat([b[..., :2] - b[..., 2:4] / 2, b[..., :2] + b[..., 2:4] / 2], -1)


def ciou(a, b):
    """(overlap, overlap less the centre and shape penalties) of matching boxes given as cx, cy, w, h."""
    p, q = corners(a), corners(b)
    inter = (torch.minimum(p[..., 2:], q[..., 2:]) - torch.maximum(p[..., :2], q[..., :2])).clamp_min(0).prod(-1)
    iou = inter / (a[..., 2:4].prod(-1) + b[..., 2:4].prod(-1) - inter + 1e-7)
    hull = torch.maximum(p[..., 2:], q[..., 2:]) - torch.minimum(p[..., :2], q[..., :2])
    far = ((a[..., :2] - b[..., :2]) ** 2).sum(-1) / ((hull ** 2).sum(-1) + 1e-7)
    v = (4 / math.pi ** 2) * (torch.atan(a[..., 2] / (a[..., 3] + 1e-7)) - torch.atan(b[..., 2] / (b[..., 3] + 1e-7))) ** 2
    with torch.no_grad():
        alpha = v / (1 - iou + v + 1e-7)
    return iou, iou - far - alpha * v


@torch.no_grad()
def assign(logits, boxes, gt, at, top=10):
    """Task-aligned assignment (TOOD, arXiv 2108.07755): each wheel takes the candidates inside it that
    already score and overlap best. Returns digit targets (b, n, 10), box targets (b, n, 4), positives (b, n)."""
    b, m, n = len(gt), gt.shape[1], len(at)
    valid = gt[..., 5] > 0
    box = gt[..., :4]
    away = (at[None, None] - box[:, :, None, :2]).abs()
    within = (away < box[:, :, None, 2:4] / 2).all(-1)
    nearest = F.one_hot((away ** 2).sum(-1).argmin(-1), n).bool()      # a tiny wheel may hold no centre
    within = (within | nearest) & valid[..., None]
    digit = gt[..., 4].long()
    score = logits.sigmoid().transpose(1, 2).gather(1, digit[..., None].expand(-1, -1, n))
    iou = ciou(box[:, :, None].expand(-1, -1, n, -1), boxes[:, None].expand(-1, m, -1, -1))[0]
    metric = score.sqrt() * iou ** 6
    pick = (metric + 1e-20 * within).masked_fill(~within, -1).topk(top, -1).indices
    taken = torch.zeros_like(within).scatter_(-1, pick, True) & within
    owner = torch.where(taken, iou + 1e-9, torch.zeros_like(iou)).argmax(1)       # (b, n): one wheel each
    pos = taken.any(1)
    taken = taken & F.one_hot(owner, m).bool().transpose(1, 2)
    metric = metric * taken
    share = metric / (metric.amax(-1, keepdim=True) + 1e-20) * (iou * taken).amax(-1, keepdim=True)
    share = share.amax(1)                                                          # (b, n)
    share = torch.where(pos, share.clamp_min(0.02), share)
    cls = F.one_hot(digit.gather(1, owner), 10).float() * (share * pos)[..., None]
    return cls, box.gather(1, owner[..., None].expand(-1, -1, 4)), pos


def losses(logits, boxes, gt, care, at):
    cls, want, pos = assign(logits, boxes, gt, at)
    total = cls.sum().clamp_min(1)
    judged = torch.maximum(care, pos.float())
    found = (F.binary_cross_entropy_with_logits(logits, cls, reduction="none").sum(-1)
             * judged).sum() / total
    weight = cls.sum(-1)
    near = ((1 - ciou(boxes, want)[1]) * weight)[pos].sum() / total
    return found, near


# ---- reading ---------------------------------------------------------------
def candidates(out, low, size):
    """(n, 6) [x, y, w, h, digit, score] in input pixels from a (14, n) output, as the firmware selects
    them (suppression within a digit at IoU 0.5), then one wheel per place, as onepass keeps them."""
    score, digit = out[4:].max(0), out[4:].argmax(0)
    keep = np.flatnonzero(score >= low)
    keep = keep[np.argsort(-score[keep], kind="stable")]
    kept = []
    for k in keep:
        x, y, w, h = out[:4, k] * size
        same = False
        for g in kept:
            iw = min(x + w / 2, g[0] + g[2] / 2) - max(x - w / 2, g[0] - g[2] / 2)
            ih = min(y + h / 2, g[1] + g[3] / 2) - max(y - h / 2, g[1] - g[3] / 2)
            inter = max(iw, 0) * max(ih, 0)
            if g[4] == digit[k] and inter > 0.5 * (w * h + g[2] * g[3] - inter):
                same = True
                break
        if not same:
            kept.append([x, y, w, h, digit[k], score[k]])
        if len(kept) == 60:
            break
    out = []
    for g in kept:
        if all(math.hypot(g[0] - p[0], g[1] - p[1]) > 0.6 * min(g[2], p[2]) for p in out):
            out.append(g)
    return np.array(out, float).reshape(-1, 6)


def square(im, size, stretch):
    """The network's picture and the (x, y) factors back to the photo. stretch: as tflite_image feeds a
    whole frame (nearest neighbour, both sides to the input); else padded grey, as onepass does."""
    if stretch:
        return (np.array(im.resize((size, size), Image.NEAREST)),
                np.array([im.width / size, im.height / size]))
    k = size / max(im.size)
    small = im.resize((max(round(im.width * k), 1), max(round(im.height * k), 1)), Image.BILINEAR)
    sq = Image.new("RGB", (size, size), (127, 127, 127))
    sq.paste(small, (0, 0))
    return np.array(sq), np.array([1 / k, 1 / k])


class Floats:
    """The torch model: uint8 pictures in, (n, 14, candidates) out."""

    def __init__(self, model, size, device):
        self.net, self.device = Export(model, size).eval(), device

    @torch.no_grad()
    def __call__(self, x, size):
        self.net.size = size
        t = torch.from_numpy(x).permute(0, 3, 1, 2).to(self.device).float() / 255
        return self.net(t).float().cpu().numpy()


def looks(net, ims, size, low_list, stretch=False, second=416):
    """For each threshold, (text of one look, text with a second look close up) of every photo."""
    first = [square(im, size, stretch) for im in ims]
    outs = [net(x[None], size)[0] for x, _ in first]
    res = {}
    for low in low_list:
        texts, crops, where = [], [], []
        for n, (out, (_, back), im) in enumerate(zip(outs, first, ims)):
            row = o.row_of(candidates(out, low, size))
            row[:, :2] *= back
            row[:, 2:4] *= back
            texts.append([o.text_of(row), o.text_of(row)])
            if len(row):
                lo, hi = (row[:, :2] - row[:, 2:4] / 2).min(0), (row[:, :2] + row[:, 2:4] / 2).max(0)
                side = max(float((hi - lo).max()) * 1.6, 32)
                cx, cy = (lo + hi) / 2
                a, b = int(cx - side / 2), int(cy - side / 2)
                crops.append(square(im.crop((a, b, a + int(side), b + int(side))), second, False)[0])
                where.append(n)
        for n, x in zip(where, crops):
            got = o.text_of(o.row_of(candidates(net(x[None], second)[0], low, second)))
            if got:
                texts[n][1] = got
        res[low] = texts
    return res


def held_score(model, stored, keep, size, device, low=0.25):
    """Held-out photos whose row of digits is exactly the labelled one (one look), as onepass.held_score."""
    net, good = Floats(model, size, device), 0
    for i in keep:
        w = stored.wheels[i, :stored.count[i]]
        a = stored.tilt[i]
        w = w[np.argsort(w[:, :2] @ (math.cos(a), math.sin(a)))]
        im = stored.photo(i)
        if abs(a) > math.pi / 4:
            im = im.rotate(round(math.degrees(a) / 90) * 90, expand=True)
        got = o.text_of(o.row_of(candidates(net(square(im, size, False)[0][None], size)[0], low, size)))
        good += len(got) == len(w) and all(v < 0 or got[n] == str(int(v)) for n, v in enumerate(w[:, 4]))
    return good / max(len(keep), 1)


# ---- training --------------------------------------------------------------
def held_photos(stored, most=500):
    held = np.flatnonzero(stored.held)
    check = held[~stored.window[held]]
    check = check[[not stored.ignore[i].any() for i in check]]
    return check[::max(len(check) // most, 1)]


def train(name, epochs, batch, workers, seed, size, draws, device):
    out = f"work/runs/{name}"
    if os.path.exists(f"{out}/last.pt"):
        raise SystemExit(f"{out} already holds a model")
    os.makedirs(out, exist_ok=True)
    kept = f"{out}/settings.json"
    if os.path.exists(kept) and json.load(open(kept))["size"] != size:
        raise SystemExit(f"{kept}: this run was started at another size")
    with open(kept, "w") as h:
        json.dump({"size": size}, h)
    torch.manual_seed(seed)
    o.input_size(size)
    o.targets = targets                        # onepass's augmentation, these targets
    stored = Stored()
    keep, held = np.flatnonzero(~stored.held), np.flatnonzero(stored.held)
    check = held_photos(stored)
    model = Detector().to(device)
    ema = copy.deepcopy(model).eval()
    print(f"parameters {sum(q.numel() for q in model.parameters()):,}  train {len(keep)}  held {len(held)}", flush=True)
    windows = stored.window[keep]
    weights = np.where(windows, 0.3 / max(windows.sum(), 1), 0.7 / max((~windows).sum(), 1))
    sampler = WeightedRandomSampler(torch.from_numpy(weights), min(len(keep), draws), replacement=True)
    loader = DataLoader(o.Train(stored, keep), batch, sampler=sampler, num_workers=workers, pin_memory=True,
                        persistent_workers=workers > 0, drop_last=True)
    decay = [q for q in model.parameters() if q.ndim > 1]
    plain = [q for q in model.parameters() if q.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": plain, "weight_decay": 0.0}], 3e-3)
    steps = epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler(device)
    at = anchors(size, device)[0]
    first, done, state = 0, 0, f"{out}/state.pt"
    if os.path.exists(state):
        old = torch.load(state, map_location=device, weights_only=False)
        for part, key in ((model, "model"), (ema, "ema"), (opt, "opt"), (sched, "sched"), (scaler, "scaler")):
            part.load_state_dict(old[key])
        first, done = old["epoch"], old["epoch"] * len(loader)
        torch.manual_seed(seed + 1000 * first)
    for epoch in range(first, epochs):
        model.train()
        start, sums = time.time(), np.zeros(2)
        for x, gt, care in loader:
            x = o.colours(x.to(device, non_blocking=True))
            gt, care = gt.to(device, non_blocking=True), care.to(device, non_blocking=True)
            with torch.autocast(device):
                logits, boxes = model(x)
            found, near = losses(logits.float(), boxes.float(), gt, care, at)
            opt.zero_grad(set_to_none=True)
            scaler.scale(found + 4 * near).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            done += 1
            with torch.no_grad():                               # a running average of the weights
                k = min(0.998, done / (done + 100))
                for a, b in zip(ema.state_dict().values(), model.state_dict().values()):
                    a.lerp_(b, 1 - k) if a.is_floating_point() else a.copy_(b)
            sums += found.item(), near.item()
        line = {"epoch": epoch + 1, "digit_loss": round(sums[0] / len(loader), 4),
                "box_loss": round(sums[1] / len(loader), 4)}
        if (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            line["held_exact"] = round(held_score(ema, stored, check, size, device), 4)
        line["seconds"] = round(time.time() - start)
        print(json.dumps(line), flush=True)
        with open(f"{out}/log.jsonl", "a") as h:
            h.write(json.dumps(line) + "\n")
        torch.save({"epoch": epoch + 1, "model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict()}, state + ".tmp")
        os.replace(state + ".tmp", state)
    torch.save(ema.state_dict(), f"{out}/last.pt")
    os.remove(state)


# ---- export ----------------------------------------------------------------
def load(name, device):
    model = Detector().to(device).eval()
    model.load_state_dict(torch.load(f"work/runs/{name}/last.pt", map_location=device, weights_only=True))
    return model, json.load(open(f"work/runs/{name}/settings.json"))["size"]


def cost(model, size):
    """Parameters and multiply-accumulates of one picture."""
    total, hooks = [0], []

    def count(m, _, y):
        total[0] += y.shape[2] * y.shape[3] * m.weight.numel()

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(count))
    with torch.no_grad():
        model(torch.zeros(1, 3, size, size))
    for h in hooks:
        h.remove()
    return {"parameters": sum(q.numel() for q in model.parameters()), "macs": total[0]}


def export(name, pictures=500):
    """The ONNX file and the pictures that set the integer ranges: held-out photos, whole and close up."""
    model, size = load(name, "cpu")
    os.makedirs(OUT, exist_ok=True)
    print("COST", json.dumps(cost(model, size)), flush=True)
    torch.onnx.export(Heads(model).eval(), torch.zeros(1, 3, size, size), f"{OUT}/{name}.onnx", input_names=["image"],
                      output_names=[f"{v}{s}" for s in STRIDES for v in ("box", "cls")], opset_version=18,
                      dynamo=False)
    torch.onnx.export(Signed(model, size).eval(), torch.zeros(1, 3, size, size), f"{OUT}/{name}_signed.onnx",
                      input_names=["image"], output_names=["detections"], opset_version=18, dynamo=False)
    stored = Stored()
    rng = np.random.default_rng(0)
    calib = []
    for n, i in enumerate(rng.permutation(np.flatnonzero(stored.held))[:pictures]):
        im = stored.photo(i)
        w = stored.wheels[i, :stored.count[i]]
        if n % 2 and not stored.window[i]:                       # close up, as a second look is
            lo, hi = (w[:, :2] - w[:, 2:4] / 2).min(0), (w[:, :2] + w[:, 2:4] / 2).max(0)
            side = float((hi - lo).max()) * 1.6
            cx, cy = (lo + hi) / 2
            a, b = int(cx - side / 2), int(cy - side / 2)
            im = im.crop((a, b, a + int(side), b + int(side)))
        calib.append(square(im, size, n % 4 == 0)[0])
    calib[0][0, 0], calib[0][0, 1] = 0, 255                      # the input range is exactly 0..1
    np.save(f"{OUT}/{name}_calib.npy", np.stack(calib))


# ---- test ------------------------------------------------------------------
def unseen_names():
    """Kaggle photos neither detector nor reader trained on (work/onepass/unseen_test.py)."""
    import prepare as p
    names = set()
    for r in p.records("kaggle_toloka"):
        key = r["group"] if r["group"].startswith("kaggle") else f"kaggle {r['group']}"
        if not p.usable(r) or t.held(key):
            names.add(r["image"].split("/")[-1])
    return names


class LiteFinder:
    """finder_box's model, run from a .tflite by `serve`."""

    def __init__(self, path, ends, device):
        self.path, self.ends, self.device = path, ends, device

    def __call__(self, x):
        pixels = (x * 255).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
        out = [torch.from_numpy(y).permute(0, 3, 1, 2).to(self.device) for y in ask(self.path, pixels)]
        return sorted(out, key=lambda y: y.shape[1])            # mask first, then the box values


def test(name, lows, onepass_runs, device):
    import finder as f, finder_box as b, prepare as p
    from model import MeterNet
    from reading import right
    lite = f"{OUT}/{name}_uint8.tflite"
    model, size = load(name, device)
    floats = Floats(model, size, device)

    def uint8(x, _):
        return ask(lite, x)[0]

    unseen = unseen_names()
    photos = [(n, im, v) for final in (False, True) for n, im, _, v in b.kaggle(final)]
    tune = [n for n, _, _, _ in b.kaggle(False)]
    sets = {"kaggle_1046": [i for i, ph in enumerate(photos) if ph[0] in set(tune)],
            "unseen_145": [i for i, ph in enumerate(photos) if ph[0] in unseen]}
    ims, values = [ph[1] for ph in photos], [ph[2] for ph in photos]
    res = {k: {"photos": len(v)} for k, v in sets.items()}

    def score(key, texts):
        for k, v in sets.items():
            res[k][key] = round(float(np.mean([right(texts[i], values[i]) for i in v])), 4)
        print(key, {k: res[k][key] for k in sets}, flush=True)

    for kind, net, first in (("float", floats, (size, 640, 1024)), ("uint8", uint8, (size,))):
        for s in first:
            for low, texts in looks(net, ims, s, lows, second=size).items():
                score(f"{name}_{kind}_one_{s}_{low}", [a for a, _ in texts])
                score(f"{name}_{kind}_two_{s}_{low}", [b_ for _, b_ in texts])
        for low, texts in looks(net, ims, size, lows, stretch=True, second=size).items():
            score(f"{name}_{kind}_one_{size}stretched_{low}", [a for a, _ in texts])

    for run, trained in onepass_runs:
        if not os.path.exists(f"work/runs/{run}/last.pt"):
            continue
        o.input_size(trained)
        m = o.Detector().to(device).eval()
        m.load_state_dict(torch.load(f"work/runs/{run}/last.pt", map_location=device, weights_only=True))
        for first in (trained, 1024):
            for low in (0.15, 0.25):
                got = [o.read(m, im, device, low, True, first) for im in ims]
                score(f"{run}_float_one_{first}_{low}", [a for a, _ in got])
                score(f"{run}_float_two_{first}_{low}", [a for _, a in got])

    # the current chain: finder, then reader
    cuts = {}
    state = torch.load("models/finder.pt", map_location="cpu")
    finders = {"float_models": b.load("models/finder.pt", device),
               "uint8_models": LiteFinder("models/finder_uint8.tflite", state["box.3.weight"].shape[0] == 8, device)}
    for run in ("finder_clean_s2", "finder_data_s2"):             # data_s2: on data/ only, as this detector is
        if os.path.exists(f"work/runs/{run}/last.pt"):
            key = "float_" + run.removeprefix("finder_")
            finders[key] = b.load(f"work/runs/{run}/last.pt", device)
    for key, net in finders.items():
        got = []
        with torch.no_grad():
            for im in ims:
                rect = b.find(net, im, device)
                got.append(np.array(f.cut(im, rect)) if rect else np.zeros((p.H, p.W, 3), np.uint8))
        cuts[key] = got

    def reader(run):
        m = MeterNet("attention", 1.0).to(device).eval()
        m.load_state_dict(torch.load(f"work/runs/{run}/last.pt", weights_only=False, map_location=device)["model"])
        return m

    for run in ("attention_clean_s1", "attention_dmw_s1"):
        if not os.path.exists(f"work/runs/{run}/last.pt"):
            continue
        for key in [k for k in cuts if k.startswith("float")]:
            score(f"chain_{key}_{run}", [a for a, _ in f.read(reader(run), cuts[key], device)])
    out = []                                                     # the firmware files: finder and reader uint8
    with torch.no_grad():
        for i in range(0, len(ims), 256):
            x = torch.from_numpy(np.stack(cuts["uint8_models"][i:i + 256])).permute(0, 3, 1, 2)
            pixels = (t.augment(x.to(device), False) * 255).round().clamp(0, 255).byte()
            prob = torch.from_numpy(ask("models/reader_uint8.tflite", pixels.permute(0, 2, 3, 1).cpu().numpy())[0])
            out += [t.nearest(q) for q in t.wheels(prob)]
    score("chain_uint8_models", out)
    open(f"{OUT}/serve/stop", "w").close()
    with open(f"{OUT}/{name}_results.json", "w") as h:
        json.dump(res, h, indent=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("prepare", "train", "export", "convert", "serve", "test"))
    ap.add_argument("run", nargs="?")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=416, help="network input, a multiple of 32 (train)")
    ap.add_argument("--draws", type=int, default=24000, help="pictures per epoch (train)")
    ap.add_argument("--lows", type=float, nargs="+", default=[0.15, 0.25, 0.4], help="score thresholds (test)")
    ap.add_argument("--onepass", nargs="+", default=[f"{r}:{s}" for r, s in ONEPASS],
                    help="onepass runs to compare, as name:size (test)")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.what == "prepare":
        return prepare()
    if not a.run:
        ap.error("give a run name")
    if a.what == "train":
        train(a.run, a.epochs, a.batch, a.workers, a.seed, a.size, a.draws, device)
    elif a.what == "export":
        export(a.run)
    else:
        test(a.run, a.lows, [(r, int(s)) for r, s in (v.split(":") for v in a.onepass)], device)


if __name__ == "__main__":
    main()
