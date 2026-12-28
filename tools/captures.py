"""Shared loading for the device captures: EXIF metadata and wheel crops."""
import json, os, re
import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data", "train", "real_integra_data_collector")
NAME = re.compile(r"collect_(\d+)_(\d+)_([\d.]+)\.jpg$")


def list_captures():
    """All full-window captures, sorted by meter then time."""
    out = []
    for batch in sorted(d for d in os.listdir(ROOT) if d.startswith("uploads_")):
        for meter in ("coldwater", "hotwater"):
            folder = os.path.join(ROOT, batch, meter)
            if not os.path.isdir(folder):
                continue
            for n in os.listdir(folder):
                m = NAME.match(n)
                if m:
                    out.append((meter, int(m[1]), os.path.join(folder, n), m[2], float(m[3])))
    out.sort(key=lambda r: (r[0], r[1], r[2]))
    return out


def load(path):
    """Return (level window image, metadata) from one capture."""
    im = Image.open(path)
    raw = im.getexif().get_ifd(0x8769)[37510]
    text = raw.decode("latin1") if isinstance(raw, bytes) else str(raw)
    meta = json.loads(text[text.index("{"):text.rindex("}") + 1])
    im = im.convert("RGB")
    if im.height > im.width:  # stored with digits stacked, no orientation tag
        im = im.rotate(90, expand=True)
    return im, meta


def crops(im, meta, dx=0):
    """Wheel crops as float32 (n, 3, 32, 20) in [0, 255]; dx shifts the boxes sideways."""
    out = []
    for d in meta["digits"]:
        x, y, w, h = d["box"]
        c = im.crop((x + dx, y, x + dx + w, y + h)).resize((20, 32), Image.BILINEAR)
        out.append(np.asarray(c, np.float32).transpose(2, 0, 1))
    return np.stack(out)
