"""Photo to reading: find the counter, turn it the right way up, read all its wheels.

    docker compose run --rm meternet python tools/read.py work/photos
    docker compose run --rm -v C:/my/photos:/photos:ro meternet python tools/read.py /photos

Takes photos and folders of photos (paths as the container sees them). Prints one line per photo:
the digits, black wheels then red ones, with no decimal point. --cuts <folder> also saves the strip
that was read, to see what the reader was given.

"check" after the digits: the reader was unsure of a wheel, so look at the photo. It catches many wrong
readings, not all of them: a line without it can still be wrong.
"""
import argparse, os, sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from PIL import Image, ImageOps

import finder as f, finder_box as fb, train as t, updown
from model import MeterNet
from reading import decode, nearest



def trained(run, published):
    """Your own training run if there is one, else the published weights in models/."""
    own = f"work/runs/{run}/last.pt"
    return own if os.path.exists(own) else f"models/{published}.pt"


FINDER = trained("finder_clean_s2", "finder")          # picked on the tuning photos (work/final/dev.json)
READER = trained("attention_clean_s1", "reader")       # the best of the three there
UPDOWN = trained("updown", "updown")
SURE = 0.7                                          # below this a reading is flagged (work/confidence/)
KINDS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


class MeterReader:
    def __init__(self, finder=FINDER, reader=READER, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.finder = fb.load(finder, self.device)
        self.updown = updown.load(self.device, UPDOWN)
        self.reader = MeterNet("attention", 1.0).to(self.device).eval()
        self.reader.load_state_dict(torch.load(reader, weights_only=False, map_location=self.device)["model"])

    def read(self, im, rule=decode):
        """(digits, confidence, strip read) for an RGB picture, or (None, 0.0, None) if no counter is found.

        rule: reading.decode rounds a part-way last wheel down, as the meters do; reading.nearest
        takes the closest digit, which is how the Kaggle values are written."""
        rect = fb.find(self.finder, im, self.device)
        if rect is None:
            return None, 0.0, None
        if not self.finder.ends:                            # a finder trained with --ends already knows
            rect = updown.upright(self.updown, im, rect, self.device)
        strip = np.array(f.cut(im, rect))                   # a copy torch may write to
        with torch.no_grad():
            x = t.augment(torch.from_numpy(strip)[None].permute(0, 3, 1, 2).to(self.device), False)
            prob = self.reader(x).float().softmax(-1)
        pos = t.wheels(prob)[0]
        return rule(pos), confidence(prob[0], len(pos)), strip


def confidence(prob, n):
    """Lowest, over the n wheels read, of the chance that the wheel stands within half a digit of where it
    was read; and of "no wheel" in the slot after the last one. prob: (slots, classes)."""
    blank = prob.shape[-1] - 1
    if blank == 100:                                          # positions: within half a digit of the best
        top = prob[:n, :100].argmax(-1)
        far = (torch.arange(100, device=prob.device) - top[:, None]) % 100
        near = (prob[:n, :100] * ((far <= 5) | (far >= 95))).sum(-1).tolist()
    else:
        near = prob[:n, :blank].amax(-1).tolist()
    return min(near + prob[n:n + 1, blank].tolist())


def photos(paths):
    for path in paths:
        if os.path.isdir(path):
            yield from sorted(os.path.join(path, n) for n in os.listdir(path) if n.lower().endswith(KINDS))
        else:
            yield path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="+", help="photos or folders of photos")
    ap.add_argument("--finder", default=FINDER)
    ap.add_argument("--reader", default=READER)
    ap.add_argument("--nearest", action="store_true", help="round a part-way last wheel to the closest digit")
    ap.add_argument("--cuts", help="folder under work/ to save the strips read")
    a = ap.parse_args()
    files = list(photos(a.photos))
    if not files:
        raise SystemExit("no photos there")
    model = MeterReader(a.finder, a.reader)
    if a.cuts:
        os.makedirs(a.cuts, exist_ok=True)
    failed = 0
    for path in files:
        try:
            im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        except OSError as e:
            print(f"{path}\tcannot open: {e}", flush=True)
            failed += 1
            continue
        digits, sure, strip = model.read(im, nearest if a.nearest else decode)
        mark = "\tcheck" if digits and sure < SURE else ""
        print(f"{path}\t{'no counter found' if digits is None else digits or 'no wheels read'}{mark}", flush=True)
        if a.cuts and strip is not None:
            Image.fromarray(strip).save(os.path.join(a.cuts, os.path.splitext(os.path.basename(path))[0] + ".png"))
    sys.exit(1 if failed == len(files) else 0)


if __name__ == "__main__":
    main()
