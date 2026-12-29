"""Read 5 random leak-free Kaggle photos and draw one sheet: photo, strip the reader saw, reading, truth."""
import csv, random, sys

sys.dont_write_bytecode = True
sys.path.insert(0, "tools")
from PIL import Image, ImageDraw, ImageFont, ImageOps

from read import MeterReader, SURE
from reading import nearest

ROOT = "data/train/kaggle_toloka"
clean = [n.strip() for n in open("tools/kaggle_clean.txt") if n.strip() and not n.startswith("#")]
values = {r["photo_name"]: r["value"] for r in csv.DictReader(open(f"{ROOT}/data.csv"))}
names = random.Random(2026).sample(sorted(n for n in clean if n in values), 5)

model = MeterReader()
font = ImageFont.load_default(size=30)
sheet = Image.new("RGB", (1200, 5 * 420), "white")
draw = ImageDraw.Draw(sheet)
for i, name in enumerate(names):
    im = ImageOps.exif_transpose(Image.open(f"{ROOT}/images/{name}")).convert("RGB")
    digits, sure, strip = model.read(im, nearest)
    whole, _, dec = values[name].partition(".")
    truth = whole.zfill(5) + dec[:3]              # 5 black wheels, then the decimals the value gives
    ok = digits is not None and digits[:len(truth)] == truth      # extra wheels are ignored, as in scoring
    y = i * 420
    thumb = ImageOps.contain(im, (400, 400))
    sheet.paste(thumb, (10, y + 10))
    if strip is not None:
        sheet.paste(ImageOps.contain(Image.fromarray(strip), (740, 160)), (440, y + 40))
    draw.text((440, y + 225), f"model:  {digits}", fill="black", font=font)
    draw.text((440, y + 270), f"truth:  {truth}", fill="black", font=font)
    verdict = "RIGHT" if ok else "WRONG"
    flag = "  (flagged 'check')" if sure < SURE else ""
    draw.text((440, y + 325), f"{verdict}   confidence {sure:.2f}{flag}", fill="green" if ok else "red", font=font)
    draw.line((0, y + 419, 1200, y + 419), fill="gray")
    print(name, "model", digits, "truth", truth, verdict, f"{sure:.2f}")
import os
os.makedirs("work/demo", exist_ok=True)
sheet.save("work/demo/samples.png")
