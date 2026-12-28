# One label format for all datasets

## Files

One `labels.jsonl` in each dataset folder, `data/train/<set>/labels.jsonl`: one line per picture. The
original files stay as they are; `tools/unify.py` writes these from them, and can be run again:

```
python tools/unify.py [set ...]
```

Run it on the host (Docker mounts `data/` read-only); it needs NumPy, Pillow and ONNX Runtime. It draws a
picture sheet per set in `work/unify/`. `tools/prepare.py` cuts the training and test windows from these
files, and `tools/finder.py` takes its boxes from them.

```json
{"image": "train/abc.jpg", "size": [640, 640], "turn": 0, "kind": "photo",
 "counter": {"quad": [[101, 210], [480, 232], [477, 290], [98, 268]], "from": "derived", "direction": "model"},
 "wheels": 8,
 "digits": [
   {"quad": [[104, 214], [148, 217], [145, 268], [101, 265]], "value": 0, "from": "given"},
   {"quad": null, "value": 7, "position": 68, "from": "model"}
 ],
 "group": "abc"}
```

| field | meaning |
|---|---|
| `kind` | `photo` (whole meter or close to it) or `window` (the picture is the counter) |
| `counter` | the global box: four corners of the counter window, top-left, top-right, bottom-right, bottom-left **as read** |
| `direction` | how the reading direction is known: `given`, `model` (the digit model's reading matches the labels this way up and not the other), `colour` (red wheels last), `checked` (by eye, `tools/direction_fixes.csv`), `assumed` (left to right), `unknown` |
| `tight` | `false` where the only counter box is upright round a tilted counter |
| `turn` | degrees clockwise to turn the **stored** pixels before any coordinate applies (EXIF tags are not used otherwise) |
| `doubt` | a reason to distrust the values, such as `red wheels come first` (labelled upside down) |
| `exclude` | a reason not to train on the picture (LCD display, boxes that do not fit it) |
| `wheels` | how many wheels the counter has, or `null` if unknown |
| `digits` | one entry per wheel, in reading order |
| `value` | 0-9, or `null` |
| `position` | optional, 0-99 in tenths of a digit, where the source has it; `value` follows from it by the .7 rule |
| `from` | `given` (by the dataset), `derived` (computed from other fields), `model` (predicted), `checked` (by eye) |
| `group` | pictures that must stay on the same side of the split (copies of one photo, one day of badger-55) |

- Coordinates are pixels of the stored picture, turned by `turn`. `size` is the size after turning.
- Corners, not upright boxes: the order of the four corners says how the counter is tilted and which way it
  reads, so tilted and vertical counters can be used.
- `wheels` replaces today's guess about which empty slots mean "no wheel" and which mean "not labelled".
- A missing value is `null`, never a guess. A computed value is marked `derived` or `model`, and never
  overwrites a `given` or `checked` one.
- The split is not stored: `train.held` decides it from `group`.

Single-wheel sets (`digit_recognizer`, the badger-55 crops) are not converted: a picture and its digit is
all there is, and `labels_10.txt` already says it.

## What each set gives today

| set | counter | wheel boxes | values |
|---|---|---|---|
| Roboflow sets | from the wheel boxes (`water-meter-detection` also has its own) | given | given |
| `lquintero07` | given | black wheels only | black wheels only |
| own captures | from the wheel boxes | given (device) | by the teacher models |
| Kaggle | given (outline) | **missing** | part of the reading |
| SCUT-WMN | the picture | from `regions.json` or equal parts | given |
| WMeter5K | given (corners) | equal parts | given |
| Dryad recognition | the picture | equal parts | given |
| Dryad detection | given (mask) | **missing** | **missing** |
| UFPR-AMR windows | the picture | equal parts | given |
| badger-55 frames | fixed box, moved with the camera | equal parts | 2-4 wheels checked |

## Computing what is missing

1. **Counter from wheel boxes:** fit a rotated rectangle through them (done by `tools/unify.py`).
2. **Wheel boxes from the counter:** equal parts, when the number of wheels is known. Good for level,
   tight windows; poor for loose outlines such as Kaggle's, which need a wheel detector.
3. **Values:** from the reading; `model` where only a teacher can say.

## What `prepare.py` uses

A record with a counter and digits, whose direction is not `unknown`, with no `doubt` or `exclude`, and not
`tight: false`. A level counter is cut as the box round its wheels; a tilted or vertical one is straightened
along its corners.

## What is left

- Pictures whose direction is `unknown` are not trained on.
- Kaggle and Dryad detection have no wheel boxes, so their direction stays `assumed`.
- The finder (`tools/finder.py`) takes its digit boxes and `turn` from these files, whatever the direction:
  it learns where a counter is, not which way it reads.
