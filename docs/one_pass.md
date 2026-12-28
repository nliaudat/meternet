# Study: one-pass reading with an object detector (2026-12-28)

Question: can one detector that finds digits in the whole photo replace finder + up/down + reader?

**No detector was trained.** This is measurements of the current models and data, published figures, and
a proposed experiment.

## Recommendation

Try it as a **side experiment with a permissive or custom detector at 416 input or more**, and keep the
current chain as the model to use. It could be cheaper on the chip and simpler in firmware. Its accuracy
against the chain is unknown, and it loses the wheel position that meter readings need.

## What one pass would look like

```
photo -> detector (classes 0-9, one box per wheel) -> fit a line through the boxes -> sort -> digits
```

| | current chain | one-pass detector |
|---|---|---|
| networks | 3 | 1 |
| runs per photo | finder 3, up/down 1, reader 1 | 1 |
| labels needed | counter rectangle; reading per window | a box for every wheel |
| part-way wheel | position in tenths | 10 classes: no position |
| missed wheel | blank rule (0.9) | a missed box shortens the reading; leading wheels too |
| upside down | up/down network | must be worked out: digits 0, 1, 8 look alike turned, 6 and 9 swap |

## Cost

Multiply-adds of the current models (convolution and linear layers, counted on the CPU):

| network | parameters | per run | runs | per photo |
|---|---|---|---|---|
| finder, 256 x 256 | 222,551 | 145 M | 3 | 436 M |
| up/down | 14,721 | 9 M | 1 | 9 M |
| reader, 48 x 320 (attention products not counted) | 463,781 | 150 M | 1 | 150 M |
| **chain** | 701,053 | | | **about 600 M** |

Nothing of ours has been timed on a chip. Published ESP32-S3 model times, int8:

| detector | input | parameters | model time | source |
|---|---|---|---|---|
| ESPDet-Pico (1 class) | 224 | 0.36 M | 120 ms | [cat_detect](https://components.espressif.com/components/espressif/cat_detect) |
| ESPDet-Pico (1 class) | 416 | 0.36 M | 418 ms | same |
| YOLO11n (80 classes) | 320 | 2.6 M | 962 ms | [esp-dl coco_detect](https://github.com/espressif/esp-dl/blob/master/models/coco_detect/README.md) |
| YOLO11n | 640 | 2.6 M | 3.9 s | same |

[esp-detection](https://github.com/espressif/esp-detection) lists ESPDet-Pico at 416 as 0.60 GFLOPs. If
that counts two per multiply-add, as Ultralytics does, it is about 0.3 G: half of our chain. Scaled to
416, our finder backbone would be about 385 M.

## Input size

Wheel height in pixels when the whole photo is shrunk so that its long side is the input size:

| input | Kaggle, 1,244 photos (counter height): median, 10th percentile, share under 16 px | Roboflow whole meters, 23,432 photos |
|---|---|---|
| 224 | 14, 8.5, 70% | 15, 7, 54% |
| 320 | 19, 12, 29% | 22, 10, 31% |
| 416 | 25, 16, 10% | 28, 13, 18% |
| 640 | 39, 24, 1% | 44, 20, 5% |

The 16 px line is a rule of thumb, not a measured limit. The chain avoids the problem by cutting the
counter from the full photo. So 416 is the smallest size worth trying, and 224 (the fast published
figure) is not enough.

## Which detector

| option | licence | notes |
|---|---|---|
| Ultralytics YOLO11 / ESPDet-Pico | [AGPL-3.0](https://github.com/ultralytics/ultralytics), or paid | ready ESP-DL path; does not fit this repository's MIT / Apache-2.0 |
| [YOLOX-Nano](https://github.com/Megvii-BaseDetection/YOLOX) | Apache-2.0 | no ESP32-S3 timing found |
| [NanoDet](https://github.com/RangiLyu/nanodet) | Apache-2.0 | no ESP32-S3 timing found |
| **custom: our finder backbone, per-pixel outputs** | ours | `finder_box.py` already votes per pixel; add 10 digit classes, a box, and a wheel position |

The custom head is preferred: no licence problem, the int8 export of these layers already works, and it
can carry a position output (trained only where positions are known: own captures and synthetic strips),
which a stock YOLO cannot.

## Data

Licences and class lists as shown on the Roboflow pages on 2026-12-28.

| page | images | classes | in `data/`? |
|---|---|---|---|
| [pwa](https://universe.roboflow.com/pwa/pwa) | 4,767 | 0-9 | yes: 9,158 files from 4,767 source photos |
| [karavasilis](https://universe.roboflow.com/nikolaos-karavasilis-jtga1/water-meter-detection-acmux) | 8,899 | 0-9, number border | very likely: the trung17 copy has 8,899 images and the same classes |
| [watermeter-jvlgr](https://universe.roboflow.com/watermeter-jvlgr/utility-meter-reading-dataset-for-automatic-reading-yolo) | 1,943 | 0-9, red, black, white, Reading Digit | very likely: the iitcnr copy has 1,943 |
| [water-meter-yfzw4](https://universe.roboflow.com/water-meter-yfzw4/water-meter-dataset) | 8,978 | 0-9, number border | probably mostly: same classes as the 8,899 set; not compared |
| [unilogic](https://universe.roboflow.com/unilogic/ocr-meter-reading) | 5,492 | 0-9 | no; overlap with ours unknown |

All five are CC BY 4.0. "Very likely" rests on counts and classes, not on comparing pixels.

- Worth downloading: **unilogic**, then yfzw4 to see what the extra images are. Downloading needs a
  Roboflow sign-in. Export as "TensorFlow Object Detection" to match `prepare.boxed_photos`.
- Run `tools/find_test_copies.py` on anything added before training on it: these sets have carried copies
  of Kaggle test photos.
- The page's mAP (unilogic: 96.2% mAP@50) is per box on its own split. It is not the share of whole
  readings right, and not comparable with our figures.
- Only photos with a box on every wheel can teach a detector where a reading ends. SCUT-WMN, WMeter5K
  value labels and Dryad recognition labels do not serve as whole-photo box data.

## Proposed experiment

1. Train the custom head at 416 on the Roboflow whole-meter photos (copies left out), synthetic turns as
   in `finder_box.py`, plus close-ups.
2. Score whole readings right on the 1,026 Kaggle development photos. The chain gets 73.3% there (mean of
   three reader seeds, `finder_clean_s2`). The 100 clean photos are already used.
3. Run three seeds: the chain's own seeds differ by up to 8 points.
4. Keep going only if it comes within about 3 points of the chain. Then export int8 and time both on a
   real ESP32-S3.

Cheaper things to try on the chain first, for the same goal of less work on the chip: merge up/down into
the finder (in progress, `tools/finder_ends.py`), and use fewer close looks (without any, readings right
fell from about 63-65% to 44-48% by the old reading rule, so one look needs testing).
