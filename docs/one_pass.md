# Study: one-pass reading with an object detector (2026-12-28)

Question: can one detector that finds digits in the whole photo replace finder + up/down + reader?

**A test detector has since been trained** ([results](#trained-test-detector-2026-12-29), `tools/onepass.py`):
it reads clearly worse than the chain. The rest of this page is the study made before it: measurements of the
current models and data, published figures, and the proposed experiment.

## Trained test detector (2026-12-29)

`tools/onepass.py`: a custom centre-point detector (543,894 parameters, ten digit classes), trained for 30
epochs on 50,405 pictures with digit boxes (annotated photos, and windows cut into equal wheels), one seed
per input size. "Two looks" finds the digits, then reads again close up, at the trained size.

Whole readings right on the 1,046 Kaggle development photos:

| trained at | size of the first look | one pass | two looks |
|---|---|---|---|
| 416 | 416 | 17.5% | 64.2% |
| 416 | 640 | 48.2% | 63.8% |
| 416 | 832 | 59.9% | 64.3% |
| 416 | 1024 | 61.9% | 64.7% |
| 640 | 640 | 31.6% | 63.8% |
| 640 | 1024 | 59.1% | 64.8% |
| chain, reader `attention_clean_s1` (not trained on Kaggle) | | | **77.2%** |

- Each figure is the best of the detection thresholds tried on these same photos (two or three).
- A larger input did not raise the two-look result. A larger first look helps the single pass only.
- Held-out fully boxed photos from the training datasets, one pass: 50.4% exact at 416, 55.6% at 640.
- These runs had the box width and height swapped on sideways annotated photos (fixed 2026-12-30); the 640
  one was trained again, below.
- Upside-down photos are not handled, and nothing was converted or timed for a chip.

Prepared pictures (photos at most 640 pixels, with their wheel boxes) are kept next to each dataset, in
`data/train/<name>/prepared/boxes640/`. `onepass.Stored()` reads them as one list and builds again only the
datasets whose `labels.jsonl` (or the list of test copies) changed; a changed picture file is not noticed.

### Trained again with the box sides right (2026-12-30)

`onepass_data_640_s1`: the same network, data, seed and 30 epochs at 640, with the box fix and **batch 16
instead of 48**. A step at batch 48 needs about 15 GB and the GPU has 8 GB (at batch 32 one step took 3.1 s,
at 16 0.21 s). So it also made three times as many optimizer steps, at the same learning rate: the gain
below cannot be put down to the box fix alone.

| | `onepass_s1` | `onepass_640_s1` | `onepass_data_640_s1` | chain, `attention_clean_s1` | chain, `attention_dmw_s1` |
|---|---|---|---|---|---|
| 1,046 Kaggle development photos, two looks, best | 64.7% | 64.8% | **67.4%** | 77.2% | 82.2% |
| same, one pass, first look at 1024 | 61.9% | 59.1% | 58.8% | | |
| 145 Kaggle photos nobody trained on, two looks from 1024 | 62.1% | 64.1% | **72.4%** | 77.2% | 82.1% |
| Dryad test windows, 5 wheels (2,000) | 65.0% | 66.3% | 65.9% | 97.7% | 97.8% |
| Dryad test windows, 6 wheels (400) | 43.8% | 48.8% | 47.8% | 84.3% | 84.5% |
| held-out fully boxed photos, one pass | 50.4% | 55.6% | 57.3% | | |

- The chain here is the one used before: `finder_clean_s2` and the reader named. `attention_dmw_s1` trained
  on most of the 1,046 photos, so compare with it only on the 145.
- 145 photos are few: 72.4% against 77.2% is 7 photos.
- Of its 40 misses on the 145, **20 read the last wheel one off**. Seen on picture sheets, 18 of these wheels
  clearly stand between two digits; the other 2 are too small to tell. In 4 more the last wheel got no box.
  A ten-class detector gives no wheel position, so it cannot choose between the two digits.
- Scripts: `work/onepass/unseen_test_data.py`, `work/onepass/misses_data.py`.

**Last wheel one off accepted** (the accepted rule for whole photos since 2026-12-30; 9 and 0 are
neighbours). The tables above are strict.

| Kaggle photos | `onepass_s1` | `onepass_640_s1` | `onepass_data_640_s1` | chain, `attention_clean_s1` | chain, `attention_dmw_s1` |
|---|---|---|---|---|---|
| 1,046 development, best | 76.8% | 77.9% | **80.7%** | 82.6% | 89.8% |
| 145 nobody trained on | 73.8% | 75.2% | **86.2%** | 82.1% | 91.0% |

- On the 145, the new detector is above the chain with the clean reader (by 6 photos) and below the one with
  `attention_dmw_s1` (by 7).
- The rule also accepts a one-off digit on a wheel that does not stand between two digits.
- Script: `work/onepass/lenient_data.py`. `reading.right()`, used by the other tools, is still strict.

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

Of our networks only the reader has been timed on a chip: 0.89 s per inference as TFLite on an ESP32-S3
([measurements](deployment.md#measured-on-an-esp32-s3)). Published ESP32-S3 model times, int8:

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
| [water-meter-yfzw4](https://universe.roboflow.com/water-meter-yfzw4/water-meter-dataset) | 8,978 | 0-9, number border | yes: 8,974 of its 8,978 photos (checked) |
| [unilogic](https://universe.roboflow.com/unilogic/ocr-meter-reading) | 5,492 | 0-9 | yes: all 2,596 source photos (checked) |

All five are CC BY 4.0. "Very likely" rests on counts and classes, not on comparing pixels.

- **None of them adds data.** yfzw4 (v3) and unilogic (v2) were downloaded and compared with what we hold,
  by file name and by picture: 4 new photos in yfzw4, none in unilogic, and the digits agree on every
  shared name. They are not kept.
- Both hold copies of Kaggle test photos. Run `tools/find_test_copies.py` on anything added before
  training on it.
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

## Existing projects (searched 2026-12-28)

No project was found that reads a whole mechanical counter on a microcontroller with published
pretrained weights. The search was web search plus the pages below, so it can miss some.

| project | how it reads | runs on | licence | use to us |
|---|---|---|---|---|
| [jomjol/AI-on-the-edge-device](https://github.com/jomjol/AI-on-the-edge-device) | digit regions, one network each | ESP32-CAM | [private, non-commercial](https://github.com/jomjol/AI-on-the-edge-device/blob/main/Licence.md) | the working product if the aim is only to read a meter; its code does not fit MIT / Apache-2.0 |
| [RodrigoBuzzatti/tcc-water-meter-reader](https://github.com/RodrigoBuzzatti/tcc-water-meter-reader) | YOLO11n-obb window finder, then PARSeq-tiny or CRNN on the strip | PC CPU, 150 ms | none stated | nearest design to ours; detector file is 10 MB |
| [ED-DAMI/HydroZero](https://github.com/ED-DAMI/HydroZero) | ResNet18 on the cropped window, five digit heads; no finder | PC | MIT | 93.5% whole readings on the Dryad 5-digit test (its own report); our clean readers: 97.5% |
| [sumi56s/meter-reader-yolo-models](https://github.com/sumi56s/meter-reader-yolo-models) | YOLO11n, digits sorted left to right, on a given crop | PC | AGPL-3.0 | ready-made detector for a quick one-pass trial on crops, not for shipping |
| [ZZZHANG-jx/WMeter-Reader](https://github.com/ZZZHANG-jx/WMeter-Reader) | detection, then each wheel and pointer | PC | none stated | source of WMeter5K, which we have |

## More datasets

| dataset | what it holds | licence / access | verdict |
|---|---|---|---|
| [Copel-AMR](https://web.inf.ufpr.br/vri/databases/copel-amr/) | 12,500 field photos of electricity meters, fully annotated ([paper](https://arxiv.org/pdf/2009.10181)) | on request, research community | **worth requesting**: large, unfamiliar meters; likely research use only |
| [IEEE DataPort water meters](https://doi.org/10.21227/tdqj-cw20) | 1,244 images with masks | CC BY as quoted by the tcc project | **do not train on it**: the count equals our Kaggle / Toloka test set, so it is probably the same photos |
| [ud-smart-city/water-meter-image](https://huggingface.co/datasets/ud-smart-city/water-meter-image) | sample of a paid set | CC BY-NC-ND 4.0 | skip |
| [utilitimetersai](https://huggingface.co/datasets/utilitimetersai/Annotated-Mechanical-Utility-Meter-Dials-Dataset) | 50-image preview of a paid set | CC BY-NC 4.0 | skip |
| [NRC-GAMMA](https://arxiv.org/pdf/2111.06827) | 28,883 photos of one gas meter, pointer dials | CC BY 4.0 | skip: no digit wheels |

The Dryad word-wheel set that searches report as new (2026) is already in `data/`.
