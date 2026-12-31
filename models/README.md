# Trained models

The current finder, up/down check and digit reader. `tools/read.py` uses them when `work/runs/` has no model of
your own.

| network | PyTorch | ONNX | TFLite int8 | ESP-DL int8 (ESP32-S3) |
|---|---|---|---|---|
| reader | `reader.pt` | `reader.onnx` | `reader_uint8.tflite` | `reader_esp32s3.espdl` |
| finder | `finder.pt` | `finder.onnx` | `finder_uint8.tflite` | `finder_esp32s3.espdl` |
| up/down | `updown.pt` | `updown.onnx` | `updown_uint8.tflite` | `updown_esp32s3.espdl` |

## Inputs and outputs

Pictures are RGB, channels first for ONNX.

| network | input (height x width) | output |
|---|---|---|
| reader | 48 x 320, the level counter cut | 10 slots x 11 classes: digits 0-9, then "no wheel" |
| finder | 256 x 256, the photo | mask and box maps; turned into a rectangle by `tools/finder_box.py` |
| up/down | 48 x 320 | one number; above 0 means upside down |

- ONNX and ESP-DL take input in [-1, 1]: `pixel / 127.5 - 1`.
- `*_uint8.tflite` take the pixels as they are (uint8, height x width x RGB; scale 1/255, zero point 0) and
  are int8 inside, made by `tools/tflite_uint8.py` as the digit_recognizer `_uint8` models are.
- The reader's `.tflite` ends in a softmax (scale 1/256). The reader's ONNX and ESP-DL files give logits.

See [Deployment](../docs/deployment.md) for decoding the reader's output.

## What to expect

The reader is `attention_dmw_s1` (2026-12-29), digits only. Whole readings exactly right on the PC:

| test set | float | `.tflite` uint8 | `.espdl` |
|---|---|---|---|
| own_recent | 82.6% | 81.3% | 77.6% |
| Dryad 5-digit | 97.8% | 97.7% | not scored |
| Dryad 6-digit | 84.5% | 84.8% | not scored |

It trained on nine tenths of the Kaggle, SCUT-WMN and WMeter5K photos, so those sets no longer measure it,
and there is no figure for it on unfamiliar Kaggle meters. The 68% in [Results](../docs/results.md)
belongs to the reader published before. Of these files only
`reader_uint8.tflite` has run on a chip: [timings on an ESP32-S3](../docs/deployment.md#measured-on-an-esp32-s3).

The up/down network is `updown_noscut_balanced` (2026-12-31): `tools/updown.py --no-own --balance`, so without
SCUT-WMN and the own captures. Windows turned the right way:

| test set | float | `.tflite` uint8 | `.espdl` |
|---|---|---|---|
| SCUT (not trained on) | 88.3% | 88.6% | 90.5% |
| WMeter5K (nine in ten trained on) | 99.6% | 99.6% | 99.6% |
| Dryad 5-digit | 98.9% | 98.9% | 99.0% |
| Dryad 6-digit | 91.0% | 91.0% | 92.0% |

The one before, trained with SCUT's training split, turned 91.5% of the SCUT test the right way.

The finder is `finder_data_s2` (2026-12-30), trained with the `digital_meter_water` photos too. Readings right with
the reader above on the Kaggle tuning photos (not the 100 clean ones): 81.6% of all 1,046 with the `.pt`, against
82.2% for the finder before (`finder_clean_s2`). On every third of them (342):

| finder | `.pt` | `.tflite` uint8 | `.espdl` (simulated) |
|---|---|---|---|
| this one | 82.7% | 82.5% | 81.9% |
| the one before | 81.6% | 82.2% | not scored |

## Test model: `ssdyolo` digit detector

`ssdyolo.pt`, `ssdyolo.onnx` and `ssdyolo_uint8.tflite` are run `ssdyolo_s1` of `tools/ssdyolo.py` (2026-12-30): one
detector for the digits on the whole photo, in place of finder and reader. `tools/read.py` does not use it, and it
reads fewer meters than the chain above. There is no ESP-DL file.

- Input 416 x 416: ONNX in [-1, 1], channels first; `.tflite` uint8 as above.
- Output `[1, 14, 3549]`: centre x, centre y, width, height (0..1 of the input), then ten digit scores, as
  `output_format: yolov8` of the `tflite_detection` component reads it. Score threshold about 0.05.
- Whole readings right on the 1,046 Kaggle development photos, `.tflite`: 60% with a second, close-up look; 17% with
  one look at the stretched frame, which is all the component does today.

## Test model: `onepass` digit detector

`onepass.pt`, `onepass.onnx` and `onepass_uint8.tflite` are run `onepass_data_640_s1` of `tools/onepass.py`
(2026-12-30), made by `tools/onepass_export.py`: one detector for the digits on the whole upright photo, in place
of finder and reader. `tools/read.py` does not use it. There is no ESP-DL file, and the `.tflite` needs at least
19.8 MB of working memory, too much for an ESP32-S3 with 8 MB of PSRAM.

- Input 640 x 640: the photo shrunk so its long side is 640, placed top left on grey (127). ONNX in [-1, 1],
  channels first; `.tflite` uint8 as above.
- Outputs are raw maps at 160 x 160: `heat`, 10 digit logits, and `box`, 4 values (centre offset x and y, log
  width and height, in cells of 4 pixels). ONNX is channels first, `.tflite` channels last. Decoded by
  `digits_found` and `row_of` of `tools/onepass.py`.
- Whole readings on the 145 Kaggle photos never trained on, with a second, close-up look (score threshold 0.15),
  strict / last wheel one off accepted: `.pt` 67.6% / 80.0%, `.tflite` 67.6% / 79.3%. One look: 33.1% strict
  for both. The higher figures in [the study](../docs/one_pass.md) use a first look at 1024, which the
  `.tflite` cannot do: its input size is fixed.

## Test model: `digitbox` digit-box finder

`digitbox.pt`, `digitbox.onnx`, `digitbox_uint8.tflite` and `digitbox_esp32s3.espdl` are run `digitbox_s3` of
`tools/digitbox.py` (2026-12-31), made by `tools/digitbox_export.py`: it finds every digit on the photo as a
rotated box, without reading it. `tools/read.py` does not use it.

- Input 416 x 416: the photo's long side shrunk or grown to 416, placed top left on grey (127). ONNX and ESP-DL
  in [-1, 1]; `.tflite` uint8 as above.
- Outputs are raw, at 104 x 104: `heat` (1 value, logit) and `box` (6 values: centre offset dx and dy, cos and
  sin of twice the tilt, log width and height, in cells of 4 pixels). ONNX is channels first, `.tflite` channels
  last, with `box` as its first output and `heat` as its second. Decoded by `peaks` of `tools/digitbox.py`.
- Use a score threshold of 0.3. The `.espdl` scores come out lower: at 0.4 it misses far more.
- One look, threshold 0.3, on the PC (the `.espdl` simulated; none has run on a chip):

| | `.pt` | `.tflite` uint8 | `.espdl` |
|---|---|---|---|
| digits found, 1,497 held-out photos (IoU 0.5) | 83.8% | 84.2% | 83.8% |
| digits found, 145 Kaggle photos never trained on (974 digits) | 95.1% | 95.3% | 90.8% |
| box count exactly right, the same Kaggle photos | 60.0% | 58.6% | 53.8% |

- A second, close-up look (`two_looks`) finds 87.7% of the held-out digits with the `.pt`; the int8 files have
  not been scored that way. The ONNX graph needs about 5.4 MB of int8 tensors at this size.

## Training data

Trained on the author's own captures, Roboflow sets (CC BY 4.0, MIT), the Dryad word-wheel set and, for
the reader, SCUT-WMN (licence not recorded) and, for the reader and up/down network, WMeter5K (none
stated). Check that those terms allow your use, above all a commercial one. See [Data](../docs/data.md).

## Test model: `perdigit` wheel reader

`perdigit.pt`, `perdigit.onnx` and `perdigit_uint8.tflite` are run `perdigit_s1` of `tools/perdigit.py` (2026-12-31): one
wheel at a time, cut out by the digit-box finder (`digitbox_s3`). Trained on `data/` only. `tools/read.py` does not
use it. There is no ESP-DL file, and it has not run on a chip.

- Input one wheel, 32 high x 20 wide, turned level, 0.9 to 1.0 times the digit box: ONNX in [-1, 1], channels first;
  `.tflite` uint8 as above.
- Output 10 values, digits 0-9: logits (ONNX), probabilities (`.tflite`, scale 1/256).
- Whole readings right with the last wheel allowed to be one off, `.tflite`, the digit-box finder in float with its
  second, close-up look: 79.4% of the 1,046 Kaggle development photos (strict 67.8%). With one look at 416: 57.3%.
