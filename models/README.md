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

## Training data

Trained on the author's own captures, Roboflow sets (CC BY 4.0, MIT), the Dryad word-wheel set and, for
the reader, SCUT-WMN (licence not recorded) and, for the reader and up/down network, WMeter5K (none
stated). Check that those terms allow your use, above all a commercial one. See [Data](../docs/data.md).
