# Trained models

The current finder, up/down check and reader. `tools/read.py` uses them when `work/runs/` has no model of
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
| reader | 48 x 320, the level counter cut | logits, 10 slots x 101 classes (10 x 11 once retrained) |
| finder | 256 x 256, the photo | mask and box maps; turned into a rectangle by `tools/finder_box.py` |
| up/down | 48 x 320 | one number; above 0 means upside down |

- ONNX and ESP-DL take input in [-1, 1]: `pixel / 127.5 - 1`.
- `*_uint8.tflite` take raw pixels (uint8, height x width x RGB).

See [Deployment](../docs/deployment.md) for decoding the reader's output.

## What to expect

68% of whole readings right on photos of unfamiliar meters; see [Results](../docs/results.md), also for
the int8 figures. Nothing has been run on a chip. These models learned from labels made by two earlier
teacher models.

## Training data

Trained on the author's own captures, Roboflow sets (CC BY 4.0, MIT), the Dryad word-wheel set and, for
the reader and up/down network, the training splits of SCUT-WMN (licence not recorded) and WMeter5K (none
stated). Check that those terms allow your use, above all a commercial one. See [Data](../docs/data.md).
