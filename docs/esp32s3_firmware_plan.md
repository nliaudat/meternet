# ESP32-S3 firmware plan (2026-12-29)

The firmware goes in `C:\Users\nl\Dropbox\home_automation\esphome_ai_component` (ESPHome external
components). This page is the plan; nothing in that project has been changed.

## Models

The models to use are in `D:\meternet\models`. For the firmware they can be copied to
`C:\Users\nl\Dropbox\home_automation\esphome_ai_component\samples\models`.

## Choices

- **First firmware: the reader only.** A meter camera does not move, so the counter is set once as a crop
  zone and a rotation, as the current digit reader does. The finder and up/down network come last.
- **TFLite Micro** (`tflite_micro_runtime`), not ESP-DL. The project's `PERFORMANCE.md` measured TFLite
  Micro as fast or faster on the S3 with less memory (digit model), its ESP-DL copy has not run on a
  board, and `espdl_image` takes one output only (the finder has two). ESP-DL int8 scored 2 to 3 points
  higher on three test sets, so it stays the fallback for the reader.
- **Board:** Freenove ESP32-S3 N8R8, 8 MB flash and 8 MB octal PSRAM
  (`boards/board_freenove_esp32-s3-n8r8.yaml`; base the test config on `config_freenove.yaml`).
  `config_coldwater.yaml` and `config_hotwater.yaml` use the plain ESP32 board, which is not targeted.
  The timings in `PERFORMANCE.md` are from another S3 board (AI-On-The-Edge-Cam).

## What the models need

From the int8 `.tflite` files of 2026-12-27 (the reader then had 101 classes). "Live tensors" is the largest sum of tensors alive at one
step: a lower bound for the arena, not a measurement.

| model | input | live tensors | notable operations |
|---|---|---|---|
| reader | 48 x 320 RGB uint8 | 1.03 MB | BATCH_MATMUL, RSQRT, SQUARED_DIFFERENCE |
| up/down | 48 x 320 | 0.52 MB | none |
| finder | 256 x 256 | 2.39 MB | RESIZE_NEAREST_NEIGHBOR, two outputs |

The three notable reader operations are in `tflite_op_processor`'s table. The project's S3 targets are
an arena of up to 1 MB and under 270 ms per reading; the reader is at or over the first, and its time on
the chip is unknown.

## Steps

### 0. Prepare the model (meternet): done

`tools/tflite_uint8.py` exports the digit-only reader (`attention_dmw_s1`) as `digit_recognizer` makes its
`_uint8` models: uint8 in (scale 1/255, zero point 0), uint8 softmax out (scale 1/256), int8 inside.

- Model, 621 KB: `models/reader_uint8.tflite`.
  Input 1 x 48 x 320 x 3, output 1 x 10 x 11 (10 slots; class 10 means no wheel).
- Test vectors in `work/tflite_uint8/vectors/`: input (`.rgb`) and output bytes of TensorFlow Lite's
  reference kernels (`.out0`, `.out1`), for all three networks.
- About 153 million multiply-accumulates per reading (converter's estimate).

Whole readings exactly right, on the PC:

| test set | float | uint8 |
|---|---|---|
| own_recent (5,823) | 82.6% | 81.3% |
| Dryad 5-digit (2,000) | 97.8% | 97.7% |
| Dryad 6-digit (400) | 84.5% | 84.8% |

SCUT-WMN, WMeter5K and Kaggle are now partly trained on, so they only compare float with uint8: within 1
point on each. uint8 gives the same reading as float on 97.5% of 2,000 training windows.

### 1. Run it on the chip, no new C++ (go / no-go)

- A test config on the S3: the reader as a `tflite_image` model (it takes the camera's bytes as they are), a stored
  test window, and a lambda that runs it and logs the time and the output.
- Record: time, arena used, flash, free PSRAM, and difference from the PC's output bytes.
- Proposed pass: under 5 s per reading (the meters are read every 60 s) and the same digits as the PC on
  every test window.
- If it fails: try ESP-DL, then a narrower reader or one without attention (needs retraining; the one
  convolution run in `PLAN.md` read much worse, on older labels).

### 2. Components (branch from `dev`)

| component | job | modelled on |
|---|---|---|
| `tflite_meter_window` | output decoder: 10 slots to digits and confidence | `tflite_ctc` |
| `meter_window_reader` | camera frame, crop zone, rotation, inference, publishing | `meter_reader_tflite` |

- Reuse `esp32_camera_utils` (crop, rotate, resize to 320 x 48), `value_validator`,
  `flash_light_controller`, `data_collector`, and the `crop_zones_global` setting with one zone.
  `meter_reader_tflite` itself is left unchanged.
- The decoder follows `tools/reading.py`: blank only at p 0.9 or more, last wheel rounded down with one
  tenth of slack (with 11 classes positions are whole digits), confidence as in `tools/read.py`, "check"
  below 0.7. That 0.7 was chosen with the float reader, so measure it again for int8.
- No wheel-count option.
- The project's rules: `.ai/instructions.md`, tests `test.esp32-idf.yaml` and `test.esp32-s3-idf.yaml`
  per component, `python script/run_lint.py`, defines in `esphome/core/defines.h`, no commit without
  your approval.

### 3. Check on a real meter

- Preprocessing parity first: dump the 320 x 48 window from the board, read it on the PC, compare.
- Then run for some days and compare with the meter by eye and with the current digit reader. These
  meters are in the training data, so this says nothing about unfamiliar meters.

### 4. Later: find the counter on the device

- A "calibrate" button runs the finder and up/down network once and stores the crop zone and rotation;
  normal readings stay reader-only.
- Needs a C++ port of the finder's post-processing (`vote`, `join`, `locate` in `tools/finder_box.py`), a
  reduced-size decode of the full frame, and loading and unloading models to fit PSRAM.
