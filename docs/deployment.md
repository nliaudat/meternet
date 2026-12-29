# Deployment

ESP32-S3 is the target. **Only the TFLite reader has run on a chip** (see [below](#measured-on-an-esp32-s3));
the finder, the up/down network and the ESP-DL files have not. There is no firmware in this repository.
Ready-made exports of all three networks are in [models/](../models/README.md).

## Measured on an ESP32-S3

`models/reader_uint8.tflite` (620,504 bytes, as of commit `72dbedb`) on one board and one water meter.

- Board: AI-On-The-Edge-Cam, ESP32-S3 at 240 MHz, 16 MB flash (DIO), 8 MB octal PSRAM at 80 MHz, OV2640.
- Software: ESPHome 2027.1.0-dev, ESP-IDF 6.1.1, TensorFlow Lite Micro with ESP-NN, compiled for performance.
  The firmware is the `meter_window_reader` component of `esphome_ai_component`, commit `a40eb52`.
- The tensor arena is in PSRAM, and the model runs in its own task on core 0, priority 1.

| time per reading (3 readings, one minute apart) | ms |
|---|---|
| inference | 885, 888, 888 |
| cutting the counter out of the frame and scaling it to 48 x 320 (432 x 88, no rotation) | 210, 209, 208 |
| JPEG decoding (the rest of the total, not timed separately) | about 8 |
| **whole reading**, from when the frame has arrived (no flash warm-up or camera time) | 1103, 1105, 1104 |

| memory | |
|---|---|
| tensor arena (PSRAM) | 1,102,592 bytes allocated, 1,102,576 used |
| reading task stack | at most 3,988 of 8,192 bytes |
| internal RAM free, whole firmware | 119 KB of 299 KB (lowest 79.7 KB) |
| PSRAM free, whole firmware | 6.70 MB of 8.39 MB (lowest 6.44 MB) |

The free-memory figures include the camera, Wi-Fi, API and web server, so they are not the reader's own use.

All three readings were `00240212`, with confidence 0.754, 0.738 and 0.723; the last wheel was between 2 and 3.
The window cut on the board differed from the same cut made on a PC by 1.52 grey levels of 255 on average
(99% of values within 5, largest 18), and both cuts read `00240212`.

**Limits:** one board, one meter, three timed readings in about two minutes. This shows speed and memory, not
accuracy; a trial over several days was still running when these were reported. A plain ESP32 was not measured.

## ESP-DL

```
docker compose run --rm meternet python tools/quantize.py
```

Writes an int8 `.espdl` of the reader (about 542 KB) to
`work/runs/attention_clean_s1/int8_esp32s3/`. `--target esp32p4` builds for ESP32-P4. The script exports
the reader only, not the finder or the up/down network.

## TensorFlow Lite

```
docker compose build tflite
docker compose run --rm meternet python tools/tflite_data.py prepare
docker compose run --rm tflite python tools/tflite_export.py
docker compose run --rm meternet python tools/tflite_data.py score
```

Writes float32 and int8 `.tflite` files for all three networks to `work/tflite/`. The reader uses
`BATCH_MATMUL`, `RSQRT` and `SQUARED_DIFFERENCE`: check that your TFLite Micro build has them.

## TensorFlow Lite for the firmware

```
docker compose run --rm meternet python tools/tflite_uint8.py prepare
docker compose run --rm tflite python tools/tflite_uint8.py convert
docker compose run --rm meternet python tools/tflite_uint8.py score
```

Makes the three `*_uint8.tflite` files in `models/` (written to `work/tflite_uint8/`). The script's header
also shows how to score the finder.

## What the firmware must do

1. **Input scaling.**
   - ESP-DL and ONNX models take input in [-1, 1]: feed `pixel / 127.5 - 1`.
   - `*_uint8.tflite` models in `models/` take raw pixels (uint8, height x width x RGB). Their outputs are uint8;
     undo them with each output's scale and zero point.
2. **Find the counter** and cut it out level.
3. **Run the up/down network** on the cut, and turn the rectangle if needed.
4. **Run the reader.** It returns 10 slots x 11 classes (digits, then "no wheel"), with no carry to apply:
   probabilities from the `.tflite`, logits from the ONNX and ESP-DL files.
5. **Decode** as in `tools/reading.py`: a slot is empty only when p(no wheel) is 0.9 or more; carry from
   the last wheel upwards.
6. **Flag doubt** as in `confidence()` in `tools/read.py`: below 0.7, treat the reading as unsure.

A meter only counts upward, so firmware can also reject a reading that goes backwards or rises faster
than possible. The repository uses this to clean labels, not at reading time.
