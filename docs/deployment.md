# Deployment

**Nothing here has run on a chip.** ESP32-S3 is the assumed target. There is no firmware in this
repository. Ready-made exports of all three networks are in [models/](../models/README.md).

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
