# Results

All figures are the share of **whole readings** exactly right, for models trained after copies of
Kaggle test photos were removed from the training data (2026-12-27). These models learned from own-capture
labels made by two earlier 100-class teachers. The scripts now use a different set of
[teachers](../teachers/README.md), and no model has been trained or scored with their labels yet.

## Final test (2026-12-27)

Settings were fixed before one run on Kaggle photos with no copy found (100 scored: upright counter,
outline not misplaced).

| | reader seeds 0 / 1 / 2 | mean |
|---|---|---|
| finder + reader | 60 / 75 / 69% | **68.0%** |
| counter cut by the hand-drawn outline | 68 / 80 / 75% | 74.3% |

The 95% range is about 9 points either way. These photos are now used up: a later model scored on them is
not getting a first test.

## Other test sets

Reader only, mean of three seeds.

| set | right | note |
|---|---|---|
| own_recent | 84.6% | the two meters also seen in training |
| SCUT-WMN | 85.7% | training split of the same source was used |
| WMeter5K (235) | 78.7% | training split of the same source was used |
| Dryad 5-digit | 97.5% | source is in training |
| Dryad 6-digit | 84.5% | source is in training |

Only the Kaggle photos come from a source that was never trained on. The other rows say less about an
unfamiliar meter.

## Turned photos

250 photos turned by software, mean of three readers:

| turned by (degrees) | 0 | 30 | 60 | 90 | 120 | 150 | 180 | 270 |
|---|---|---|---|---|---|---|---|---|
| with the up/down network | 70.9 | 69.7 | 66.9 | 67.7 | 63.9 | 68.4 | 66.9 | 64.7 |

Without it, readings at 120 to 180 degrees were all wrong.

## int8

One reader (`attention_clean_s1`):

| set | float32 | int8 `.tflite` | int8 `.espdl` (simulated) |
|---|---|---|---|
| own_recent | 83.8% | 83.6% | 85.2% |
| SCUT-WMN | 83.6% | 78.3% | 80.6% |
| WMeter5K (235) | 76.6% | 70.2% | 73.2% |
| Kaggle, all test photos (1,126) | 67.9% | 68.3% | 65.6% |

The `.tflite` files ran in TensorFlow Lite on a PC, not in TFLite Micro. The `.espdl` figures come from
esp-ppq's simulation. The three int8 models have not been scored together.

## Flagged readings

With the threshold at 0.7:

| set | flagged | wrong among all | wrong among unflagged | wrong ones caught |
|---|---|---|---|---|
| Kaggle tuning (1,026) | 34.7% | 23.6% | 11.2% | 69% |
| own_recent | 17.2% | 16.3% | 3.4% | 83% |
| SCUT-WMN | 18.6% | 16.5% | 9.5% | 53% |
| WMeter5K (235) | 19.6% | 23.4% | 17.5% | 40% |

The threshold was picked after looking at these sets.

## Known limits

- The last wheel causes most errors: it is often part-way, faint or next to a toothed edge.
- Training seeds differ by up to 15 points on the 100-photo test.
- A wrong reading is only partly detectable.
- Turned photos were tested with software rotation, not a real camera.
- On a microcontroller only the TFLite reader has been timed, on one ESP32-S3
  ([measurements](deployment.md#measured-on-an-esp32-s3)); its accuracy there is not measured.
