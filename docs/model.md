# How it works

Mechanical meters show their value on a row of wheels. Instead of cutting the row into single digits
and classifying each, MeterNet reads the whole window in one pass.

## 1. Finder (`tools/finder_box.py`)

Every pixel on the counter votes for its tilt and height; the ends come from a predicted mask, and
pieces in line with the main one are joined (glare breaks a counter into pieces). It looks at the whole
photo first, then twice at a level close-up two counter widths wide. The output is a rotated rectangle.

## 2. Up/down check (`tools/updown.py`)

The finder gives the tilt only up to a half turn. A small network looks at the cut and says which end is
the left one.

## 3. Reader (`tools/model.py`)

```
window, level, 48 x 320 RGB
  -> compact inverted-bottleneck convolution backbone
  -> one light attention block across the width
  -> 10 learned digit queries, one per possible wheel
  -> per query: 11 classes
```

Classes 0-9 are the digit; class 10 means "no wheel here", which is how one network reads counters of 4 to 10
wheels without being told the number. A wheel between two digits counts as the next one from .7 of the way,
the rule of the `labels_10.txt` files of
[digit_recognizer](https://github.com/nliaudat/digit_recognizer).

The published weights (`models/`) have these 11 classes. Weights trained before 2026-12-29 have 101 classes
(positions 0.0-9.9 in tenths, then "no wheel") and still load.

## Decoding (`tools/reading.py`)

With 11 classes the digits are read as they are, and only the first rule below applies. The other two are for
older 101-class weights, which give wheel positions.

- A slot holds no wheel only when p(no wheel) is 0.9 or more. Picking the likeliest class instead drops
  faint or part-way last wheels.
- A wheel can be part-way only while every wheel after it is a 9 turning over, so the carry starts at
  the last wheel.
- The last wheel is rounded down, except within one tenth of the next digit. `--nearest` rounds to the
  closest digit.

## Confidence

The confidence of a reading is the lowest, over its wheels, of the probability that the wheel stands
within half a digit of what was read (and of "no wheel" in the next slot). Below 0.7, `read.py` prints
`check`. It needs no second run.

## Training

- Mix: 15% own captures, 50% public photos, 35% synthetic strips built from single-wheel crops (half
  of them drawn as a counter with frame, gaps and red decimals).
- `--loose 0.5`: half of the windows are cut too tall, a bit wide, off centre or turned, to tolerate an
  imperfect finder.
- The model kept is the last epoch of 40.

## Labels of the own captures

The device readings are guesses. Several per-digit [teacher models](../teachers/README.md) re-read every
window (100-class ones for the label, 10-class ones as a cross-check), and
`tools/clean_labels.py` uses the fact that a meter only counts upward, at a limited rate, to correct or
reject labels.

The published results were measured with labels from two earlier 100-class teachers.
