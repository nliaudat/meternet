# Teacher model

`digit_recognizer_v43.onnx` is a per-digit classifier from
[nliaudat/digit_recognizer](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models),
licensed there under Apache-2.0. It takes one wheel (3 x 32 x 20, pixels divided by 255) and gives 10
classes, one per digit.

MeterNet uses it to label the own captures, as a per-digit baseline and to check wheel labels.

Because it reads whole digits, the labels it makes hold no part-way wheel positions, and on a part-way
last wheel it may give either digit. The results in this repository were measured with labels from two
older 100-class teachers, not with v43.
