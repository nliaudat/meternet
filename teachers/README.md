# Teacher models

Per-digit classifiers from
[nliaudat/digit_recognizer](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models),
licensed there under Apache-2.0. Each takes one wheel (3 x 32 x 20, pixels divided by 255).

| folder | models | reads | used to |
|---|---|---|---|
| `100cls_RGB/` | v16, v46 | wheel position in tenths | make the labels of the own captures |
| `10cls_RGB/` | v16, v43, v46 | whole digit | cross-check those labels |

A label is an anchor only if both 100-class models agree, and more than half of the 10-class models back
every wheel. A model added to either folder is used by the next `tools/reread.py`. A 100-class v43 is in
training.

The single-model scripts (baseline, wheel label checks) use `100cls_RGB/digit_recognizer_v46.onnx`, set in
`tools/teachers.py`. `tools/check_teachers.py` compares all of them.

The published results were measured with labels from two earlier 100-class models, not these.
