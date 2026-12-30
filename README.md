# MeterNet

Reads every digit of a mechanical utility meter from one photo, with models small enough to target a
microcontroller.

```
photo -> counter finder -> up/down check -> reader -> "00123456" (+ "check" if unsure)
```

| network | job | size |
|---|---|---|
| finder | finds the counter and cuts it out level | about 220,000 parameters, 343 KB int8 `.tflite` |
| up/down | turns an upside-down cut the right way | 14,721 parameters, 38 KB int8 `.tflite` |
| reader | reads all wheels of the 48 x 320 cut at once | 463,781 parameters, 631 KB int8 `.tflite` |

The number of wheels is not configured: the reader works it out (up to 10).

**Status: research project.** The models run on a PC. ESP-DL (`.espdl`) and TensorFlow Lite exports
exist. Only the TFLite reader **has been run on a chip**: about 0.9 s per inference on one ESP32-S3
([measurements](docs/deployment.md#measured-on-an-esp32-s3)). The trained models are in [models/](models/README.md);
the training data is not part of this repository.

## Accuracy

Whole readings exactly right, float32 reader, on 100 Kaggle water-meter photos with no copy found in
the training data: **68.0%** (mean of three training seeds: 60, 75, 69%). With the counter outline
drawn by hand instead of found: 74.3%. With so few photos the 95% range is about 9 points either way.
More test sets, int8 figures and known limits: [docs/results.md](docs/results.md).

The reader now in `models/` is a later, digit-only one without this test: see
[models/README.md](models/README.md).

## Sample

Five Kaggle test photos picked at random (fixed seed) from those with no copy found in the training
data: the photo, the strip the reader was given, and its reading. All five happen to be right; over the
whole test set about two in three are (see above). Two are flagged `check` although correct.

<img src="docs/images/samples.png" alt="Five water meter photos with the cut-out counter, the model's reading and the true value" width="700">

Made with `docker compose run --rm meternet python tools/demo.py`, which writes
`work/demo/samples.png`.

Photos: [Yandex Toloka water meters dataset](https://www.kaggle.com/datasets/tapakah68/yandextoloka-water-meters-dataset),
[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/), resized and cropped here. The
MIT/Apache licences of this repository do not cover this image.

## Quick start

Needs Docker with an NVIDIA GPU. The published [models](models/README.md) are used unless you have trained
your own (see [Getting started](docs/getting-started.md)).

```
docker compose build
docker compose run --rm meternet python tools/read.py work/photos
```

One line per photo: black wheels then red wheels, no decimal point. `check` after the digits means the
reader was unsure. A line without it can still be wrong.

## Documentation

| page | contents |
|---|---|
| [Getting started](docs/getting-started.md) | setup, reading photos, training |
| [How it works](docs/model.md) | the three networks and the decoding rules |
| [Data](docs/data.md) | sources, licences, folder layout |
| [Results](docs/results.md) | accuracy, quantization, limits |
| [Deployment](docs/deployment.md) | ESP-DL and TensorFlow Lite export, what the firmware must do |
| [Scripts](docs/tools.md) | what each file in `tools/` does |

## Layout

```
tools/     training, evaluation, export and reading scripts
docker/    images for training (GPU) and TFLite conversion (CPU)
docs/      documentation
data/      datasets (not in the repository)
work/      prepared data, trained models, results (not in the repository)
models/    trained finder, up/down and reader (PyTorch, ONNX, TFLite, ESP-DL)
teachers/  per-digit models (100 and 10 classes), used to label the own captures
```

## Licence

Licensed under either of [Apache License 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT), at your
option.

Unless you state otherwise, any contribution you intentionally submit for inclusion in this work, as
defined in the Apache-2.0 licence, is dual licensed as above, without any additional terms or
conditions.

The licence does not cover the datasets, which keep their own terms (see [Data](docs/data.md)), or the
models in [teachers/](teachers/README.md), which come from
[digit_recognizer](https://github.com/nliaudat/digit_recognizer) under Apache-2.0.
