# Data

No dataset is included in this repository. Several cannot be redistributed. Get your own copies, check
their current terms, and place them in these folders under `data/`.

The licences below are what the downloaded copies state, or what was noted when they were collected.
"Not recorded" means nobody has checked: do not assume it is free to use.

## Training

| folder | source | licence |
|---|---|---|
| `train/real_integra_data_collector` | the author's own captures, 120,621 windows from two meters | private, not published |
| `train/roboflow` | Roboflow Universe projects, listed below | CC BY 4.0 and MIT |
| `train/lquintero07` | [water-meter-test](https://universe.roboflow.com/lquintero07/water-meter-test) | MIT |
| `train/dryad_wordwheel` | [doi:10.5061/dryad.7d7wm3860](https://datadryad.org/dataset/doi:10.5061/dryad.7d7wm3860), detection and recognition parts, with the label patch | Dryad publishes under CC0; check the record |
| `train/Tenth-of-step-of-a-meter-digit` | [haverland/Tenth-of-step-of-a-meter-digit](https://github.com/haverland/Tenth-of-step-of-a-meter-digit) | not recorded |
| `train/real_integra`, `train/GWF_watermeter` | single-wheel crops from the older per-digit project | not recorded |
| `train/real_integra_bad_predictions`, `train/failed_predictions_100` | hard single wheels from the same project | private |

Roboflow projects:
[dataset5](https://universe.roboflow.com/new-workspace-2wuu1/dataset5-6kpye),
[OCR_V3](https://universe.roboflow.com/ocr-gjplg/ocr_v3),
[water-meter-detection (thanhdatrobot)](https://universe.roboflow.com/thanhdatrobot/water-meter-detection-qtykq),
[water-meter-detection (trung17)](https://universe.roboflow.com/trung17/water-meter-detection-acmux-jxuls),
[utility-meter-reading](https://universe.roboflow.com/iitcnr/utility-meter-reading-dataset-for-automatic-reading-yolo),
[pwa](https://universe.roboflow.com/pwa/pwa),
[digital meter water](https://universe.roboflow.com/seeed-studio-dbk14/digital-meter-water) (MIT; skipped
by the code, as these are not wheels).

## Test, and partly training

| folder | source | licence | use |
|---|---|---|---|
| `test/kaggle_toloka` | [Yandex Toloka water meters](https://www.kaggle.com/datasets/tapakah68/yandextoloka-water-meters-dataset) | CC BY-NC-ND 4.0 | test only |
| `test/scut_wmn` | [SCUT-WMN](https://github.com/HCIILAB/Water-Meter-Number-DataSet) | not recorded | **its training split is trained on**; the rest is test |
| `test/wmeter5k/WMeter5K` | WMeter5K | none stated; treated as private use only | **its training split is trained on**; the rest is test |
| `test/badger55` | badger-55 | CC BY 4.0 | copied for testing; `prepare.py` does not use it |

## Research only

| folder | source | licence |
|---|---|---|
| `research_only/UFPR-AMR` | UFPR-AMR | non-commercial |

`prepare.py` puts UFPR-AMR windows into the training file, and the default `v2` mix leaves them out. The
first training runs (mix `v1`) did train on them.

## Before using trained weights

The current reader trained on the SCUT-WMN and WMeter5K training splits, and on the author's private
captures. Check that those terms allow what you plan to do with a model, above all before publishing
weights or using them commercially.

## Test copies in training data

The Roboflow sets contain copies of Kaggle test photos, often rotated or renamed. Early Kaggle scores
were much too high because of this. `tools/find_test_copies.py` writes `tools/test_copies.txt` (training
files to leave out) and `tools/kaggle_clean.txt` (test photos with no copy found). Two independent
searches found none of the 100 scored photos in training, but **no search can prove a copy is absent**.
If you add a dataset, run the search again.
