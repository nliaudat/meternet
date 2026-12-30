# Data

No dataset is included in this repository. Several cannot be redistributed. Get your own copies, check
their current terms, and place them in these folders under `data/`.

The licences below are what the downloaded copies state, or what was noted when they were collected.
"Not recorded" means nobody has checked: do not assume it is free to use.

## Training

| folder | source | licence |
|---|---|---|
| `train/real_integra_data_collector` | the author's own captures, 120,621 windows from two meters | private, not published |
| `train/d1_640x480`, `d3_1024x1024`, `d5_640x640`, `d7`, `pwa.v1i.tensorflow`, `water-meter-detection.v1i.tensorflow`, `digital_meter_water` | Roboflow Universe projects, listed below | CC BY 4.0 and MIT |
| `train/lquintero07` | [water-meter-test](https://universe.roboflow.com/lquintero07/water-meter-test) | MIT |
| `train/dryad_wordwheel` | [doi:10.5061/dryad.7d7wm3860](https://datadryad.org/dataset/doi:10.5061/dryad.7d7wm3860), detection and recognition parts, with the label patch | Dryad publishes under CC0; check the record |

Roboflow projects:
[dataset5](https://universe.roboflow.com/new-workspace-2wuu1/dataset5-6kpye),
[OCR_V3](https://universe.roboflow.com/ocr-gjplg/ocr_v3),
[water-meter-detection (thanhdatrobot)](https://universe.roboflow.com/thanhdatrobot/water-meter-detection-qtykq),
[water-meter-detection (trung17)](https://universe.roboflow.com/trung17/water-meter-detection-acmux-jxuls),
[utility-meter-reading](https://universe.roboflow.com/iitcnr/utility-meter-reading-dataset-for-automatic-reading-yolo),
[pwa](https://universe.roboflow.com/pwa/pwa),
[digital meter water](https://universe.roboflow.com/seeed-studio-dbk14/digital-meter-water) (MIT).

`digital_meter_water` (the download of that name, v5) is, despite its name, 3,071 photos of mechanical 5-wheel
meters, nearly all one model. It was left out until 2026-12-28. `tools/unify.py` treats it apart: an `N` box is a
wheel between two digits (no value), two boxes on one wheel are merged, a boxed `H` left of the counter is dropped,
and every photo is taken as upright. It adds photos to the finder too.

Two later downloads are not kept, because their photos were already
held (compared by name and picture on 2026-12-28):
[water-meter-yfzw4](https://universe.roboflow.com/water-meter-yfzw4/water-meter-dataset) v3 (4 new photos of
8,978) and [unilogic](https://universe.roboflow.com/unilogic/ocr-meter-reading) v2 (none), both CC BY 4.0.

## Prepared windows are reused

`prepare.py` keeps every window it cuts beside its source, in `data/train/<set>/prepared/window_56x352/`
(`windows.bin` and one line per window in `keys.txt`). The next run cuts only pictures that are new or
whose file size, turn or counter corners changed; labels are read afresh each time. Delete a set's
`prepared/` folder to cut it again, for instance after changing the cutting code. Run one preparation at
a time. The finder and detector preparations still keep their own files in `work/prepared/`.

## Single wheels

The single-wheel crops behind the synthetic strips are not under `data/`. They are the `datasets/` folder of
[nliaudat/digit_recognizer](https://github.com/nliaudat/digit_recognizer), read only. Clone it and put its
path in a file `.env` next to `compose.yaml` (not committed):

```
METERNET_DIGITS=C:/path/to/digit_recognizer/datasets
```

Every folder's `labels_10.txt` (digits 0-9) is used; a folder with only `labels_100.txt` is converted by the
same rule, from .7 of the way the next digit. Every labelled image counts the same: hand-collected wheels, hard cases, their `static_augmentation*` copies,
and wheels cut from the training splits of SCUT-WMN, the Dryad set and UFPR-AMR.
`python tools/prepare.py --crops-only` rebuilds them. Licences are those of each set in that repository;
**UFPR-AMR is for non-commercial research only.**

Models trained before 2026-12-29 used five of these sets, labelled by file name.

WMeter5K windows follow the same .7 rule for their last wheel since 2026-12-29: 167 of the 920 training and
39 of the 235 test labels moved to the next digit. WMeter5K scores from before are not comparable.

## The split

All sets are under `data/train/`; the split is made by the training code, not by folders. `train.held` keeps
one photograph in ten (for badger-55, one day in ten) out of the reader and up/down training, chosen from
its name, and `train.py` scores the reader on them at the end (`public_held`). The newest 10% of the own
captures (`own_recent`) and the two Dryad test sets are held out too.

The single-wheel crops are not split: some come from the same meters as held-out windows.

`prepare.py` still writes `test_kaggle`, `test_scut` and `test_wmeter`, and other scripts still score them,
but nine tenths of those are trained on: their scores show memory, not accuracy. The published weights and
the figures in `results.md` date from before this.

| folder | source | licence | what trains |
|---|---|---|---|
| `train/kaggle_toloka` | [Yandex Toloka water meters](https://www.kaggle.com/datasets/tapakah68/yandextoloka-water-meters-dataset) | CC BY-NC-ND 4.0 | the labelled wheels of each window |
| `train/scut_wmn` | [SCUT-WMN](https://github.com/HCIILAB/Water-Meter-Number-DataSet) | not recorded | all windows |
| `train/WMeter5K` | WMeter5K | none stated | all windows, from `label_shuffle.txt` (`python tools/shuffle_wmeter.py`) |
| `train/badger55` | badger-55 | CC BY 4.0 | the full frames, and the single-wheel crops |
| `train/UFPR-AMR` | UFPR-AMR | non-commercial | counter windows, from `extracted_digits/` |

`UFPR-AMR/extracted_digits` holds the same 2,000 windows as JPEG files, named by their reading (plus the row number on repeats), so they can
be looked at; training and `tools/window_cells.py` read these, not the parquet files.

badger-55 is one meter seen by one camera. Its frames are cut at a fixed place, moved to follow the camera,
and labelled only on the wheels a person checked (`truth_known`), from the wheel angle by the .7 rule. The
digits the dataset took from the meter's radio are sometimes wrong, so those wheels are left unlabelled.

The finder does not train on badger-55, SCUT-WMN, WMeter5K or the Kaggle photos.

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
