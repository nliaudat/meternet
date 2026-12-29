# Scripts

Everything is in `tools/` and runs inside the `meternet` container unless noted. Each script's header
says more.

## Use

| script | does |
|---|---|
| `read.py` | photo to reading |
| `demo.py` | draws the sample sheet in the README from 5 random Kaggle test photos |

## Data and labels

| script | does |
|---|---|
| `captures.py` | loads the own captures (shared code) |
| `check_teachers.py` | compares all teachers and checks their preprocessing |
| `check_labels.py` | compares the labelled wheels of every set under `data/train/` with the 10-class teachers |
| `export_wheels.py` | saves those wheels as single-digit sets in `data/digits/`, after `check_labels.py` |
| `reread.py` | re-reads every capture with all teachers |
| `teachers.py` | finds the teacher models (shared code) |
| `clean_labels.py` | turns the teachers' outputs into labels using time order |
| `unify.py` | writes every dataset's labels in one format (run on the host) |
| `prepare.py` | cuts every source into counter windows, from those labels |
| `find_test_copies.py` | lists training photos that copy test photos |
| `dryad_judge.py`, `dryad_clean.py` | find and set aside wrong wheel labels |
| `dryad_cells.py`, `window_cells.py` | cut windows into single wheels for the older per-digit project |

## Models and training

| script | does |
|---|---|
| `model.py` | the reader network |
| `train.py` | trains the reader |
| `finder.py` | older mask finder; prepares the finder photos |
| `finder_box.py` | trains and tests the current finder |
| `updown.py` | trains the up/down network |
| `reading.py` | wheel positions to digits (shared code) |
| `run_all.py` | labels, prepares and trains in one go |

## Evaluation and export

| script | does |
|---|---|
| `dev_eval.py` | scores readers on the development photos (needs files from earlier work in `work/`) |
| `baseline_perdigit.py` | the older per-digit method on the same windows |
| `quantize.py` | int8 export for ESP-DL |
| `qat.py` | quantization-aware training (experimental; needs files from earlier work in `work/`) |
| `tflite_data.py`, `tflite_export.py`, `tflite_chain.py` | TensorFlow Lite export and checks |
| `tflite_reader.py` | the reader as a uint8 `.tflite` for the ESP32 firmware, with test vectors |

## Lists kept with the code

| file | holds |
|---|---|
| `test_copies.txt` | training files left out as test copies |
| `kaggle_clean.txt` | test photos with no copy found |
| `kaggle_bad_outlines.txt` | misplaced counter outlines |
| `dryad_orientation.csv`, `dryad_bad_windows.csv` | Dryad orientation and bad labels |
| `ufpr_lcd_rows.csv`, `ufpr_not_wheels.txt` | UFPR windows that are not wheels |
