# Getting started

## Requirements

- Docker with Compose
- An NVIDIA GPU that Docker can use (the `meternet` service reserves one)

```
docker compose build
```

## Read photos

`tools/read.py` needs three models. It takes your own training run if there is one, and otherwise the
published weights in [models/](../models/README.md).

| model | your own run | made by |
|---|---|---|
| finder | `work/runs/finder_clean_s2/last.pt` | `tools/finder_box.py` |
| up/down | `work/runs/updown/last.pt` | `tools/updown.py` |
| reader | `work/runs/attention_clean_s1/last.pt` | `tools/train.py` |

Put photos in `work/photos/`, then:

```
docker compose run --rm meternet python tools/read.py work/photos
```

For a folder elsewhere, mount it:

```
docker compose run --rm -v C:/my/photos:/photos:ro meternet python tools/read.py /photos
```

| option | effect |
|---|---|
| `--nearest` | round a part-way last wheel to the closest digit (default: the lower digit) |
| `--cuts work/cuts` | also save the strip the reader was given |
| `--finder`, `--reader` | use other model files |

## Train

**The training data is not all public.** `train.py` needs windows from the author's own meter captures
(15% of the training mix, and the `own_recent` validation set). Without them the pipeline does not run
unchanged: you need your own captures in the same format, or you have to edit `tools/prepare.py` and
`tools/train.py`.

Fetch the datasets into `data/` first ([Data](data.md)). `METERNET_DATA` can point the container at
another folder. Then, in this order:

1. Label the own captures (needs the [teacher models](../teachers/README.md) in `teachers/`;
   `tools/check_teachers.py` compares them):

   ```
   docker compose run --rm meternet python tools/reread.py
   docker compose run --rm meternet python tools/clean_labels.py
   ```

2. Write every dataset's labels in one format ([Label format](label_format.md)), then cut every source into counter windows (`work/prepared/`):

   ```
   docker compose run --rm meternet python tools/unify.py
   docker compose run --rm meternet python tools/prepare.py
   ```

3. Train the reader:

   ```
   docker compose run --rm meternet python tools/train.py --name attention_clean_s1 --seed 1 --loose 0.5
   ```

4. Prepare the finder photos (this also trains the older mask finder), then train the finder:

   ```
   docker compose run --rm meternet python tools/finder.py
   docker compose run --rm meternet python tools/finder_box.py train finder_clean_s2 --seed 2 --longer 1.6 --shine 0.3
   ```

   `finder.py` ends by scoring its finder on the Kaggle test photos. The readings are scored only if the
   reader of step 3 is there; the box overlap is reported either way.

5. Train the up/down network:

   ```
   docker compose run --rm meternet python tools/updown.py
   ```

`tools/run_all.py` runs steps 1 to 3 in one go, but trains without `--loose 0.5` into
`work/runs/attention/`.

`train.py --compile` runs the training step's model through `torch.compile`. It adds a start-up delay
(40 s on CPU, 2 to 5 min on an RTX 4060). In a step benchmark it made settled GPU steps about 1.3 times
faster and left CPU steps unchanged; the GPU was shared with another training, and the gain on a whole
run has not been measured.

`train.py --head conv` trains the plain convolution reader instead of the attention one.

Outputs go to `work/`. The original files in `data/` are never changed; `unify.py` writes `labels.jsonl` next to them.
