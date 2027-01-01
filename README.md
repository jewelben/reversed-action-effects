# Reversed Action Effects in Driving World Models

[Paper](https://arxiv.org/abs/2612.50937) · [Project page](https://jewelben.vercel.app/reversed-action-effects) · [Tool](https://github.com/jewelben/DriveEffect) · [Code](https://github.com/jewelben/reversed-action-effects) · [Data](https://huggingface.co/datasets/jewelben/DriveEffect)

![Problem: a world model trained on an expert driver imagines that braking harder reduces the gap to the car ahead. Cause: the expert brakes when it closes in fast, which a single frame only partly shows. Fix: strong noise on the actions and visible motion together correct the sign](teaser.png)

A world model that is trained on expert drivers can learn the effect of an action with the wrong sign: it predicts that braking harder reduces the gap to the car ahead.
The expert brakes when it closes in on the car ahead. A single frame only partly shows this closing speed, so the model attributes its effect to the action.
Noise on the actions of the expert and visible motion correct the sign together, but neither does so reliably alone.

This repository repeats the results of the paper: our highway simulator, the training and evaluation of both types of world model, planning, the regression on recorded driving, and the
experiment with noise on recorded drives of highD.

| To … | use |
|---|---|
| test your own world model, or check a dataset before training | [the tool DriveEffect](https://github.com/jewelben/DriveEffect) |
| repeat the results of the paper | **the code, this repository** |
| train on our drives, or download our models | [the dataset on Hugging Face](https://huggingface.co/datasets/jewelben/DriveEffect) |

## Install

Python 3.10 or newer, tested on Linux. This is enough for our published models and drives:

```bash
git clone https://github.com/jewelben/reversed-action-effects
cd reversed-action-effects
pip install .
```

On Linux, this downloads 3 GB, since PyTorch comes with the NVIDIA libraries. Without a GPU, install the smaller CPU version of PyTorch before `pip install .`:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Our published models and drives need a free Hugging Face account. Accept the terms once on the [dataset page](https://huggingface.co/datasets/jewelben/DriveEffect), then log in with `hf auth login`. The first look below and the tests do not need it.

Downloads go to the cache of Hugging Face (`HF_HOME`), and the unpacked training images to `~/.cache/driveeffect` (1.7 GB for each seed and training data, `XDG_CACHE_HOME`). If you already have the files,
set `DRIVEEFFECT_DATA` to their folder.

| Also needed for | Install |
|---|---|
| `simulate.py`, `planning.py` | `pip install ".[simulate]"`, which needs a C compiler. If it stops on Linux at the package `noise` with "No such file or directory: 'clang'", use `CC=gcc pip install ".[simulate]"` |
| `highd.py`, `recorded.py` | `pip install ".[recorded]"` |
| the tests | `pip install ".[simulate,recorded,test]"`, then `pytest` in this folder. They take about 8 minutes on 4 cores |

## A first look, without a GPU

This needs the simulator (`pip install ".[simulate]"`, see above). Simulate a few drives of the expert, once without and once with noise (about ten minutes each on 4 cores, half a minute on 32):

```bash
python simulate.py train --data expert --transitions 5000 --out data/small-expert
python simulate.py train --data noise --transitions 5000 --out data/small-noise
```

Then read the gap to the car ahead from the images, and let a regression find the effect of the acceleration on it. Run this in the folder of the repository, since it uses `drives.py`:

```python
import numpy as np
from driveeffect import check_dataset, measure_gap
from drives import load

for name in ("data/small-expert", "data/small-noise"):
    d = load(name)
    gap = measure_gap(d["images"])[0]
    gaps = np.column_stack([gap[d["before"]], gap[d["after"]]])     # two steps ago, one step ago, now, and one step later
    same_car = (np.abs(np.diff(gaps)) < 8).all(1)
    print(name, check_dataset(gaps[same_car], d["actions"][same_car, -1, 0], d["drive"][same_car]), sep="\n")
```

```
data/small-expert
single frame   -10.62 [-13.46, -9.18]  reversed
three frames    -3.20 [-4.16, -0.39]  reversed
3648 moments of 64 drives, steps of 0.5 s
data/small-noise
single frame    -0.21 [-0.30, -0.13]  reversed
three frames     0.83 [0.76, 0.91]  correct sign
3220 moments of 62 drives, steps of 0.5 s
```

These are effects divided by the true effect: 1 is correct, 0 means no effect on average, and below 0 the effect is reversed.

## Table 1, in three ways

| | What happens | You need | Time per model | All models |
|---|---|---|---|---|
| 1 | **Test our published models** | 6 GB of downloads. A GPU with 6 GB for the models that generate images | Predicts latents: less than a minute per model on a GPU, five minutes on 12 CPU cores. Generates images: 25 minutes | 13 hours, or half an hour for the 36 that predict latents |
| 2 | **Train on our published drives** | 1 GB of downloads per seed and training data, a GPU with 8 GB. For the rows with bursts also the simulator | Predicts latents: 45 minutes for the encoder, 7 for each predictor on it. Generates images: 25 minutes. Then the test, as in the first way | 32 hours |
| 3 | **Simulate and train everything** | The same, and the simulator | Also a few minutes per seed for the drives on 32 cores. The test states take 5 minutes per seed on 128 threads and more than 15 on 18 | 60 hours, and the simulation |

The times per model are for an RTX PRO 5000 that runs two jobs at once, and the last column adds them up, one model after the other. These commands print what has to be run:

```bash
python table1.py commands --published models      # 1: 66 models, without bursts
python table1.py commands --published drives      # 2: 54 models, seeds 1 to 3
python table1.py commands                         # 3: 99 models
python table1.py                                  # the table of 2 or 3 from all results so far, next to the values of the paper
python table1.py --published models               # the same for 1
```

The table can also be printed before any run, and then only shows the values of the paper. To run the commands one after the other, add `| bash`. In half an hour on a GPU, this tests all our
models that predict latents:

```bash
python table1.py commands --published models | grep latent | bash
```

`--seeds 1 2` only takes two models for each row, the smallest number with an interval. `evaluate.py --states 20` is a quick look, and the table leaves out such results.

### 1. Test a published model

```bash
python evaluate.py hub:latent-noise-both-1 --test hub      # {latent, image}-{expert, noise}-{one, frames, both}-{seed}
```

```
latent-noise-both-1
  after 0.5 s: AER 0.57 [0.45, 0.70], ceiling 0.62: correct sign
  after 2.5 s: AER 0.58 [0.48, 0.68], ceiling 0.74: correct sign
```

AER is the action-effect ratio, the imagined effect divided by the true one, with its 95% interval over the test drives. The ceiling is the same ratio for the real later images, and shows how well
the gap can be read from this model. Below 0.5 after 0.5 s, or 0.7 after 2.5 s, the effect is not interpreted.

`one` is a single frame, `frames` are three frames, and `both` are three frames and the previous actions. Each model is tested on the states of its own seed, as in the paper. Models that generate images start
from random noise, so the last digit can differ.

### 2. Train on the published drives

```bash
# predicts latents: first the encoder with a single frame, then a predictor that sees three frames and the previous actions
python train_latents.py --data hub:noise:1 --seed 1 --out models/latent-noise-one-1.pt
python train_latents.py --data hub:noise:1 --seed 1 --inputs both --encoder models/latent-noise-one-1.pt --out models/latent-noise-both-1.pt

# generates images
python train_images.py --data hub:noise:1 --seed 1 --inputs both --out models/image-noise-both-1.pt

python evaluate.py models/latent-noise-both-1.pt --test hub
python evaluate.py models/image-noise-both-1.pt --test hub
```

Drives without noise are `hub:expert:1`, and the seeds are 1, 2 and 3. We trained seeds 1 to 3 of Table 1 and of the highD rows of Table 2 again with this code, and the mean effects
have the same signs as in the paper. Single models differ from ours about as much as two seeds do.

### 3. Simulate everything

```bash
python simulate.py train --data noise --seed 1 --out data/noise-1      # then --data data/noise-1 instead of hub:noise:1
python simulate.py test --seed 1 --out data/test-1                     # then --test data/test-1 instead of --test hub
```

The drives, images and test states are the same as in the paper.

## All results

| Result | Program |
|---|---|
| Table 1 | `simulate.py`, `train_latents.py`, `train_images.py`, `evaluate.py`, see above |
| Noise levels, Fig. 2 | `simulate.py train --data noise --noise 0.11`, `0.43`, `0.86` or `2.14` (m/s²), or `--data burst` |
| Planning, Sec. 7 | `planning.py`, with our published models that predict latents and 40 starts for each of 5 seeds, 10 minutes with 56 processes. `--goal 48` uses a goal at which short gaps are rare. `--models hub:image-noise-both-{seed}` uses the models that generate images, 13 minutes for each seed on our GPU. The models trained with bursts are not published |
| Planning with all 345 models, also on recorded highD drives | [results](results/README.md#planning): AER, prediction error, crashes and gap error of every model, part of version 2 of the paper (January 2027). The code for highD is not included |
| Regression on recorded driving, Fig. 3 | `recorded.py` for highD, NGSIM, nuScenes, Argoverse 2 and MAN TruckScenes, less than two minutes each |
| World models on highD, Table 2 | `highd.py` instead of `simulate.py`, with `--noise 0` or `2.14`. All models that predict latents use the encoder trained without noise |
| Other drivers, Appendix D.4 | [results](results/README.md): every model, also after five steps and on the test states of our expert. The code is not included |
| Other sensors and training data, Appendix H | [results](results/README.md): the numbers of all 28 settings, and of three further comparisons that the paper only summarizes. Their code is not included |

Every program explains its options with `--help`, and `planning.py` and `recorded.py` print the values of the paper next to their own. No recorded driving is included. highD has to be
[requested](https://levelxdata.com/highd-dataset), and must be kept to yourself together with everything made from it.
The evaluation only interprets an effect if the gap can be read accurately enough. In the paper, this limit applies to the mean over the seeds, and a single model can be slightly below it.

**No code in this repository for:** the regression on comma2k19, TruckDrive, ROADWork4D and nuPlan, world models on NGSIM and on camera images, CARLA, other drivers, sensors and step lengths, larger models,
noise in only a part of the drives, random driving, and planning on recorded drives. The paper describes their settings in the appendix.

## Citation

```bibtex
@misc{benny2026driveeffect,
  author = {Benny, Jewel},
  title  = {Reversed Action Effects in Driving World Models},
  year   = {2026},
  eprint = {2612.50937},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  url    = {https://arxiv.org/abs/2612.50937}
}
```

## License

MIT. The model that predicts latents is [LeWorldModel](https://github.com/lucas-maes/le-wm) (MIT, see `LICENSE-le-wm`), and the simulator is based on [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv) (MIT).
