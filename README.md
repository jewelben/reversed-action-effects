# Reversed Action Effects in Driving World Models

![Problem: a world model trained on an expert driver imagines that braking harder reduces the gap to the car ahead. Cause: the expert brakes when it closes in fast, which a single frame only partly shows. Fix: strong noise on the actions and visible motion together correct the sign](teaser.png)

Code of the paper. [Project page](https://jewelben.vercel.app/reversed-action-effects) · [Tool to test your own world model](https://github.com/jewelben/driving-action-effect) · [Data and models](https://huggingface.co/datasets/jewelben/driving-action-effect)

A world model that is trained on expert drivers can learn the effect of an action with the wrong sign: it predicts that braking harder reduces the gap to the car ahead.
The expert brakes when it closes in on the car ahead. A single frame only partly shows this closing speed, so the model attributes its effect to the action.
Noise on the actions of the expert and visible motion correct the sign together, but neither does so reliably alone.

This repository contains our highway simulator, the training of both types of world model, their evaluation, and the experiment with noise on recorded drives of highD.

## Install

Python 3.10 or newer and a C compiler, which a dependency of the simulator needs:

```bash
git clone https://github.com/jewelben/reversed-action-effects
cd reversed-action-effects
pip install .
```

If this stops at the package `noise` with "No such file or directory: 'clang'", use `CC=gcc pip install .`.

## A first look, without a GPU

Simulate a few drives of the expert, once without and once with noise (one to three minutes each):

```bash
python simulate.py train --data expert --transitions 5000 --out data/small-expert
python simulate.py train --data noise --transitions 5000 --out data/small-noise
```

Then read the gap to the car ahead from the images, and let a regression find the effect of the acceleration on it:

```python
import numpy as np
from driving_action_effect import check_dataset, measure_gap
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

These are effects divided by the true effect: 1 is correct, 0 means no effect, and below 0 the effect is reversed.

## The results of the paper

One model of each type, trained with noise, three frames and the previous actions. Training needs a GPU with 8 GB:

```bash
python simulate.py train --data noise --seed 1 --out data/noise-1
python simulate.py test --seed 1 --out data/test-1

# predicts latents: first the encoder with a single frame, then a predictor that sees three frames and the previous actions
python train_latents.py --data data/noise-1 --seed 1 --out models/noise-one-1.pt
python train_latents.py --data data/noise-1 --seed 1 --inputs both --encoder models/noise-one-1.pt --out models/noise-both-1.pt

# generates images
python train_images.py --data data/noise-1 --seed 1 --inputs both --out models/image-noise-both-1.pt

python evaluate.py models/noise-both-1.pt --test data/test-1
python evaluate.py models/image-noise-both-1.pt --test data/test-1
```

| Result | What to change |
|---|---|
| Table 1 | `--data expert`, `noise` or `burst` for the drives, `--inputs one`, `frames` or `both` for the models, seeds 1 to 5 (1 to 8 for latents and a single frame) |
| Noise levels, Fig. 2 | `simulate.py train --data noise --noise 0.11`, `0.43`, `0.86` or `2.14` (m/s²), or `--data burst` |
| highD, Table 2 | `highd.py` instead of `simulate.py`, with `--noise 0` or `2.14`. All models that predict latents use the encoder trained without noise |

Every program explains its options with `--help`. highD is not included: [request it](https://levelxdata.com/highd-dataset) and keep it, and everything made from it, to yourself.
The drives, images and test states are the same as in the paper. We trained seeds 1 to 3 of Table 1 and of the highD rows of Table 2 again with this code, and the mean effects have the same signs as in the paper. Single models differ from ours about as much as two seeds do.
The evaluation only interprets an effect if the gap can be read accurately enough. In the paper, this limit applies to the mean over the seeds, and a single model can be slightly below it.

**Not in this repository:** the other recorded datasets, CARLA, planning, other sensors and step lengths, larger models, noise in only a part of the drives, and random driving. The paper describes their settings in the appendix.

## Citation

```bibtex
@misc{benny2027reversed,
  author = {Benny, Jewel and Mishra, Romala},
  title  = {Reversed Action Effects in Driving World Models},
  year   = {2027}
}
```

## License

MIT. The model that predicts latents is [LeWorldModel](https://github.com/lucas-maes/le-wm) (MIT, see `LICENSE-le-wm`), and the simulator is based on [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv) (MIT).
