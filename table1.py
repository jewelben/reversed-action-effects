"""Table 1 of the paper: the commands that lead to it, and the table from the results.

    python table1.py commands --published models      # test our published models: no training, the rows with bursts are missing
    python table1.py commands --published drives      # train on our published drives, seeds 1 to 3. Bursts are simulated
    python table1.py commands                         # simulate and train everything
    python table1.py                                  # the table, from the .json files that evaluate.py has written to models/, next to the values of the paper
    python table1.py --published models               # the same for our published models, from models/published/

"commands" only prints. To run them one after the other: python table1.py commands | bash. On a cluster, lines between two comments can run at the
same time. With --seeds 1 2, two models are trained for each row instead of 5 or 8, the smallest number with an interval.
"""
import argparse
import json
from pathlib import Path

from drives import STEPS

DATA = {"expert": "expert drives", "noise": "with noise", "burst": "with bursts"}
SEEN = {"one": "single frame", "frames": "three frames", "both": "three frames + actions"}
KINDS = {"latent": "predicts latents", "image": "generates images"}
PAPER = {  # mean over the seeds and half width of its 95% interval, after 0.5 s and 2.5 s
    "latent-expert-one": ((-14.2, 3.1), (-2.40, 0.37)),
    "latent-expert-frames": ((-10.3, 1.5), (-2.24, 0.26)),
    "latent-expert-both": ((-13.6, 2.2), (-2.49, 0.33)),
    "latent-noise-one": ((-0.17, 0.05), (-0.03, 0.01)),
    "latent-noise-frames": ((0.37, 0.13), (0.17, 0.03)),
    "latent-noise-both": ((0.58, 0.13), (0.62, 0.04)),
    "latent-burst-one": ((0.40, 0.13), (0.11, 0.01)),
    "latent-burst-frames": ((0.80, 0.11), (0.29, 0.02)),
    "latent-burst-both": ((0.90, 0.08), (-0.27, 0.17)),
    "image-expert-one": ((-17.5, 1.2), (-2.99, 0.21)),
    "image-expert-frames": ((0.83, 0.11), (0.68, 0.08)),
    "image-expert-both": ((0.87, 0.16), (0.83, 0.12)),
    "image-noise-one": ((-0.08, 0.03), (-0.02, 0.01)),
    "image-noise-frames": ((0.99, 0.02), (0.78, 0.02)),
    "image-noise-both": ((1.05, 0.01), (1.01, 0.00)),
    "image-burst-one": ((0.88, 0.04), (0.16, 0.01)),
    "image-burst-frames": ((1.05, 0.01), (0.72, 0.03)),
    "image-burst-both": ((1.05, 0.01), (1.00, 0.03)),
}


def seeds(kind, seen):
    return range(1, 9) if (kind, seen) == ("latent", "one") else range(1, 6)


def models(published, wanted):
    """(kind, data, seen, seed) of every model."""
    for kind in KINDS:
        for data in DATA:
            for seen in SEEN:
                for seed in seeds(kind, seen):
                    if (wanted is None or seed in wanted) and not (published == "models" and data == "burst") and not (published == "drives" and seed > 3):
                        yield kind, data, seen, seed


def commands(published, wanted):
    chosen = list(models(published, wanted))
    if published == "models":
        print("# evaluation")
        for kind, data, seen, seed in chosen:
            print(f"python evaluate.py hub:{kind}-{data}-{seen}-{seed} --test hub")
        return
    if not published:
        print("# test states")
        for seed in sorted({m[3] for m in chosen}):
            print(f"python simulate.py test --seed {seed} --out data/test-{seed}")

    def drives(data, seed):
        return f"hub:{data}:{seed}" if published == "drives" and data != "burst" else f"data/{data}-{seed}"
    print("# drives")
    for data, seed in dict.fromkeys((m[1], m[3]) for m in chosen):
        if not drives(data, seed).startswith("hub"):
            print(f"python simulate.py train --data {data} --seed {seed} --out data/{data}-{seed}")
    print("# models with their own encoder")
    for kind, data, seen, seed in chosen:
        if kind == "image" or seen == "one":
            print(f"python train_{'images' if kind == 'image' else 'latents'}.py --data {drives(data, seed)} --inputs {seen} --seed {seed} --out models/{kind}-{data}-{seen}-{seed}.pt")
    print("# models on the encoders from before")
    for kind, data, seen, seed in chosen:
        if kind == "latent" and seen != "one":
            print(f"python train_latents.py --data {drives(data, seed)} --inputs {seen} --seed {seed} --encoder models/latent-{data}-one-{seed}.pt --out models/latent-{data}-{seen}-{seed}.pt")
    print("# evaluation")
    for kind, data, seen, seed in chosen:
        print(f"python evaluate.py models/{kind}-{data}-{seen}-{seed}.pt --test {'hub' if published else f'data/test-{seed}'}")


def complete(file):
    """Whether a result was measured on all test states, for a model that was trained for all steps."""
    d = json.loads(file.read_text(encoding="utf-8"))
    return all((e.get("states") or 300) >= 300 for e in d["effects"].values()) and d["about"].get("trained_steps", STEPS) >= STEPS


def table(folder):
    from driveeffect import load, over_seeds

    def cell(mean, half=None):
        digits = 1 if abs(mean) >= 10 else 2
        return f"{mean:6.{digits}f}" + ("" if half is None else f" ± {half:.{digits}f}")
    print(f"{'':58s} {'after 0.5 s':>14s} {'(paper)':>16s}  {'after 2.5 s':>14s} {'(paper)':>16s}   seeds")
    for name, paper in PAPER.items():
        kind, data, seen = name.split("-")
        there = [f for s in seeds(kind, seen) if (f := folder / f"{name}-{s}.json").exists()]
        files = [f for f in there if complete(f)]
        found = over_seeds(files) if len(files) > 1 else load(files[0]) if files else {}
        cells, notes = [], [f"({len(there) - len(files)} left out: fewer than 300 test states or {STEPS:,} training steps)"] if len(files) < len(there) else []
        for steps, known in zip((1, 5), paper):
            own = found.get(steps)
            mine = "-" if own is None else cell(own.mean, own.interval[1] - own.mean) if len(files) > 1 else cell(own.ratio)
            cells.append(f"{mine:>14s} {'(' + cell(*known).strip() + ')':>16s}")
            if own and own.verdict.startswith("not interpreted"):
                notes.append(f"after {steps * 0.5:g} s {own.verdict}")
        print(f"{f'{KINDS[kind]}, {DATA[data]}, {SEEN[seen]}':58s} {cells[0]}  {cells[1]}   {len(files)}", *notes)
    print("\nEffect of the acceleration on the gap, divided by the true effect: 1 is correct, below 0 reversed. Mean and 95% interval over the seeds.\n"
          "A value without ± is a single model. Trained again, a model differs from ours about as much as two seeds differ.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", nargs="?", choices=("commands",))
    p.add_argument("--published", choices=("models", "drives"), help="what to use from huggingface.co/datasets/jewelben/DriveEffect. Without commands, models shows the table of our published models")
    p.add_argument("--seeds", type=int, nargs="+", help="only these seeds")
    p.add_argument("--folder", type=Path, help="folder with the .json files, for the table")
    a = p.parse_args()
    commands(a.published, a.seeds) if a.command else table(a.folder or Path("models/published" if a.published == "models" else "models"))


if __name__ == "__main__":
    main()
