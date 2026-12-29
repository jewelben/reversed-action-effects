"""The commands for Table 1 are complete and in the right order, and the table reads the results of evaluate.py."""
import pytest
from driveeffect import Effect, save

import table1


def commands(capsys, *arguments):
    table1.commands(*arguments)
    return [line for line in capsys.readouterr().out.splitlines() if not line.startswith("#")]


@pytest.mark.parametrize("published, trained, tested", [(None, 99, 99), ("drives", 54, 54), ("models", 0, 66)])
def test_every_file_exists_before_it_is_used(capsys, published, trained, tested):
    made, lines = set(), commands(capsys, published, None)
    assert sum("train_" in x for x in lines) == trained and sum("evaluate" in x for x in lines) == tested and len(set(lines)) == len(lines)
    for words in map(str.split, lines):
        used = [w for i, w in enumerate(words) if words[i - 1] in ("--data", "--encoder", "--test", "evaluate.py") and "/" in w]
        assert set(used) <= made, words
        if "--out" in words:
            made.add(words[words.index("--out") + 1])


def test_only_the_wanted_seeds(capsys):
    assert all("-2 --test hub" in x for x in commands(capsys, "models", [2]))


def test_table(tmp_path, capsys):
    for seed, ratio in enumerate((0.9, 1.0, 1.1), 1):
        save({steps: Effect(ratio, (0, 2), 1, 0.9, 0.5, 100, 10) for steps in (1, 5)}, tmp_path / f"image-noise-both-{seed}.json")
    table1.table(tmp_path)
    lines = capsys.readouterr().out.splitlines()
    row, = [x for x in lines if x.startswith("generates images, with noise, three frames + actions")]
    assert "1.00 ± 0.25" in row and "(1.05 ± 0.01)" in row and row.split()[-1] == "3"
    assert sum(x.split()[-1:] == ["0"] for x in lines) == 17


def result(folder, seed, ratio, states=300, **about):
    save({steps: Effect(ratio, (0, 2), 1, 0.9, 0.5, 100, 10, states=states) for steps in (1, 5)}, folder / f"latent-noise-both-{seed}.json", **about)


def row(folder, capsys):
    table1.table(folder)
    return next(x for x in capsys.readouterr().out.splitlines() if x.startswith("predicts latents, with noise, three frames + actions"))


def test_quick_looks_and_short_training_are_left_out(tmp_path, capsys):
    result(tmp_path, 1, 0.5), result(tmp_path, 2, 0.7, trained_steps=20_000)
    whole = row(tmp_path, capsys)
    assert "0.60 ± " in whole and "left out" not in whole
    result(tmp_path, 3, 9.0, states=20), result(tmp_path, 4, -9.0, trained_steps=10)
    assert row(tmp_path, capsys).startswith(whole) and "2 left out" in row(tmp_path, capsys)


def test_a_single_model_has_no_interval(tmp_path, capsys):
    result(tmp_path, 1, 0.5)
    words = row(tmp_path, capsys).split()
    assert " ".join(words).endswith("actions 0.50 (0.58 ± 0.13) 0.50 (0.62 ± 0.04) 1")


def test_published_models_do_not_overwrite_own_ones(monkeypatch):
    import evaluate
    import safetensors.torch
    monkeypatch.setattr(evaluate, "data_file", lambda name: name)
    monkeypatch.setattr(safetensors.torch, "load_file", lambda name: {})
    assert evaluate.read("hub:latent-noise-both-1")[1].as_posix() == "models/published/latent-noise-both-1.json"
