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
