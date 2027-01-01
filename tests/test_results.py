"""Every number in the tables of results/README.md is the mean, the lowest or the highest value of the single models in the files next to it."""
import json
import re
from pathlib import Path
from statistics import mean, stdev

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"
TEXT = (RESULTS / "README.md").read_text(encoding="utf-8")
T95 = {3: 4.302653, 5: 2.776445}  # 95% quantile of Student's t for the interval over three or five models


def table(heading):
    """Rows of the first table below a heading, as lists of cells without the marks for values that are not interpreted."""
    lines = TEXT.split(f"\n## {heading}")[1].splitlines()
    start = next(i for i, x in enumerate(lines) if x.startswith("|"))
    rows = []
    for x in lines[start + 2:]:
        if not x.startswith("|"):
            break
        rows.append([c.strip() for c in x.strip("|").split("|")])
    return rows


def data(name):
    d = json.loads((RESULTS / name).read_text(encoding="utf-8"))
    assert all(len(r) == len(d["columns"]) for r in d["rows"])
    return d["rows"]


def same(cell, *values):
    numbers = re.findall(r"−?\d+\.\d+", cell)
    assert len(numbers) == len(values), cell
    for text, value in zip(numbers, values):
        assert abs(float(text.replace("−", "-")) - value) <= 0.5001 * 10 ** -len(text.split(".")[1]), (cell, value)


def seeds(cell, values):
    same(cell, mean(values), min(values), max(values))


def marked(gap, one, five, cells):
    """Values in italics are those that miss a limit."""
    read = mean(gap) >= 0.5
    assert [c.startswith("*") for c in cells] == [not (read and mean(one) >= 0.5), not (read and mean(five) >= 0.7)], cells


def interval(cell, values):
    same(cell, mean(values), T95[len(values)] * stdev(values) / len(values) ** 0.5)


def test_drivers():
    rows, models = table("Other drivers"), data("drivers.json")
    assert len(rows) == 24 and len(models) == 210
    for model, driver, sees, trained, *cells in rows:
        for states, two in (("same driver", cells[:2]), ("our expert", cells[2:])):
            found = [r[5:] for r in models if r[:5] == [model, driver, sees, trained, states]]
            if not found:
                assert two == ["not tested"] * 2 and model == "generates images" and states == "our expert"
                continue
            assert [r[0] for r in found] == [1, 2, 3, 4, 5]
            for cell, column in zip(two, (3, 5), strict=True):
                interval(cell, [r[column] for r in found])
            if model == "predicts latents":
                assert mean(r[1] for r in found) >= 0.5 and mean(r[2] for r in found) >= 0.5 and mean(r[4] for r in found) >= 0.7


def test_sensors():
    rows, models = table("Sensors and training data"), data("sensors.json")
    assert len(rows) == 28 and len(models) == 84
    for sensor, trained, *cells in rows:
        found = [r[3:] for r in models if r[:2] == [sensor, trained]]
        assert len(found) == 3
        columns = list(zip(*found))
        for cell, values in zip(cells, columns, strict=True):
            seeds(cell, values)
        marked(columns[1], columns[2], columns[4], (cells[3], cells[5]))


def test_probes():
    rows, models = table("Alternative probes"), data("probes.json")
    assert len(rows) == 24 and len(models) == 4 * 48
    for sensor, trained, probe, *cells in rows:
        found = [r[4:] for r in models if r[:2] + r[3:4] == [sensor, trained, probe]]
        assert len(found) == 8
        columns = list(zip(*found))
        for cell, values in zip(cells, columns, strict=True):
            seeds(cell, values)
        marked(columns[0], columns[1], columns[3], (cells[2], cells[4]))


def test_original_probe_is_that_of_the_sensors():
    first = {tuple(r[:3]): r[4:] for r in data("sensors.json")}
    both = [(first[tuple(r[:3])], r[4:]) for r in data("probes.json") if r[3] == "original" and tuple(r[:3]) in first]
    assert len(both) == 15
    for one, two in both:
        assert one == pytest.approx(two, rel=1e-3, abs=1e-4)


def test_encoders():
    rows, settings = table("End-to-end training on comma2k19"), data("encoders.json")
    assert len(rows) == len(settings) == 35
    for row, (start, setting, steps, *values) in zip(rows, settings):
        assert row[:3] == [start, setting, f"{steps // 1000}k"]
        for cell, value in zip(row[3:], values, strict=True):
            same(cell, value)


def test_largest_model():
    rows, models = table("First round of the largest image model on highD"), data("largest_model.json")
    assert len(rows) == 3 and len(models) == 9
    for sees, trained, _, _, *cells in rows:
        for cell, column in zip(cells, (5, 6), strict=True):
            values = [r[column] for r in models if r[:2] == [sees, trained]]
            interval(cell, values)


def test_planning():
    rows, found = data("planning.json"), 0
    below = TEXT.split("\n## Planning")[1]
    for start, place, goals in (("**Recorded highD drives", "recorded highD", (35,)), ("**Simulator**", "simulator", (35, 48))):
        lines = [x for x in below.split(start)[1].split("\n\n**")[0].split("\n## ")[0].splitlines() if x.startswith("| ")]
        for line in lines[1:]:
            predicts, sees, trained, aer, error, *cells = [c.strip() for c in line.strip("|").split("|")]
            model, encoder = {"latents": "predicts latents", "images": "generates images"}[predicts], "encoder from expert" in trained
            trained = trained.replace(", encoder from expert", "")
            for goal, crashes, gap in zip(goals, cells[::2], cells[1::2]):
                mine = [r for r in rows if r[:5] == [place, goal, model, sees, trained] and (place != "simulator" or (r[5] == "expert") == encoder)]
                if crashes == "–":
                    assert not mine and model == "generates images" and goal == 48
                    continue
                assert [r[6] for r in mine] == [1, 2, 3, 4, 5], line
                same(aer, mean([r[7] for r in mine]))
                same(error, mean([r[8] for r in mine]))
                assert crashes == f"{100 * mean([r[9] for r in mine]):.1f}%", line
                interval(gap, [r[10] for r in mine])
                found += 5
    assert found == len(rows) == 465
