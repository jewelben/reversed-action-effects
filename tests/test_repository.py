"""Only code and the numbers in results/ belong in this repository: no data, no images except the figure in the README, no trained models, and nothing from the computers it was written on."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [ROOT / f for f in subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()]
FIGURE = ROOT / "teaser.png"


def test_only_code():
    allowed = {".py", ".md", ".toml", ".yml", ".cff", ".json"}
    for file in FILES:
        if file == FIGURE:
            continue
        assert file.suffix in allowed or file.name in ("LICENSE", "LICENSE-le-wm", ".gitignore"), file
        assert file.stat().st_size < (80_000 if file.parent.name == "results" else 40_000), file  # one row for each model in the results


def test_no_local_paths_or_keys():
    local = re.compile("/ho" + r"me/\w|/da" + r"ta/\w+_|GPU-" + r"[0-9a-f]{8}|h" + r"f_[A-Za-z0-9]{20}|gh[opsu]" + r"_[A-Za-z0-9]{20}")
    for file in FILES:
        assert not local.search(file.read_bytes().decode("latin-1")), file
