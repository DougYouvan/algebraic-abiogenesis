from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = {"PYTHONPATH": str(ROOT / "src")}


def run(command: list[str]) -> None:
    print("+", " ".join(command))
    subprocess.run(command, cwd=ROOT, check=True, env={**__import__("os").environ, **ENV})


if __name__ == "__main__":
    run([sys.executable, "src/ternary_calibration.py", "--output", "results/reproduced"])
    run([sys.executable, "tests/smoke_test.py"])
