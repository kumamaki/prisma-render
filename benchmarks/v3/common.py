"""Shared access to the Espresso shots for the v3 benchmarks."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "studio"), str(ROOT / "benchmarks/espresso/photo")]
import cli  # noqa: E402
import takes  # noqa: E402

SHOTS = ("morning", "studio", "macro")


def take(shot, folder):
    dial = Path(folder) / "dial.ppm"
    if not dial.exists():
        takes.dial(dial)
    return takes.take(shot, Path(folder))


def session(worker):
    return cli.Session(
        subprocess.Popen([Path(worker).resolve()], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    )
