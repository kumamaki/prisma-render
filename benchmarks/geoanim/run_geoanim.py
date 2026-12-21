"""Runner for Prisma Engine v2 Wave 2 `geometry-animation` benchmark suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "studio"))

import gltf_import  # noqa: E402

BIN = ROOT / "build" / "bench-geoanim"
FIXTURES = ROOT / "tests" / "fixtures" / "gltf"


def export_prmw(gltf_path: Path, out_path: Path) -> None:
    scene = gltf_import.load_gltf(gltf_path)
    with out_path.open("wb") as fh:
        gltf_import.serialize_scene_wire(scene, fh)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run geometry-animation benchmark")
    parser.add_argument("--output", required=True, help="Output JSON report path")
    parser.add_argument("--strands", type=int, default=16384)
    parser.add_argument("--pts", type=int, default=8)
    parser.add_argument("--rays", type=int, default=500000)
    parser.add_argument("--iters", type=int, default=5)
    args = parser.parse_args()

    assert BIN.is_file(), "run make build/bench-geoanim first"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        rigged = tmp / "RiggedSimple.prmw"
        morph = tmp / "SimpleMorph.prmw"
        export_prmw(FIXTURES / "RiggedSimple.glb", rigged)
        export_prmw(FIXTURES / "SimpleMorph.gltf", morph)

        cmd = [
            str(BIN),
            "--gltf-rigged",
            str(rigged),
            "--gltf-morph",
            str(morph),
            "--strands",
            str(args.strands),
            "--pts",
            str(args.pts),
            "--rays",
            str(args.rays),
            "--iters",
            str(args.iters),
        ]
        proc = subprocess.run(cmd, text=True, capture_output=True)
        if proc.returncode != 0:
            sys.stderr.write(proc.stderr)
            raise SystemExit(proc.returncode)

    data = json.loads(proc.stdout)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
