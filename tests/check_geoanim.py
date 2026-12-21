"""Verification harness for Prisma Engine v2 Wave 2 pillar `geometry-animation`.

Checks:
1. Standalone header-only C++20 compile of include/prisma/curves.hpp and include/prisma/deform.hpp
   with -std=c++20 -O3 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -pthread.
2. Runs build/test-geoanim unit suite (curves, HairBsdf white furnace < 0.03, animation tracks,
   TRS/SLERP motion blur determinism, adaptive Catmull-Clark convergence).
3. Runs real Wave 1 glTF asset pipeline (studio/gltf_import.py -> PRMW v1 -> wire_scene.hpp ->
   deform.hpp -> Blas::refit parity vs brute-force) on RiggedSimple.glb and SimpleMorph.gltf.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "studio"))

import gltf_import  # noqa: E402

BIN = ROOT / "build" / "test-geoanim"
FIXTURES = ROOT / "tests" / "fixtures" / "gltf"


def check_standalone_header(header: str) -> None:
    cmd = [
        "c++",
        "-std=c++20",
        "-O3",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Werror",
        "-pthread",
        "-fsyntax-only",
        "-I" + str(ROOT / "include"),
        "-x",
        "c++",
        "-",
    ]
    src = f"#include <{header}>\nint main() {{ return 0; }}\n"
    proc = subprocess.run(cmd, input=src, text=True, capture_output=True)
    assert proc.returncode == 0, f"standalone compile failed for {header}:\n{proc.stderr}"
    print(f"PASS standalone header-only compile ({header})")


def export_prmw(gltf_path: Path, out_path: Path) -> None:
    scene = gltf_import.load_gltf(gltf_path)
    with out_path.open("wb") as fh:
        gltf_import.serialize_scene_wire(scene, fh)


def main() -> None:
    assert BIN.is_file(), "run make build/test-geoanim first"
    check_standalone_header("prisma/curves.hpp")
    check_standalone_header("prisma/deform.hpp")

    proc = subprocess.run([str(BIN)], text=True, capture_output=True)
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    assert proc.returncode == 0, "test-geoanim unit suite failed"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        rigged_prmw = tmp / "RiggedSimple.prmw"
        morph_prmw = tmp / "SimpleMorph.prmw"
        export_prmw(FIXTURES / "RiggedSimple.glb", rigged_prmw)
        export_prmw(FIXTURES / "SimpleMorph.gltf", morph_prmw)

        proc2 = subprocess.run(
            [str(BIN), "--gltf-rigged", str(rigged_prmw), "--gltf-morph", str(morph_prmw)],
            text=True,
            capture_output=True,
        )
        sys.stdout.write(proc2.stdout)
        sys.stderr.write(proc2.stderr)
        assert proc2.returncode == 0, "test-geoanim glTF PRMW integration failed"

    print("PASS check-geoanim complete")


if __name__ == "__main__":
    main()
