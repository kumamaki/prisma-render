"""Verification harness for Prisma Engine v2 Wave 0 scene contracts.

Checks:
1. Standalone header-only C++20 compilation of each new contract header under
   -std=c++20 -O3 -ffp-contract=off -Wall -Wextra -Wpedantic -pthread.
2. Cross-language binary wire round-trip (C++ -> Python and Python -> C++).
3. Rejection of corrupted CRC-32 frames and invalid magic/version headers.
4. Structural parity between include/prisma/gpu_abi.hpp and examples/compute/scene_abi.wgsl.
"""

from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "studio"))

import wire  # noqa: E402

BIN = ROOT / "build" / "test-contracts"
HEADERS = [
    "prisma/aov.hpp",
    "prisma/scene_ir.hpp",
    "prisma/gpu_abi.hpp",
    "prisma/wire.hpp",
]
EXPECTED_ABI_STRUCTS = {
    "GpuInstance": 6,
    "GpuMaterial": 13,
    "GpuLight": 5,
    "GpuCamera": 7,
    "GpuFilmHeader": 4,
    "GpuBvhHeader": 4,
    "GpuBvhNode": 4,
}


def check_standalone_headers() -> None:
    cxx = "c++"
    flags = [
        "-std=c++20",
        "-O3",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-pthread",
        "-fsyntax-only",
        "-I" + str(ROOT / "include"),
        "-x",
        "c++",
        "-",
    ]
    for header in HEADERS:
        src = f'#include <{header}>\nint main() {{ return 0; }}\n'
        proc = subprocess.run([cxx, *flags], input=src, text=True, capture_output=True)
        if proc.returncode != 0:
            raise AssertionError(
                f"standalone compile failed for {header}:\n{proc.stderr}"
            )
    print(f"PASS standalone header-only compile ({len(HEADERS)} headers)")


def check_wire_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cpp_out = Path(tmp) / "from_cpp.bin"
        py_out = Path(tmp) / "from_py.bin"

        proc = subprocess.run([str(BIN), "--write-wire", str(cpp_out)], capture_output=True, text=True)
        assert proc.returncode == 0, f"cpp --write-wire failed: {proc.stderr}"

        frames = []
        with cpp_out.open("rb") as fh:
            while (frame := wire.read_frame(fh)) is not None:
                frames.append(frame)

        assert len(frames) == 4, f"expected 4 frames from C++, got {len(frames)}"
        assert frames[0].opcode == wire.Opcode.SCENE_SYNC
        version, dirty = wire.decode_scene_sync(frames[0].payload)
        assert version == 77 and dirty == ((1 << 0) | (1 << 5)), (version, dirty)

        assert frames[1].opcode == wire.Opcode.GEOMETRY_VERTICES
        assert frames[1].header.resource_id == 101
        verts = wire.unpack_floats(frames[1].payload)
        assert verts == (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0), verts

        assert frames[2].opcode == wire.Opcode.GEOMETRY_INDICES
        assert frames[2].header.flags & wire.FLAG_END_OF_BATCH
        assert wire.unpack_u32s(frames[2].payload) == (0, 1, 2)

        assert frames[3].opcode == wire.Opcode.MATERIAL_BATCH
        assert len(frames[3].payload) == 208
        base_r, base_g, base_b, _ = struct.unpack_from("<4f", frames[3].payload, 0)
        assert (base_r, base_g, base_b) == (0.25, 0.5, 0.75)
        thin_film_w = struct.unpack_from("<f", frames[3].payload, 80 + 4)[0]
        trans_prio = struct.unpack_from("<i", frames[3].payload, 176 + 12)[0]
        normal_scale = struct.unpack_from("<f", frames[3].payload, 192)[0]
        assert thin_film_w == 0.5 and trans_prio == 3 and normal_scale == 1.0

        # Python -> C++ round-trip
        with py_out.open("wb") as fh:
            fh.write(wire.encode_scene_sync(99, 5))
            fh.write(
                wire.encode_frame(
                    wire.Opcode.GEOMETRY_VERTICES,
                    303,
                    wire.pack_floats([-1.5, 0.0, 1.0, 0.5, -2.0, 2.25]),
                    wire.FLAG_END_OF_BATCH,
                )
            )
        proc = subprocess.run([str(BIN), "--read-wire", str(py_out)], capture_output=True, text=True)
        assert proc.returncode == 0, f"cpp --read-wire failed: {proc.stderr}"

        # Corruption negative tests in Python
        raw = bytearray(wire.encode_scene_sync(1, 2))
        raw[-1] ^= 0x55
        try:
            wire.decode_frame(bytes(raw))
            raise AssertionError("corrupt CRC frame should have failed")
        except wire.WireError:
            pass

        bad_ver = bytearray(wire.encode_scene_sync(1, 2))
        bad_ver[4] = 99
        try:
            wire.decode_frame(bytes(bad_ver))
            raise AssertionError("unsupported version should have failed")
        except wire.WireError:
            pass

    print("PASS C++ <-> Python binary wire round-trip and negative checks")


def check_wgsl_parity() -> None:
    wgsl_text = (ROOT / "examples" / "compute" / "scene_abi.wgsl").read_text(encoding="utf-8")
    hpp_text = (ROOT / "include" / "prisma" / "gpu_abi.hpp").read_text(encoding="utf-8")

    for struct_name, field_count in EXPECTED_ABI_STRUCTS.items():
        wgsl_match = re.search(rf"struct\s+{struct_name}\s*\{{(.*?)\n\}}", wgsl_text, re.DOTALL)
        assert wgsl_match, f"missing WGSL struct {struct_name}"
        wgsl_fields = [
            line.strip().split(":")[0].strip()
            for line in wgsl_match.group(1).splitlines()
            if line.strip() and not line.strip().startswith("//")
        ]
        assert len(wgsl_fields) == field_count, (
            f"{struct_name}: expected {field_count} WGSL fields, got {wgsl_fields}"
        )

        hpp_match = re.search(
            rf"struct\s+alignas\(16\)\s+{struct_name}\s*\{{(.*?)\n\}};", hpp_text, re.DOTALL
        )
        assert hpp_match, f"missing C++ ABI struct {struct_name}"
        hpp_fields = []
        for line in hpp_match.group(1).splitlines():
            code = line.split("//", 1)[0].strip().rstrip(";")
            if not code:
                continue
            m = re.search(r"\b([A-Za-z_][A-Za-z0-9_]*)(?:\[\d+\])?$", code)
            if m:
                hpp_fields.append(m.group(1))
        assert hpp_fields == wgsl_fields, (
            f"{struct_name}: field mismatch C++ {hpp_fields} vs WGSL {wgsl_fields}"
        )

    print(f"PASS WGSL <-> C++ ABI parity ({len(EXPECTED_ABI_STRUCTS)} structs)")


def main() -> None:
    assert BIN.is_file(), "run make build/test-contracts first"
    check_standalone_headers()
    check_wire_roundtrip()
    check_wgsl_parity()


if __name__ == "__main__":
    main()
