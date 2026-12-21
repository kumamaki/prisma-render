"""Verification harness for Prisma Engine v2 Wave 1 film-reconstruction pillar.

Checks:
1. Standalone header-only C++20 compilation of exr.hpp and reconstruct.hpp.
2. Independent Python parsing of a C++-written multi-AOV OpenEXR 2.0 file
   (strict alphabetical chlist order, uncompressed scanlines, float32 HDR > 100).
3. Runs the 24-frame temporal sequence benchmark and verifies flicker reduction
   and bounded ghosting on newly disoccluded regions.
"""

from pathlib import Path
import json
import math
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TEST_BIN = ROOT / "build" / "test-film"
BENCH_BIN = ROOT / "build" / "bench-temporal"

HEADERS = [
    "prisma/exr.hpp",
    "prisma/reconstruct.hpp",
]

EXPECTED_CHANNELS = [
    "B",
    "G",
    "R",
    "albedo.B",
    "albedo.G",
    "albedo.R",
    "depth.Z",
    "geo_normal.X",
    "geo_normal.Y",
    "geo_normal.Z",
    "instance_id.I",
    "motion.X",
    "motion.Y",
    "normal.X",
    "normal.Y",
    "normal.Z",
    "samples.N",
    "variance.V",
]


def check_standalone_headers() -> None:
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
        src = f"#include <{header}>\nint main() {{ return 0; }}\n"
        proc = subprocess.run(["c++", *flags], input=src, text=True, capture_output=True)
        if proc.returncode != 0:
            raise AssertionError(
                f"standalone compile failed for {header}:\n{proc.stderr}"
            )
    print(f"PASS standalone header-only compile ({len(HEADERS)} headers)")


def parse_exr(path: Path):
    data = path.read_bytes()
    magic, version = struct.unpack_from("<II", data, 0)
    assert magic == 20000630, f"bad magic: {magic}"
    assert version == 2, f"unexpected version: {version}"
    offset = 8
    attrs = {}
    while data[offset] != 0:
        end_k = data.index(b"\0", offset)
        key = data[offset:end_k].decode("ascii")
        offset = end_k + 1
        end_t = data.index(b"\0", offset)
        kind = data[offset:end_t].decode("ascii")
        offset = end_t + 1
        (size,) = struct.unpack_from("<I", data, offset)
        offset += 4
        attrs[key] = (kind, data[offset : offset + size])
        offset += size
    offset += 1  # header terminator

    assert attrs["compression"] == ("compression", b"\0")
    x0, y0, x1, y1 = struct.unpack("<4i", attrs["dataWindow"][1])
    w, h = x1 - x0 + 1, y1 - y0 + 1
    assert (w, h) == (16, 12), (w, h)

    ch_raw = attrs["channels"][1]
    pos = 0
    channels = []
    while ch_raw[pos] != 0:
        end_n = ch_raw.index(b"\0", pos)
        name = ch_raw[pos:end_n].decode("ascii")
        pos = end_n + 1
        ptype, plinear, r0, r1, r2, xs, ys = struct.unpack_from("<IB3Bii", ch_raw, pos)
        pos += 16
        assert ptype == 2, f"channel {name} not FLOAT32"
        assert (xs, ys) == (1, 1)
        channels.append(name)

    assert channels == EXPECTED_CHANNELS, f"unexpected channel order: {channels}"
    assert channels == sorted(channels), "channels are not sorted alphabetically"

    table = struct.unpack_from(f"<{h}Q", data, offset)
    planes = {name: [] for name in channels}
    expected_row_bytes = w * len(channels) * 4
    for y, start in enumerate(table):
        ry, nbytes = struct.unpack_from("<ii", data, start)
        assert ry == y and nbytes == expected_row_bytes
        cursor = start + 8
        for name in channels:
            vals = struct.unpack_from(f"<{w}f", data, cursor)
            assert all(math.isfinite(v) for v in vals)
            planes[name].extend(vals)
            cursor += w * 4
    return w, h, planes


def check_exr_interop() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "multiaov.exr"
        proc = subprocess.run([str(TEST_BIN), "--write-exr", str(out)], capture_output=True, text=True)
        assert proc.returncode == 0, f"cpp --write-exr failed: {proc.stderr}"
        w, h, planes = parse_exr(out)
        assert w == 16 and h == 12
        assert planes["R"][0] == 250.5
        assert planes["G"][0] == 125.25
        assert planes["G"][1] == 1024.75
        assert planes["B"][1] == 0.0001220703125
        assert planes["instance_id.I"][0] == 1.0
        assert planes["instance_id.I"][12] == 2.0
    print(f"PASS Python OpenEXR 2.0 parser interop ({len(EXPECTED_CHANNELS)} channels, HDR > 100)")


def check_temporal_bench() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        report_path = Path(tmp) / "temporal_report.json"
        proc = subprocess.run(
            [str(BENCH_BIN), "--out", str(report_path)],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"bench-temporal failed: {proc.stderr}"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["frames"] == 24
        unf = report["metrics"]["unfiltered"]
        spa = report["metrics"]["spatial_only"]
        tmp_a = report["metrics"]["temporal_atrous"]
        tmp_ng = report["metrics"]["temporal_no_guards"]

        assert tmp_a["temporal_flicker"] < unf["temporal_flicker"] * 0.45, report
        assert tmp_a["temporal_flicker"] < spa["temporal_flicker"] * 0.85, report
        assert tmp_a["psnr_db"] > unf["psnr_db"] + 10.0, report
        assert tmp_a["psnr_db"] > spa["psnr_db"], report
        assert tmp_a["ghosting_error"] <= spa["ghosting_error"], report
        assert tmp_a["ghosting_error"] < tmp_ng["ghosting_error"] * 0.50, report
        assert report["disoccluded_pixels_total"] > 0
        print(
            "PASS temporal benchmark (24 frames, "
            f"flicker_red_vs_unfiltered={report['flicker_reduction_vs_unfiltered_pct']:.1f}%, "
            f"ghosting={tmp_a['ghosting_error']:.4f} vs no_guards={tmp_ng['ghosting_error']:.4f}, "
            f"psnr={tmp_a['psnr_db']:.2f} dB)"
        )


def main() -> None:
    assert TEST_BIN.is_file(), "run make build/test-film first"
    assert BENCH_BIN.is_file(), "run make build/bench-temporal first"
    check_standalone_headers()
    check_exr_interop()
    check_temporal_bench()


if __name__ == "__main__":
    main()
