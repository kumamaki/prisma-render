#!/usr/bin/env python3
"""Reproducible runner for the 10,000-instance BLAS/TLAS benchmark."""

import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BIN = ROOT / "build" / "bench-instancing"
DEFAULT_OUT = Path(
    "/home/clawd/.openclaw/workspace-archer/rounds/prisma-engine-v2/scene-accel/bench_10k.json"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--instances", type=int, default=10000)
    parser.add_argument("--rays", type=int, default=1000000)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--sah-threshold", type=float, default=1.35)
    args = parser.parse_args()

    if not args.bin.is_file():
        print(f"ERROR: benchmark binary not found: {args.bin}", file=sys.stderr)
        print("Build it first with: make build/bench-instancing", file=sys.stderr)
        return 1

    cmd = [
        str(args.bin),
        "--instances",
        str(args.instances),
        "--rays",
        str(args.rays),
        "--threads",
        str(args.threads),
        "--warmup",
        str(args.warmup),
        "--iters",
        str(args.iters),
        "--sah-threshold",
        str(args.sah_threshold),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        return proc.returncode

    data = json.loads(proc.stdout)
    data["host"] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }

    # Validate key instancing invariants.
    assert data["blas_count"] == 1, f"expected 1 BLAS, got {data['blas_count']}"
    assert data["unique_triangles"] == data["tris_per_mesh"]
    assert data["instanced_triangles"] == data["instances"] * data["tris_per_mesh"]
    assert data["tlas_header_level"] == 1
    assert data["sah_improved"] is True

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {args.output}")
    print(
        f"instances={data['instances']} unique_tris={data['unique_triangles']} "
        f"instanced_tris={data['instanced_triangles']} "
        f"scene_tlas_rss_mib={data['scene_tlas_rss_mib']:.2f} "
        f"peak_rss_mib={data['peak_rss_mib']:.2f}"
    )
    print(
        f"build_ms={data['build_ms']['median']:.2f} (p95 {data['build_ms']['p95']:.2f}) "
        f"refit1_ms={data['selective_refit_1pct_ms']['median']:.2f} "
        f"refit10_ms={data['selective_refit_10pct_ms']['median']:.2f} "
        f"rebuild_ms={data['rebuild_ms']['median']:.2f}"
    )
    print(
        f"throughput_mrays_per_sec={data['throughput_mrays_per_sec']['combined_median']:.2f} "
        f"(primary={data['throughput_mrays_per_sec']['primary_median']:.2f}, "
        f"shadow={data['throughput_mrays_per_sec']['shadow_median']:.2f}, "
        f"threads={data['threads']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
