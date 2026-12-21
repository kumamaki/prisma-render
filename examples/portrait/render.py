"""Run the original Mira chart through Prisma. Standard library only."""

import argparse
import gzip
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "studio"))
from export import png


def render(folder, mode, size, spp, yaw, bundles, workers):
    target = folder / "frame.ppm"
    command = [
        ROOT / "build/portrait", folder / "chart.ppm", target, str(size),
        str(spp), str(yaw), mode, str(bundles), str(workers),
    ]
    result = json.loads(subprocess.check_output(command))
    data = target.read_bytes()
    header = f"P6\n{size} {size}\n255\n".encode()
    assert data.startswith(header) and len(data) == len(header) + 3 * size * size
    assert result["samples"] == size * size * spp
    return result, data[len(header):]


def check(folder):
    def shot(mode, workers=2, bundles=9000, yaw=0):
        return render(folder, mode, 128, 4, yaw, bundles, workers)

    info, mask = shot("mask")
    print(info)
    assert 0.80 < info["crown_fraction"] <= 1
    assert info["part_fraction"] > 0.65
    assert info["fibers"] > 15000
    empty, bald = shot("mask", bundles=0)
    assert not any(bald) and empty["fibers"] == 0
    assert empty["triangles"] < info["triangles"]
    _, photo = shot("beauty", workers=1)
    assert photo == shot("beauty", workers=3)[1]
    assert len({mask, photo, shot("fibers")[1], shot("beauty", yaw=10)[1]}) == 4
    print("PASS portrait: first hits, zero-groom control, workers and view modes")


def benchmark(folder, args):
    for count in (0, args.bundles):
        settings = (folder, "beauty", args.width, args.spp, 0, count, args.workers)
        control, pixels = render(*settings)
        runs = []
        for _ in range(3):
            info, image = render(*settings)
            if image != pixels:
                raise RuntimeError("non-reproducible pixels")
            runs.append(info)
        medians = {
            name: statistics.median(row[name] for row in runs)
            for name in ("geometry_ms", "bvh_ms", "render_ms")
        }
        print(json.dumps(dict(control, **medians, width=args.width, spp=args.spp,
                              bundles=count, workers=args.workers)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--benchmark", action="store_true")
    group.add_argument("--out", type=Path, help="new directory for PNGs")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--spp", type=int, default=12)
    parser.add_argument("--bundles", type=int, default=9000)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with gzip.open(HERE / "mira.ppm.gz") as chart:
            (folder / "chart.ppm").write_bytes(chart.read())
        if args.check:
            check(folder)
        elif args.benchmark:
            benchmark(folder, args)
        else:
            args.out.mkdir(parents=True, exist_ok=False)
            for name, mode, yaw in (("front", "beauty", 0), ("turn", "beauty", 9),
                                    ("fibers", "fibers", 0), ("mask", "mask", 0)):
                info, rgb = render(folder, mode, args.width, args.spp, yaw,
                                   args.bundles, args.workers)
                (args.out / (name + ".png")).write_bytes(png(args.width, rgb))
                print(name, info)


if __name__ == "__main__":
    main()
