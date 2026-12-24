"""Time and error of Photoreal settings against a high-sample reference.

python3 benchmarks/v3/bench.py OUT [--before WORKER] [--width 1024] [--workers 16]
Needs NumPy. OIDN rows need PRISMA_OIDN. Times include filtering and film, not
scene building. References use other random seeds than every measured row.
"""

import argparse
import json
import os
from pathlib import Path
from statistics import median

import numpy as np
from common import SHOTS, cli, session, take

BUILT_IN = {"denoise": True}
FAST = {"blue_noise": True, "oidn": True}
ROWS = [
    ("before", 128, BUILT_IN),
    ("same settings", 128, BUILT_IN),
    ("detail", 128, {**BUILT_IN, "detail": True}),
    *[(f"blue+oidn {n}", n, FAST) for n in (4, 8, 12, 16, 32, 64)],
    ("adaptive+oidn", 256, {**FAST, "noise": 0.1}),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--before")
    parser.add_argument("--worker", default="build/studio")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--reference", type=int, default=3, help="passes of 256 spp")
    parser.add_argument("--shots", default=",".join(SHOTS))
    parser.add_argument("--rows", help="comma-separated setting names; default all")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    w = args.width
    neural = "PRISMA_OIDN" in os.environ
    cli.export.exr = lambda _, body: bytes(body)
    results = []
    for shot in args.shots.split(","):
        scene, photo = take(shot, args.out)
        photo.pop("denoise", None)
        live = {"new": session(args.worker)}
        if args.before:
            live["before"] = session(args.before)
        for s in live.values():
            s.update(scene)

        def render(worker, path, spp, options):
            path.unlink(missing_ok=True)
            frame = dict(
                out=str(path), width=w, spp=spp, workers=args.workers, photo={**photo, **options}
            )
            return live[worker].action({"render": frame})["render_ms"]

        def film(x):
            x = np.maximum(0, x * 2.0 ** photo.get("ev", 0))
            y = np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)
            y = np.where(y < 0.0031308, 12.92 * y, 1.055 * np.maximum(y, 1e-9) ** (1 / 2.4) - 0.055)
            return 255 * y

        total = 0
        for i in range(args.reference):
            path = args.out / "reference.exr"
            render("new", path, 256, {"blue_noise": True, "seed": 100 + i})
            total = total + np.frombuffer(path.read_bytes(), "<f4").astype(float)
            path.unlink()
        reference = film(total / args.reference)
        for name, spp, options in ROWS:
            if (name == "before" and not args.before) or ("oidn" in options and not neural):
                continue
            if args.rows and name not in args.rows.split(","):
                continue
            worker = "before" if name == "before" else "new"
            path = args.out / f"{shot}-{name.replace(' ', '-')}.ppm"
            runs = [render(worker, path, spp, options) for _ in range(2 if spp >= 128 else 4)]
            image = np.frombuffer(path.read_bytes()[-w * w * 3 :], np.uint8)
            db = 10 * np.log10(255**2 / np.mean((image - reference) ** 2))
            row = dict(shot=shot, name=name, spp=spp, psnr_db=round(float(db), 2))
            row["seconds"] = round(median(runs[1:]) / 1000, 3)
            results.append(row)
            print(json.dumps(row), flush=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=1) + "\n")


main()
