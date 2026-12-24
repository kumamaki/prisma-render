"""Photoreal sampling, denoising and display options through the public CLI worker."""

import json
import math
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "benchmarks/espresso/espresso.json"
BASE = dict(
    hdri=str(SOURCE.parent / "photo/studio.hdr"),
    rotation=-60,
    gain=0.8,
    focal_mm=72,
    f_stop=8,
    bounces=6,
)
W = 96


def main(folder, worker):
    json.loads(worker.stdout.readline())
    names = iter(range(1000))

    def frame(ok=True, spp=16, workers=2, suffix="ppm", **options):
        path = folder / f"{next(names)}.{suffix}"
        shot = dict(out=str(path), width=W, spp=spp, workers=workers, photo={**BASE, **options})
        print(json.dumps({"render": shot}), file=worker.stdin, flush=True)
        reply = json.loads(worker.stdout.readline())
        assert reply["ok"] == ok, reply
        return path.read_bytes()[-W * W * 3 :] if ok else reply["error"]

    raw = frame()
    # Explicit defaults are the reference renderer.
    assert raw == frame(blue_noise=False, seed=0, noise=0, tonemap="aces", glare=0, detail=False)

    def rmse(a, b):
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / len(a))

    reference = frame(spp=256, blue_noise=True, seed=9)
    errors = {}
    for name, options in dict(
        raw={},
        blue=dict(blue_noise=True),
        filtered=dict(denoise=True),
        detail=dict(denoise=True, detail=True),
    ).items():
        image = frame(**options)
        assert image == frame(workers=5, **options), name + " depends on the thread count"
        errors[name] = round(rmse(image, reference), 3)
    print("RMSE at 16 samples vs 256:", errors)
    assert errors["blue"] < errors["raw"] * 1.02
    assert errors["detail"] < errors["filtered"] < errors["raw"]
    # A tiny threshold spends the whole budget and must equal the uniform render.
    full = frame(spp=64)
    assert frame(spp=64, noise=1e-9) == full
    coarse = frame(spp=64, noise=0.05)
    assert rmse(coarse, full) < rmse(raw, full), "adaptive sampling lost to 16 samples"
    assert frame(seed=3) != raw
    looks = {frame(tonemap=name) for name in ("aces", "agx", "agx-punchy", "neutral")}
    assert len(looks) == 4 and frame(glare=0.1) not in looks
    # Display options never reach linear pixels.
    assert frame(suffix="exr") == frame(suffix="exr", tonemap="agx", glare=0.2, denoise=True)
    for bad in (
        dict(tonemap="filmic"),
        dict(glare=2),
        dict(noise=-1),
        dict(blue_noise=3),
        dict(seed=-1),
    ):
        frame(ok=False, **bad)
    assert raw == frame()
    worker.stdin.close()
    assert worker.wait(timeout=10) == 0


with tempfile.TemporaryDirectory() as tmp, subprocess.Popen(
    [ROOT / "prisma", "live", SOURCE],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    text=True,
) as session:
    main(Path(tmp), session)
print("PASS engine options: defaults, determinism, noise, detail, adaptive budget and looks")
