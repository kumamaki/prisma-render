"""Render the Espresso V2 camera loop with Studio's CPU path tracer."""

import argparse
import json
import math
import subprocess
from pathlib import Path

from takes import ROOT, dial, take

FRAMES = 144


def shot(frame, folder):
    # Split the wide shot across the loop boundary, with continuous velocity.
    wide = frame < 32 or frame >= 112
    macro = 68 <= frame < 112
    scene, photo = take("macro" if macro else "morning", folder)
    parts = scene["parts"]
    # Open dial for legibility; use a round brass cross-section at macro scale.
    del parts["crystal"]
    parts["bezel"]["steps"] = 48
    parts["dialRim"].update(sides=128, steps=24)
    parts["needle"]["material"] = "vermilion"
    if wide:
        u = ((frame + 32) % FRAMES) / 64
        angle = -37 + 23 * u
        target = [0, 134, 14]
        radius, height, fov = 815, 322 - 39 * u, 32
        photo.update(f_stop=8, focus_mm=795)
        pull = 0.12 * (1 - math.cos(math.pi * u))
    elif not macro:
        u = (frame - 32) / 36
        angle = -36 + 14 * u
        target = [-6, 212, 24]
        radius, height, fov = 205 - 21 * u, 238 - 12 * u, 23
        photo.update(f_stop=16, focus_mm=radius)
        photo["lights"].append(
            dict(
                pos=[-94, 260, 148],
                target=target,
                size=[65, 92],
                radiance=[3.7, 3.55, 3.35],
            )
        )
        parts["gaugeShell"]["sides"] = 256
        parts["pin"]["sides"] = 80
        pull = 0.62 - 0.38 * math.cos(math.pi * u)
    else:
        u = (frame - 68) / 44
        angle = -25 + 23 * u
        target = [-10 + 4 * u, 71 + 3 * u, 70]
        radius, height, fov = 187 - 15 * u, 146 + 20 * u, 27
        pull = 1
        # Move the crema around the stationary contact point of the stream.
        parts["liquid"]["rot"] = [0, 28 * u, 0]
        for i, point in enumerate(parts["extract"]["profile"][2:-2]):
            point[0] *= 1 + 0.055 * math.sin(0.8 * i + math.tau * 3 * u)
    a = math.radians(angle)
    eye = [target[0] + radius * math.sin(a), height, target[2] + radius * math.cos(a)]
    scene["camera"] = dict(eye=eye, target=target, fov=fov)
    for name, rotation in (
        ("lever", [37 + 16 * pull, 0, 0]),
        ("pointer", [0, 0, 57 - 105 * pull]),
    ):
        part = parts[name]
        part["pos"] = part.pop("motion")[0]["pos"]
        part["rot"] = rotation
    return scene, photo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--width", type=int, default=1080)
    parser.add_argument("--spp", type=int, default=96)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=FRAMES)
    parser.add_argument("--step", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.start < args.end <= FRAMES or args.step < 1:
        parser.error("expected 0 <= start < end <= 144 and a positive step")
    if not (1 <= args.width <= 4096 and 1 <= args.spp <= 256):
        parser.error("width must be 1..4096 and spp must be 1..256")
    folder = args.out.resolve()
    folder.mkdir(parents=True)
    dial(folder / "dial.ppm")
    for i in range(args.start, args.end, args.step):
        scene, settings = shot(i, folder)
        data, config = folder / "scene.json", folder / "photo.json"
        data.write_text(json.dumps(scene))
        config.write_text(json.dumps(settings))
        subprocess.run(
            [
                ROOT / "prisma",
                "render",
                data,
                "--photo",
                config,
                "--width",
                str(args.width),
                "--spp",
                str(args.spp),
                "--out",
                folder / f"{i:03d}.png",
            ],
            check=True,
            cwd=ROOT,
        )


if __name__ == "__main__":
    main()
