"""Render a motion proof as a single concatenated PNG stream, without a codec."""

import argparse
import json
from pathlib import Path
import subprocess
from math import cos, pi
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "studio"))
from author import study
from cli import Session, edit
from create import lighting, orbit
from vision import coverage


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--spp", type=int, default=24)
    p.add_argument("--frames", type=int, default=48, help="per shot")
    p.add_argument(
        "--shot",
        choices=("character", "dress", "splash", "machine"),
        help="render a single shot independently",
    )
    args = p.parse_args()
    if not (2 <= args.frames <= 128):
        p.error("2..128 frames per shot")
    args.out.mkdir(parents=True, exist_ok=False)
    with (
        tempfile.TemporaryDirectory() as tmp,
        (args.out / "sequence.pngs").open("xb") as sequence,
        subprocess.Popen(
            [ROOT / "build/studio"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as worker,
    ):
        s = Session(worker)
        for name, duration, angle, color in [
            ("character", 1.6, -28, [0.48, 0.33, 0.24]),
            ("dress", 1.6, -28, [0.27, 0.35, 0.46]),
            ("splash", 0.30, 20, [0.14, 0.34, 0.48]),
            ("machine", 4, 16, [0.24, 0.32, 0.29]),
        ]:
            if args.shot and name != args.shot:
                continue
            doc = study(name)
            setup = s.update(doc)
            box = setup["bounds_mm"]
            # Center the fixed rig on the orbit, not the first frame. A rim
            # panel in an end frame would be visible to primary rays.
            mid = orbit(doc["camera"], duration, angle, 3)[1]
            photo = lighting(mid, max(b - a for a, b in zip(box, box[3:])), color)
            if name in ("character", "dress"):
                mat = "indigo" if name == "character" else "orange"
                photo["textures"] = {mat: dict(pattern="weave", scale_mm=1.6, plane="xy")}
            if name == "splash":
                photo["ev"] = 0.21
            poses = orbit(doc["camera"], duration, angle, args.frames)
            for i, pose in enumerate(poses):
                t = pose.pop("time")
                if name == "splash":
                    pose["target"][1] -= 15 * (1 - cos(pi * t / duration))
                if name == "dress":
                    pose["fov"] = 30
                    pose["target"][1] = 89
                current = edit(doc, {"camera": pose})
                status = s.update(current, t)
                _, check = coverage(s, 128)
                if check["border_pixels"] or not check["visible_pixels"]:
                    raise ValueError(f"{name} {i}: subject cropped or out of frame")
                dest = Path(tmp) / f"{name}-{i}.png"
                result = s.action(
                    {
                        "render": dict(
                            out=str(dest), photo=photo, width=args.width, spp=args.spp, device="cpu"
                        )
                    }
                )
                data = dest.read_bytes()
                sequence.write(data)
                if i in (0, args.frames // 2, args.frames - 1):
                    (args.out / dest.name).write_bytes(data)
                print(
                    json.dumps(
                        dict(
                            scene=name,
                            frame=i,
                            seconds=t,
                            bvh=status["bvh"],
                            device=result["device"],
                            triangles=status["triangles"],
                            visible=check["visible_pixels"],
                            render_ms=result["render_ms"],
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
