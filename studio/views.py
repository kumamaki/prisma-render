#!/usr/bin/env python3
"""Frame a Studio scene from four sides and write matching camera and light files.

python3 studio/views.py SCENE.json --out NEW_DIRECTORY [--time SECONDS]
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRESETS = json.loads((ROOT / "studio/presets.json").read_text())
# Degrees around +Y from the front (+Z), degrees above the floor.
VIEWS = {"hero": (32, 24), "front": (0, 4), "side": (90, 4), "top": (0, 89)}
FOV = 30


def camera(bounds, azimuth, elevation):
    """Fit every corner of the bounds in a square frame with a margin."""
    low, high = bounds[:3], bounds[3:]
    target = [(a + b) / 2 for a, b in zip(low, high)]
    a, e = math.radians(azimuth), math.radians(elevation)
    back = [math.sin(a) * math.cos(e), math.sin(e), math.cos(a) * math.cos(e)]
    right = [math.cos(a), 0, -math.sin(a)]
    up = [-math.sin(a) * math.sin(e), math.cos(e), -math.cos(a) * math.sin(e)]
    slope = math.tan(math.radians(FOV) / 2) * 0.86
    distance = 0
    for i in range(8):
        corner = [(high if i >> k & 1 else low)[k] - target[k] for k in range(3)]
        x, y, z = (sum(p * q for p, q in zip(corner, axis)) for axis in (right, up, back))
        distance = max(distance, z + max(abs(x), abs(y)) / slope)
    eye = [round(t + distance * b, 3) for t, b in zip(target, back)]
    return {"eye": eye, "target": [round(t, 3) for t in target], "fov": FOV}


def lighting(bounds, materials):
    """Scale the tabletop rig, made for a 106 mm object: a paper sweep and marble."""
    data = json.loads((ROOT / "examples/studio/tabletop.json").read_text())
    k = max(b - a for a, b in zip(bounds[:3], bounds[3:])) / 106
    middle = [(a + b) / 2 for a, b in zip(bounds[:3], bounds[3:])]
    for light in data["lights"]:
        x, y, z = light["pos"]
        light["pos"] = [round(v, 2) for v in (middle[0] + x * k, y * k, middle[2] + z * k)]
        light["target"] = [round(v, 2) for v in middle]
        light["size"] = [round(v * k, 2) for v in light["size"]]
    data["ev"] = 0.2
    # Keep wood grain and glass edges sharp through the denoiser.
    data |= {"blue_noise": True, "detail": True}
    # Fast reads grain and anisotropy from the material. Photoreal needs a pattern.
    data["textures"] = {}
    for name, material in materials.items():
        material = {**PRESETS.get(material.get("preset"), {}), **material}
        if material.get("grain"):
            data["textures"][name] = {"pattern": "wood"}
        elif material.get("anisotropy"):
            data["textures"][name] = {"pattern": "brushed"}
        if material.get("ior", 1) > 1:
            data["bounces"] = 24  # nested glass turns black with fewer
    paper = {**data, "floor": [0.8, 0.8, 0.79], "floor_rough": 0.8,
             "floor_radius": round(500 * k, 2),
             "sweep": {"angle": VIEWS["hero"][0], "start": round(115 * k, 2), "radius": round(150 * k, 2)}}
    del paper["marble"]
    return {"paper": paper, "marble": data}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("scene")
    parser.add_argument("--out", required=True, help="new directory")
    parser.add_argument("--time", type=float, default=0)
    parser.add_argument("--width", type=int, default=512)
    args = parser.parse_args()
    scene = json.loads(Path(args.scene).read_text())
    keys = {key["time"] for part in scene["parts"].values() for key in part.get("motion", [])}
    command = [sys.executable, str(ROOT / "studio/cli.py"), "live", args.scene, "--time", str(args.time)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as worker:

        def receive():
            line = worker.stdout.readline()
            result = json.loads(line) if line else {"ok": False, "error": "worker stopped"}
            if not result["ok"]:
                worker.stdin.close()
                raise ValueError(result["error"])
            return result

        def ask(request):
            worker.stdin.write(json.dumps(request) + "\n")
            worker.stdin.flush()
            return receive()

        receive()
        # One frame that holds every key pose, so an animation can keep its camera.
        poses = []
        for time in [*sorted(keys - {args.time}), args.time]:
            ask({"time": time})
            report = ask({"inspect": True})
            poses.append(report["bounds_mm"])
        own = poses[-1]
        bounds = [pick(p[i] for p in poses) for i, pick in enumerate([min] * 3 + [max] * 3)]
        out = Path(args.out)
        out.mkdir(parents=True)
        for name, angles in VIEWS.items():
            view = camera(bounds, *angles)
            ask({"set": {"camera": view}})
            ask({"preview": {"out": str(out / f"{name}.png"), "width": args.width}})
        worker.stdin.close()
    hero = camera(bounds, *VIEWS["hero"])
    photos = {}
    for name, data in lighting(bounds, scene["materials"]).items():
        photos[name] = str(out / f"{name}.json")
        Path(photos[name]).write_text(json.dumps(data, indent=2) + "\n")
    notes = []
    if abs(own[1]) > 0.05:
        where = "above" if own[1] > 0 else "below"
        notes.append(f"lowest point is {abs(own[1]):g} mm {where} the floor at y = 0")
    if report.get("isolated_aabbs"):
        notes.append("no neighbour touches: " + ", ".join(report["isolated_aabbs"]))
    size = [round(b - a, 2) for a, b in zip(own[:3], own[3:])]
    print(json.dumps({"ok": True, "size_mm": size, "triangles": report["triangles"],
                      "notes": notes, "camera": hero, "photo": photos,
                      "views": [str(out / f"{name}.png") for name in VIEWS]}))


if __name__ == "__main__":
    try:
        main()
    except KeyError as error:
        print(json.dumps({"ok": False, "error": f"missing {error}"}))
        sys.exit(1)
    except (OSError, ValueError) as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        sys.exit(1)
