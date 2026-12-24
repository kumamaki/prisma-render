"""Eight original, editable CPU challenges built with the public Studio API."""

from math import cos, sin, tau
from pathlib import Path
import json
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from studio.create import Scene, brush, lighting

STUDIES = ("perfume", "berry", "machine", "sneaker", "character", "dress", "splash", "duet")


def build(subject):
    if subject == "machine":
        return json.loads((ROOT / "benchmarks/espresso/espresso.json").read_text())
    if subject == "perfume":
        s = Scene(eye=(98, 109, 300), target=(0, 73, 0))
        s.material("glass", "opticalGlass")
        s.material("amber", color=[0.99, 0.68, 0.21], metal=0, rough=0, ior=1.34)
        s.material("gold", "polishedBrass")
        s.bottle("flacon", "glass", "gold", liquid="amber", fill=0.83, drops=48)
        s.part(
            "seal",
            "cylinder",
            "gold",
            pos=[0, 57, 35],
            rot=[90, 0, 0],
            radius=12,
            height=4,
            bevel=0.8,
        )
        s.part("medallion", "torus", "gold", pos=[0, 57, 37], rot=[90, 0, 0], radius=9, tube=0.48)
    elif subject == "berry":
        s = Scene(eye=(68, 71, 131), target=(0, 38, 0), fov=36)
        s.material("ruby", color=[0.46, 0.008, 0.024], metal=0, rough=0.38, coat=0.32)
        s.material("rose", color=[0.66, 0.014, 0.038], metal=0, rough=0.4, coat=0.21)
        s.material("leaf", color=[0.084, 0.21, 0.017], metal=0, rough=0.47)
        for j, (radius, y, n) in enumerate(
            [
                (6, 7, 4),
                (15, 13, 8),
                (21, 22, 11),
                (23, 32, 13),
                (23, 42, 13),
                (19, 52, 10),
                (12, 58, 7),
            ]
        ):
            for i in range(n):
                a = tau * (i + 0.43 * j) / n
                s.part(
                    f"drupe_{j}_{i}",
                    "sphere",
                    "rose" if (i + 2 * j) % 4 == 0 else "ruby",
                    pos=[radius * cos(a), y + 0.75 * cos(7 * a), radius * sin(a)],
                    radius=6.87 + 0.48 * cos(i * 3 + j),
                    sides=22,
                )
        offset = min(p["pos"][1] - p["radius"] for p in s.parts.values())
        for p in s.parts.values():
            p["pos"][1] -= offset
        s.material("silk", color=[0.64, 0.23, 0.093], metal=0, rough=0.66)
        rng = random.Random(17)
        for name, p in list(s.parts.items()):
            x, y, z = p["pos"]
            a = rng.uniform(-0.25, 0.25)
            distance = (x * x + z * z) ** 0.5
            vx, vz = x / distance, z / distance
            for k in range(3):
                dx = vx * cos(a) - vz * sin(a)
                dz = vz * cos(a) + vx * sin(a)
                pitch = rng.uniform(-0.4, 0.4)
                if y < 16:
                    pitch = -0.37

                def strand(t, bend):
                    return [x + dx * t + dz * bend, y + pitch * t + bend, z + dz * t - dx * bend]

                s.part(
                    name + "_fiber" + str(k),
                    "sweep",
                    "silk",
                    radius=0.063,
                    sides=6,
                    path=[strand(5, 0), strand(7.5, 0.12), strand(rng.uniform(8.3, 9.3), 0.58)],
                )
                a += 0.45
        s.part("stem", "sweep", "leaf", radius=2.2, smooth=True, path=[[0, 53, 0], [0, 63, 0], [6, 76, 1]])
        s.sculpt(
            "sepals",
            "leaf",
            [brush([11, 0, 0], [15, 2.4, 5])],
            pos=[0, 62, 0],
            rot=[0, 0, -13],
            repeat=dict(count=5, spin=[0, 72, 0]),
        )
    elif subject == "sneaker":
        s = Scene(eye=(175, 118, 265), target=(0, 36, 0), fov=36)
        s.material("chalk", "porcelain")
        s.material("ink", "rubber", color=[0.021, 0.044, 0.066])
        s.material("moss", color=[0.09, 0.26, 0.145], rough=0.68, metal=0)
        s.sculpt(
            "sole",
            "chalk",
            [
                brush([-44, 13, 0], [39, 13, 31]),
                brush([11, 13, 0], [59, 12, 30]),
                brush([55, 14, 0], [34, 12, 30]),
            ],
            blend=6,
            resolution=68,
        )
        s.sculpt(
            "upper",
            "moss",
            [
                brush([-46, 35, 0], [35, 31, 29]),
                brush([-9, 31, 0], [45, 23, 28]),
                brush([37, 26, 0], [48, 14, 29]),
                brush([-46, 62, 0], [24, 28, 18], True),
            ],
            resolution=80,
            blend=6,
        )
        s.sculpt(
            "cuff",
            "ink",
            [brush([-46, 54, 0], [30, 6, 24]), brush([-46, 54, 0], [22, 13, 16], True)],
            resolution=54,
        )
        for sign in (-1, 1):
            s.part(
                "stripe" + str(sign),
                "sweep",
                "ink",
                radius=2.8,
                smooth=True,
                path=[
                    [-68, 41, sign * 21],
                    [-37, 30, sign * 28],
                    [6, 30, sign * 27],
                    [48, 34, sign * 22],
                ],
            )
        for i in range(6):
            x = -21 + i * 9
            y = [61, 58, 56, 54, 51.5, 47][i]
            s.part(
                f"lace{i}",
                "sweep",
                "chalk",
                radius=1.55,
                smooth=True,
                path=[
                    [x, y - 15, -21],
                    [x + 2, y - 4, -13],
                    [x + 3, y, 0],
                    [x + 2, y - 4, 13],
                    [x, y - 15, 21],
                ],
            )
            for side in (-1, 1):
                s.part(
                    f"eyelet{i}_{side}",
                    "torus",
                    "ink",
                    pos=[x, y - 14, side * 21],
                    rot=[side * 50, 0, 0],
                    radius=2.2,
                    tube=0.66,
                    sides=16,
                    steps=6,
                )
        s.part(
            "pull",
            "sweep",
            "ink",
            radius=2,
            smooth=True,
            path=[[-71, 45, 0], [-79, 59, 0], [-78, 66, 0], [-69, 56, 0]],
        )
        s.part(
            "tread",
            "box",
            "ink",
            size=[8, 5, 39],
            corner=2,
            bevel=1,
            pos=[-60, 2.5, 0],
            repeat=dict(count=12, step=[11, 0, 0]),
        )
    elif subject in ("character", "duet", "dress"):
        s = Scene(eye=(98, 110, 396), target=(0, 88, 0), fov=33)
        s.material("skin", color=[0.71, 0.344, 0.18], rough=0.54, metal=0)
        s.material("indigo", color=[0.05, 0.085, 0.31], rough=0.57, metal=0)
        s.material("orange", color=[0.84, 0.18, 0.028], rough=0.62, metal=0)
        s.material("hair", color=[0.066, 0.021, 0.012], rough=0.43, metal=0)
        s.material("ink", "rubber")
        s.material("cream", "porcelain")
        if subject == "duet":
            s.character(
                "alma", "skin", "indigo", "hair", "ink", "ink", pos=[-49, 0, 0], rot=[0, 33, 0]
            )
            s.character(
                "teo",
                "skin",
                "orange",
                "hair",
                "ink",
                "ink",
                pos=[51, 0, -18],
                rot=[0, -25, 0],
                smile=0.05,
                wave=False,
                skirt=False,
            )
        elif subject == "dress":
            s.character("alma", "skin", "orange", "hair", "ink", "ink", wave=False)
            s.parts["alma_skirt"].update(
                drop=58,
                flare=2.13,
                rows=21,
                acceleration=[720, -3500, 360],
                obstacles=[[0, -8, 0, 18]]
                + [[x, y, 0, r] for x in (-9, 9) for y, r in ((-24, 11), (-38, 11), (-52, 10))],
            )
        else:
            s.character("alma", "skin", "indigo", "hair", "ink", "ink")
        for name in ["alma", "teo"] if subject == "duet" else ["alma"]:
            for side in (-1, 1):
                s.part(
                    f"{name}_catch{side}",
                    "sphere",
                    "cream",
                    radius=0.56,
                    sides=10,
                    pos=[side * 7.6 - 0.38, 0.3, 19.37],
                    parent=name + "_head",
                )
            for i in range(3):
                s.part(
                    f"{name}_button{i}",
                    "sphere",
                    "cream",
                    radius=1.3,
                    sides=12,
                    pos=[0, 10 + i * 7, 12.35],
                    parent=name + "_spine",
                )
            s.part(
                name + "_collar",
                "torus",
                "cream",
                radius=10,
                tube=1.52,
                parent=name + "_spine",
                pos=[0, 36, 0],
            )
    elif subject == "splash":
        s = Scene(eye=(132, 137, 235), target=(0, 49, 0), fov=35)
        s.material("water", color=[0.49, 0.84, 0.97], rough=0, metal=0, ior=1.333)
        s.material("glass", "opticalGlass")
        s.material("ice", "porcelain", color=[0.43, 0.81, 0.91])
        s.part(
            "pour",
            "liquid",
            "water",
            pos=[0, 93, 0],
            width=85,
            pitch=7,
            lattice=7,
            floor=-85,
            velocity=[92, -60, 0],
            obstacles=[[12, -67, 0, 15]],
            resolution=64,
        )
        s.part("ice", "sphere", "ice", pos=[12, 26, 0], radius=15)
        s.part("tray", "box", "glass", size=[106, 8, 106], pos=[0, 4, 0], corner=8, bevel=2)
    else:
        raise ValueError("unknown study: " + subject)
    return s.data


def studio_lights(subject, data, span):
    rig = lighting(data["camera"], span)
    palettes = {
        "berry": [0.39, 0.20, 0.21],
        "character": [0.41, 0.33, 0.25],
        "splash": [0.20, 0.37, 0.47],
        "perfume": [0.57, 0.42, 0.27],
        "sneaker": [0.37, 0.45, 0.39],
    }
    if subject in palettes:
        rig["floor"] = palettes[subject]
    maps = {
        "ruby": "peel",
        "rose": "peel",
        "moss": "weave",
        "orange": "weave",
        "indigo": "weave",
        "gold": "brushed",
        "chalk": "glaze",
    }
    rig["textures"] = {
        k: dict(pattern=v, scale_mm=1.6, plane="xy")
        for k, v in maps.items()
        if k in data["materials"]
    }
    return rig


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1]), allow_nan=False))
