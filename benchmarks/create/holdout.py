"""A controlled view-completion task. All images are native, synthetic pinhole masks.

Only the two explicitly named training views reach the fitting routine. The
45-degree mask is measured afterwards. This is not a blind real-photo trial.
"""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "studio"))
from cli import Session, edit
from create import Scene, orbit
from export import png
from vision import Reference, coverage, iou, normalize


def source():
    s = Scene(eye=[0, 51, 1260], target=[0, 51, 0], fov=7.8)
    s.material("stone", "porcelain")
    s.part(
        "cup",
        "lathe",
        "stone",
        sides=96,
        profile=[
            [28, 0],
            [34, 3],
            [39, 10],
            [41, 95],
            [40, 99],
            [37, 99],
            [36, 96],
            [34, 13],
            [30, 8],
        ],
    )
    s.part(
        "handle",
        "sweep",
        "stone",
        sides=20,
        radius=6,
        path=[
            [37, 78, 0],
            [56, 78, 0],
            [65, 73, 0],
            [70, 61, 0],
            [69, 44, 0],
            [59, 33, 0],
            [37, 29, 0],
        ],
    )
    return s.data


def views(session, model, out):
    out.mkdir()
    result = {}
    for angle, cam in zip((0, 45, 90), orbit(model["camera"], seconds=1, degrees=90, keys=3)):
        cam.pop("time")
        session.update(edit(model, {"camera": cam}))
        mask, check = coverage(session, 320)
        assert check["visible_pixels"] and not check["border_pixels"], check
        rgb = b"".join(b"\x28\x50\x70" if x else b"\xff\xff\xff" for x in mask)
        path = out / f"{angle}.png"
        path.write_bytes(png(320, rgb))
        result[angle] = normalize(mask, 320, 320)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    with subprocess.Popen(
        [ROOT / "build/studio"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as worker:
        session = Session(worker)
        original = source()
        reference = views(session, original, out / "source")
        (out / "source/scene.json").write_text(json.dumps(original, indent=2) + "\n")
        front, side = Reference(out / "source/0.png"), Reference(out / "source/90.png")
        summary = {}
        for label, mode, two in [
            ("lathe", "lathe", False),
            ("loft", "loft", False),
            ("front", "hull", False),
            ("front-side", "hull", True),
            ("inflate", "inflate", False),
        ]:
            fitted = front.model(99, mode, side=side if two else None)
            # Matched optics and orbit radius. The automatic single-view
            # framing can clip corners at 45 degrees.
            fitted["camera"] = original["camera"]
            predicted = views(session, fitted, out / label)
            recipe = json.dumps(fitted, indent=2) + "\n"
            (out / label / "scene.json").write_text(recipe)
            summary[label] = dict(
                training_degrees=[0, 90] if two else [0],
                holdout_degrees=[45] if two else [45, 90],
                sha256=sha256(recipe.encode()).hexdigest(),
                silhouette_iou={a: iou(reference[a], p) for a, p in predicted.items()},
            )
    (out / "holdout.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, entry in summary.items():
        print(
            name, "0 / 45 / 90 degrees:", *[round(v, 4) for v in entry["silhouette_iou"].values()]
        )


if __name__ == "__main__":
    main()
