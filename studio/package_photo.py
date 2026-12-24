"""Create a relocatable Studio lighting kit with an editable, textured GLB."""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import photo
from cli import CommandParser, ERRORS, output
from model import read, require

STUDIO = Path(__file__).resolve().parent


def package(args):
    model = read(args.scene)
    cfg = read(args.photo)
    require(
        isinstance(model, dict) and isinstance(model.get("materials"), dict),
        "expected Studio materials",
    )
    # Validate the explicit settings before copying any assets.
    list(photo.settings(cfg, model["materials"]))
    dest = args.out.absolute()
    require(not dest.exists() and not dest.is_symlink(), "use a fresh package path")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp)
        assets = {}

        def copy_asset(name, ext):
            path = Path(name).resolve()
            if path not in assets:
                local = f"asset-{len(assets)}.{ext}"
                shutil.copyfile(path, root / local)
                assets[path] = local
            return assets[path]

        if "hdri" in cfg:
            cfg["hdri"] = copy_asset(cfg["hdri"], "hdr")
        for slot in cfg.get("textures", {}).values():
            for key in ("color", "normal", "height", "roughness"):
                if key in slot:
                    slot[key] = copy_asset(slot[key], "ppm")
        shutil.copyfile(args.scene, root / "scene.json")
        (root / "photo.json").write_text(json.dumps(cfg, indent=2) + "\n")
        inputs = ["scene.json", "--photo", "photo.json"]
        subprocess.run(
            [
                sys.executable,
                STUDIO / "export_photo.py",
                *inputs,
                "--out",
                "model.glb",
                "--tile",
                str(args.tile),
            ],
            cwd=root,
            check=True,
        )
        subprocess.run(
            [
                STUDIO.parent / "prisma",
                "render",
                *inputs,
                "--out",
                "reference.png",
                "--width",
                str(args.width),
                "--spp",
                str(args.spp),
            ],
            cwd=root,
            check=True,
        )
        require(
            not dest.exists() and not dest.is_symlink(),
            "destination appeared during export",
        )
        root.rename(dest)


def main():
    parser = CommandParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("scene")
    parser.add_argument("--photo", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tile", default=10, type=int)
    parser.add_argument("--width", default=512, type=int)
    parser.add_argument("--spp", default=16, type=int)
    package(parser.parse_args())


if __name__ == "__main__":
    try:
        main()
    except ERRORS as error:
        output(ok=False, error=str(error))
        sys.exit(1)
    except subprocess.CalledProcessError as error:
        # The failing child already reported its error.
        sys.exit(error.returncode)
