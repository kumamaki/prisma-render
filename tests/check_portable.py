"""Check a relocated kit, material slots, replay, and fail-closed cases."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import zlib

cli = Path("prisma").resolve()
photo_cli = [sys.executable, Path("studio/export_photo.py").resolve()]


def run(*args, cwd=None, success=True):
    result = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    assert (result.returncode == 0) == success, (result.stdout, result.stderr)
    return result.stdout


def glb_json(data):
    return json.loads(data[20 : 20 + struct.unpack_from("<I", data, 12)[0]])


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    shots = root / "shots"
    run(sys.executable, "benchmarks/espresso/photo/takes.py", shots, "--prepare-only")
    kit = root / "kit"
    run(
        sys.executable,
        "studio/package_photo.py",
        shots / "studio.json",
        "--photo",
        shots / "studio-photo.json",
        "--out",
        kit,
        "--width",
        "80",
        "--spp",
        "4",
    )
    run(
        sys.executable,
        "studio/package_photo.py",
        shots / "studio.json",
        "--photo",
        shots / "studio-photo.json",
        "--out",
        kit,
        success=False,
    )
    moved = kit.rename(root / "relocated kit")
    shots.rename(root / "unavailable")
    run(
        cli,
        "render",
        "scene.json",
        "--photo",
        "photo.json",
        "--width",
        "80",
        "--spp",
        "4",
        "--out",
        "repeat.png",
        cwd=moved,
    )
    assert (moved / "reference.png").read_bytes() == (moved / "repeat.png").read_bytes()
    # The original export stays editable and accepts no baking options.
    plain = [cli, "export", "scene.json", "--out", "plain.glb"]
    for flag, value in [("--photo", "photo.json"), ("--tile", "6")]:
        run(*plain, flag, value, cwd=moved, success=False)
        assert not (moved / "plain.glb").exists()
    run(*plain, cwd=moved)
    assert "images" not in glb_json((moved / "plain.glb").read_bytes())
    repeat = [*photo_cli, "scene.json", "--photo", "photo.json", "--out", "repeat.glb"]
    status = json.loads(run(*repeat, cwd=moved))
    assert status["ok"] and status["images"] == 25 and status["lighting"] == "external"
    b = (moved / "model.glb").read_bytes()
    assert (moved / "repeat.glb").read_bytes() == b
    # The same materials must be reusable under different lighting.
    lighting = json.loads((moved / "photo.json").read_text())
    assert lighting["hdri"] and len(lighting["lights"]) == 2
    lighting["gain"] = 0
    lighting["lights"][0]["radiance"] = [20, 0, 0]
    (moved / "changed.json").write_text(json.dumps(lighting))
    run(
        *photo_cli,
        "scene.json",
        "--photo",
        "changed.json",
        "--out",
        "relit.glb",
        cwd=moved,
    )
    assert (moved / "relit.glb").read_bytes() == b
    run(
        cli,
        "render",
        "scene.json",
        "--photo",
        "changed.json",
        "--width",
        "80",
        "--spp",
        "4",
        "--out",
        "changed.png",
        cwd=moved,
    )
    assert (moved / "changed.png").read_bytes() != (
        moved / "reference.png"
    ).read_bytes()
    doc = glb_json(b)
    assert len(doc["images"]) == 25 and doc["animations"]
    assert all("bufferView" in x and "uri" not in x for x in doc["images"])
    assert str(root).encode() not in b
    mats = {m["name"]: m for m in doc["materials"]}
    assert "baseColorTexture" in mats["ivory"]["pbrMetallicRoughness"]
    for name in ("walnut", "chrome", "crema", "extract", "porcelain"):
        mat = mats[name]
        assert (
            "normalTexture" in mat
            and "metallicRoughnessTexture" in mat["pbrMetallicRoughness"]
        )
    for mesh in doc["meshes"]:
        p = mesh["primitives"][0]
        if "normalTexture" in doc["materials"][p["material"]]:
            assert {"TEXCOORD_0", "TANGENT"} <= p["attributes"].keys()
    run(cli, "import", "model.glb", "--out", "source.json", cwd=moved)
    assert json.loads((moved / "source.json").read_text()) == json.loads(
        (moved / "scene.json").read_text()
    )
    # A non-square PPM keeps its dimensions and exact, unlit color bytes.
    pixels = bytes([255, 0, 0, 0, 128, 0])
    (moved / "stripe.ppm").write_bytes(b"P6\n2 1\n255\n" + pixels)
    (moved / "color.json").write_text(
        json.dumps({"textures": {"ivory": {"color": "stripe.ppm"}}})
    )
    run(
        *photo_cli,
        "scene.json",
        "--photo",
        "color.json",
        "--out",
        "color.glb",
        cwd=moved,
    )
    data = (moved / "color.glb").read_bytes()
    color = glb_json(data)
    view = color["bufferViews"][color["images"][0]["bufferView"]]
    start = 28 + struct.unpack_from("<I", data, 12)[0] + view["byteOffset"]
    png = data[start : start + view["byteLength"]]
    assert struct.unpack_from(">II", png, 16) == (2, 1)
    assert zlib.decompress(png[41:-16]) == b"\x00" + pixels

    # A constant white map moves every ivory point one millimetre up.
    (moved / "white.ppm").write_bytes(b"P6\n1 1\n255\n" + bytes([255] * 3))
    (moved / "height.json").write_text(
        json.dumps(
            dict(textures=dict(ivory=dict(height="white.ppm", displacement_mm=2)))
        )
    )
    relief = [*photo_cli, "scene.json", "--photo", "height.json", "--out"]
    run(*relief, "relief.glb", "--time", "0.5", "--tile", "6", cwd=moved)
    changed = glb_json((moved / "relief.glb").read_bytes())
    imported = run(cli, "import", "relief.glb", "--out", "posed.json", cwd=moved)
    assert json.loads(imported)["time"] == 0.5

    def ivory_min(d):
        prim = next(
            m["primitives"][0]
            for m in d["meshes"]
            if d["materials"][m["primitives"][0]["material"]]["name"] == "ivory"
        )
        return d["accessors"][prim["attributes"]["POSITION"]]["min"][1]

    assert abs(ivory_min(changed) - ivory_min(doc) - 0.001) < 1e-6
    run(*relief, "model.glb", cwd=moved, success=False)
    assert (moved / "model.glb").read_bytes() == b
    for tile in ("5", "65"):
        error = run(*relief, "bad.glb", "--tile", tile, cwd=moved, success=False)
        assert "tile" in json.loads(error)["error"]
        assert not (moved / "bad.glb").exists()
    for bad in [
        {"color": "missing.ppm"},
        {"height": "white.ppm"},
    ]:
        (moved / "bad.json").write_text(json.dumps(dict(textures=dict(ivory=bad))))
        run(
            *photo_cli,
            "scene.json",
            "--photo",
            "bad.json",
            "--out",
            "bad.glb",
            cwd=moved,
            success=False,
        )
        assert not (moved / "bad.glb").exists()
print("PASS portable textured GLB, reimport, moved kit replay, output and map guards")
