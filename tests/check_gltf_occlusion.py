"""Check linear occlusion maps and their per-material strength through GLB export."""

import json
from pathlib import Path
import struct
import subprocess
import tempfile

from check_assets_gltf import (
    FIXTURES,
    find_khronos_validator_runner,
    gltf_export_ir,
    gltf_import,
    validate_glb_structural,
)


def check_occlusion(tmp: Path) -> None:
    raw = (FIXTURES / "BoxTextured.glb").read_bytes()
    doc = validate_glb_structural(raw, "BoxTextured")
    doc["buffers"][0]["uri"] = "box.bin"
    json_end = 20 + struct.unpack_from("<I", raw, 12)[0]
    (tmp / "box.bin").write_bytes(raw[json_end + 8 :])  # Skip the BIN chunk header.
    source = tmp / "box.gltf"
    material = doc["materials"][0]
    runner = find_khronos_validator_runner()

    # The same source image can serve both linear data and sRGB color.
    for strength, packed in ((None, False), (0, False), (0.25, True), (1, True)):
        if packed:
            material["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {"index": 0}
        slot = {"index": 0}
        if strength is not None:
            slot["strength"] = strength
        material["occlusionTexture"] = slot
        source.write_text(json.dumps(doc))
        scene = gltf_import.load_gltf(source)
        out = gltf_export_ir.export_scene_glb(scene)
        result = validate_glb_structural(out, "occlusion")["materials"][0]
        ao = result["occlusionTexture"]
        pbr = result["pbrMetallicRoughness"]
        assert ao.get("strength", 1.0) == slot.get("strength", 1.0)
        if packed:
            assert ao["index"] == pbr["metallicRoughnessTexture"]["index"]
            assert "strength" not in pbr["metallicRoughnessTexture"]
        output = tmp / "result.glb"
        output.write_bytes(out)
        if runner:
            subprocess.run([*runner, str(output)], check=True, stdout=subprocess.PIPE)
        restored = gltf_import.load_gltf(output)
        mat = restored.materials[0]
        assert mat.occlusion_tex and mat.occlusion_tex != mat.base_color_tex
        assert restored.textures[mat.occlusion_tex - 1].color_space == gltf_import.COLOR_LINEAR
        assert mat.occlusion_strength == slot.get("strength", 1.0)

    for invalid in (-0.1, 1.1, True, "0.5"):
        material["occlusionTexture"]["strength"] = invalid
        source.write_text(json.dumps(doc))
        try:
            gltf_import.load_gltf(source)
        except gltf_import.GltfError as error:
            assert "occlusion" in str(error)
        else:
            raise AssertionError(f"accepted invalid occlusion strength {invalid!r}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmpdir:
        check_occlusion(Path(tmpdir))
    print("PASS GLB occlusion, shared linear maps and strength")
