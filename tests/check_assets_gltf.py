"""Verification harness for Prisma Engine v2 Wave 1 pillar `assets-gltf`.

Checks:
1. Standalone header-only C++20 compile of include/prisma/wire_scene.hpp.
2. Full end-to-end pipeline across official Khronos glTF Sample Assets (static, textured,
   PBR with KHR_materials_{clearcoat,ior,transmission,volume,iridescence,emissive_strength},
   animated STEP/LINEAR/CUBICSPLINE, skeletal skinning, morph targets, sparse accessors):
   Python import -> PRMW v1 wire stream -> C++ wire_scene.hpp -> prisma::scene::Scene.
   Compares unique triangles, instances, materials, OpenPBR properties, world bounds,
   and animation tracks.
3. OBJ + MTL importer -> PRMW v1 wire stream -> C++ wire_scene.hpp -> prisma::scene::Scene.
4. Synthetic glTF tests covering: triangle strip/fan, normalized & byteStride accessors,
   perspective/orthographic cameras, KHR_materials_sheen, KHR_materials_anisotropy,
   KHR_texture_transform, and PPM/PNG textures.
5. Round-trip GLB export validation:
   - Built-in strict glTF 2.0 structural/schema validator (always runs).
   - Official Khronos `gltf-validator` whenever available (node_modules, PATH, or
     PRISMA_GLTF_VALIDATOR_DIR).
6. Negative security & robustness tests (truncated GLB, buffer out-of-range,
   path traversal `../`, cyclic node hierarchy, corrupt CRC-32, invalid wire index).
"""

from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "studio"))

import gltf_export_ir  # noqa: E402
import gltf_import  # noqa: E402
import obj_import  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures" / "gltf"
BIN = ROOT / "build" / "test-wire-scene"


def check_standalone_header() -> None:
    cmd = [
        "c++",
        "-std=c++20",
        "-O3",
        "-ffp-contract=off",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-pthread",
        "-fsyntax-only",
        "-I" + str(ROOT / "include"),
        "-x",
        "c++",
        "-",
    ]
    src = "#include <prisma/wire_scene.hpp>\nint main() { return 0; }\n"
    proc = subprocess.run(cmd, input=src, text=True, capture_output=True)
    assert proc.returncode == 0, f"standalone compile failed:\n{proc.stderr}"
    print("PASS standalone header-only compile (include/prisma/wire_scene.hpp)")


def validate_glb_structural(glb_bytes: bytes, label: str) -> dict:
    """Strict structural glTF 2.0 validator (runs even without Node/gltf-validator)."""
    assert len(glb_bytes) >= 20, f"{label}: GLB shorter than 20 bytes"
    magic, version, total_len = struct.unpack_from("<4sII", glb_bytes, 0)
    assert magic == b"glTF", f"{label}: invalid GLB magic"
    assert version == 2, f"{label}: invalid GLB version {version}"
    assert total_len == len(glb_bytes), f"{label}: GLB length mismatch {total_len} != {len(glb_bytes)}"

    jlen, jtype = struct.unpack_from("<II", glb_bytes, 12)
    assert jtype == 0x4E4F534A and jlen % 4 == 0, f"{label}: invalid JSON chunk header"
    assert 20 + jlen <= total_len, f"{label}: truncated JSON chunk"
    doc = json.loads(glb_bytes[20 : 20 + jlen].decode("utf-8"))
    bin_bytes = b""
    pos = 20 + jlen
    if pos < total_len:
        assert pos + 8 <= total_len, f"{label}: truncated BIN chunk header"
        blen, btype = struct.unpack_from("<II", glb_bytes, pos)
        assert btype == 0x004E4942 and blen % 4 == 0, f"{label}: invalid BIN chunk header"
        assert pos + 8 + blen == total_len, f"{label}: BIN chunk length mismatch"
        bin_bytes = glb_bytes[pos + 8 : pos + 8 + blen]

    assert doc.get("asset", {}).get("version") == "2.0", f"{label}: asset.version != 2.0"
    buffers = doc.get("buffers", [])
    views = doc.get("bufferViews", [])
    accessors = doc.get("accessors", [])
    if buffers:
        assert len(buffers) == 1 and buffers[0]["byteLength"] <= len(bin_bytes)
    for bv in views:
        assert 0 <= bv["buffer"] < len(buffers)
        assert bv.get("byteOffset", 0) >= 0 and bv["byteLength"] >= 0
        assert bv.get("byteOffset", 0) + bv["byteLength"] <= buffers[bv["buffer"]]["byteLength"]
    type_counts = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
    comp_sizes = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
    for acc in accessors:
        bv = views[acc["bufferView"]]
        elem = type_counts[acc["type"]] * comp_sizes[acc["componentType"]]
        stride = bv.get("byteStride", elem)
        off = acc.get("byteOffset", 0)
        end = off + (max(1, acc["count"]) - 1) * stride + elem if acc["count"] else off
        assert end <= bv["byteLength"], f"{label}: accessor overflows bufferView"
    # Node cycle check
    nodes = doc.get("nodes", [])
    visiting: set[int] = set()
    visited: set[int] = set()

    def dfs(ni: int) -> None:
        assert 0 <= ni < len(nodes)
        assert ni not in visiting, f"{label}: cycle in nodes"
        if ni in visited:
            return
        visiting.add(ni)
        for ch in nodes[ni].get("children", []):
            dfs(ch)
        visiting.remove(ni)
        visited.add(ni)

    for ri in range(len(nodes)):
        dfs(ri)
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            assert "POSITION" in prim["attributes"]
            if "indices" in prim:
                assert prim["indices"] < len(accessors)
            if "material" in prim:
                assert prim["material"] < len(doc.get("materials", []))
    return doc


def find_khronos_validator_runner() -> list[str] | None:
    """Locate official Khronos gltf-validator module (Node) if available."""
    candidates = [
        ROOT / "benchmarks" / "espresso" / "node_modules" / "gltf-validator",
        Path("/tmp/gltf-validator-tool/node_modules/gltf-validator"),
    ]
    env_dir = os.environ.get("PRISMA_GLTF_VALIDATOR_DIR")
    if env_dir:
        candidates.insert(0, Path(env_dir) / "node_modules" / "gltf-validator")
        candidates.insert(0, Path(env_dir))
    for c in candidates:
        pkg = c / "package.json"
        if pkg.is_file():
            return ["node", "-e", (
                f"const fs=require('fs'),v=require({json.dumps(str(c))});"
                "const p=process.argv[1];"
                "v.validateBytes(fs.readFileSync(p)).then(r=>{"
                "console.log(JSON.stringify({version:r.validatorVersion,"
                "errors:r.issues.numErrors,warnings:r.issues.numWarnings,"
                "infos:r.issues.numInfos,messages:r.issues.messages.slice(0,5)}));"
                "process.exit(r.issues.numErrors>0?1:0);"
                "}).catch(e=>{console.error(e);process.exit(2);});"
            )]
    return None


def assert_bounds_close(a: list[float], b: list[float], tol: float, label: str) -> None:
    for axis in range(3):
        diff = abs(a[axis] - b[axis])
        assert diff <= tol, f"{label} axis {axis}: {a[axis]} vs {b[axis]} (diff={diff})"


def run_cpp_stats(wire_path: Path) -> dict:
    proc = subprocess.run([str(BIN), "--stats", str(wire_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"wire_scene --stats failed: {proc.stderr}\n{proc.stdout}"
    return json.loads(proc.stdout)


def check_khronos_fixtures(tmp: Path, khronos_runner: list[str] | None) -> None:
    expected_assets = sorted(list(FIXTURES.glob("*.glb")) + list(FIXTURES.glob("*.gltf")))
    assert len(expected_assets) >= 10, f"expected >= 10 Khronos fixtures, found {len(expected_assets)}"

    khronos_reports = []
    for asset in expected_assets:
        scene = gltf_import.load_gltf(asset)
        summary = scene.summary()

        # Stream Python -> PRMW v1 binary -> C++ wire_scene.hpp
        wire_path = tmp / f"{asset.stem}.prmw"
        with wire_path.open("wb") as fh:
            gltf_import.serialize_scene_wire(scene, fh)
        cpp = run_cpp_stats(wire_path)

        assert cpp["geometries"] == summary["geometries"], (asset.name, cpp, summary)
        assert cpp["unique_triangles"] == summary["unique_triangles"], (asset.name, cpp, summary)
        assert cpp["instances"] == summary["instances"], (asset.name, cpp, summary)
        assert cpp["instanced_triangles"] == summary["instanced_triangles"], (asset.name, cpp, summary)
        assert cpp["materials"] == summary["materials"], (asset.name, cpp, summary)
        assert cpp["textures"] == summary["textures"], (asset.name, cpp, summary)
        assert cpp["skeletons"] == summary["skeletons"], (asset.name, cpp, summary)
        assert cpp["animations"] == summary["animations"], (asset.name, cpp, summary)
        assert cpp["transform_tracks"] == summary["transform_tracks"], (asset.name, cpp, summary)
        assert cpp["morph_tracks"] == summary["morph_tracks"], (asset.name, cpp, summary)
        assert_bounds_close(cpp["bounds_min"], summary["world_bounds_min"], 1e-4, f"{asset.name} min")
        assert_bounds_close(cpp["bounds_max"], summary["world_bounds_max"], 1e-4, f"{asset.name} max")

        # Round-trip GLB export & validation
        glb_bytes = gltf_export_ir.export_scene_glb(scene)
        rt_path = tmp / f"{asset.stem}.roundtrip.glb"
        rt_path.write_bytes(glb_bytes)
        validate_glb_structural(glb_bytes, asset.name)

        # Re-import round-trip GLB and confirm key invariants preserved
        rt_scene = gltf_import.load_gltf(rt_path)
        assert rt_scene.unique_triangles() == scene.unique_triangles(), asset.name
        assert len(rt_scene.instances) == len(scene.instances), asset.name
        assert len(rt_scene.materials) == len(scene.materials), asset.name

        if khronos_runner is not None:
            proc = subprocess.run([*khronos_runner, str(rt_path)], capture_output=True, text=True)
            assert proc.returncode == 0, (
                f"Khronos gltf-validator failed on {asset.name}: {proc.stdout}\n{proc.stderr}"
            )
            rep = json.loads(proc.stdout)
            assert rep["errors"] == 0, f"{asset.name} errors: {rep}"
            khronos_reports.append((asset.name, rep["version"], rep["errors"], rep["warnings"]))

        # Specific spot checks per fixture profile
        if asset.name == "InterpolationTest.glb":
            assert summary["instances"] == 10 and summary["geometries"] == 2
            assert summary["animations"] == 9
        elif asset.name == "CompareClearcoat.glb":
            assert any(m["coat"] > 0.0 for m in cpp["materials_data"])
        elif asset.name == "CompareIor.glb":
            assert any(m["transmission"] > 0.0 for m in cpp["materials_data"])
        elif asset.name == "CompareIridescence.glb":
            assert any(m["thin_film"] > 0.0 for m in cpp["materials_data"])
        elif asset.name == "EmissiveStrengthTest.glb":
            assert any(m["emission"] > 1.0 for m in cpp["materials_data"])
        elif asset.name == "RiggedSimple.glb":
            assert cpp["skeletons"] == 1 and cpp["skin_verts"] > 0
        elif asset.name == "SimpleMorph.gltf":
            assert cpp["morph_targets"] >= 1 and cpp["morph_tracks"] >= 1
        elif asset.name == "BoxTextured.glb":
            assert cpp["decoded_textures"] == 1

    print(f"PASS Khronos Sample Assets pipeline + round-trip ({len(expected_assets)} assets)")
    if khronos_reports:
        ver = khronos_reports[0][1]
        total_err = sum(r[2] for r in khronos_reports)
        total_warn = sum(r[3] for r in khronos_reports)
        print(
            f"PASS official Khronos gltf-validator {ver}: "
            f"{len(khronos_reports)} GLBs, {total_err} errors, {total_warn} warnings"
        )
        for name, _, err, warn in khronos_reports:
            if warn:
                print(f"  note: {name} errors={err} warnings={warn}")
    else:
        print("NOTE: official Khronos gltf-validator not found; ran built-in structural validator only")


def check_obj_pipeline(tmp: Path) -> None:
    # Minimal 2x2 P6 PPM texture
    ppm = b"P6\n2 2\n255\n" + bytes((255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255))
    (tmp / "albedo.ppm").write_bytes(ppm)
    mtl = """
newmtl PaintedMetal
Kd 0.8 0.2 0.1
Ks 0.5 0.5 0.5
Ns 64.0
Pm 0.75
Pr 0.22
d 0.95
Ni 1.5
map_Kd albedo.ppm

newmtl Glass
Kd 0.9 0.95 1.0
Tr 0.8
Ni 1.52
"""
    (tmp / "test.mtl").write_text(mtl, encoding="utf-8")
    obj = """
mtllib test.mtl
o QuadGroup
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
v 0.5 1.4 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vt 0.5 1.4
usemtl PaintedMetal
f 1/1 2/2 3/3 4/4 5/5
g Pane
usemtl Glass
f 1 2 3
"""
    obj_path = tmp / "test.obj"
    obj_path.write_text(obj, encoding="utf-8")
    scene = obj_import.load_obj(obj_path)
    assert scene.unique_triangles() == 4  # 5-gon (3 tris) + 1 tri
    assert len(scene.materials) == 2
    assert len(scene.textures) == 1
    assert abs(scene.materials[0].metalness - 0.75) < 1e-6
    assert abs(scene.materials[0].specular_roughness - 0.22) < 1e-6
    assert abs(scene.materials[1].transmission_weight - 0.8) < 1e-6

    wire_path = tmp / "obj.prmw"
    with wire_path.open("wb") as fh:
        gltf_import.serialize_scene_wire(scene, fh)
    cpp = run_cpp_stats(wire_path)
    assert cpp["unique_triangles"] == 4
    assert cpp["materials"] == 2
    assert cpp["decoded_textures"] == 1

    glb = gltf_export_ir.export_scene_glb(scene)
    validate_glb_structural(glb, "obj_roundtrip")
    print("PASS OBJ + MTL -> PRMW wire -> C++ Scene -> GLB round-trip")


def check_synthetic_extensions(tmp: Path, khronos_runner: list[str] | None) -> None:
    """Test TRIANGLE_STRIP, TRIANGLE_FAN, sheen, anisotropy, texture_transform, cameras."""
    # Interleaved buffer: 4 vertices (pos vec3 + uv vec2 = 20 bytes stride), then fan/strip indices
    verts = [
        0.0, 0.0, 0.0, 0.0, 0.0,
        1.0, 0.0, 0.0, 1.0, 0.0,
        1.0, 1.0, 0.0, 1.0, 1.0,
        0.0, 1.0, 0.0, 0.0, 1.0,
    ]
    buf = bytearray(struct.pack("<20f", *verts))
    strip_off = len(buf)
    buf.extend(struct.pack("<4H", 0, 1, 3, 2))
    fan_off = len(buf)
    buf.extend(struct.pack("<4H", 0, 1, 2, 3))
    png_bytes = gltf_export_ir._encode_png(2, 2, 4, bytes((255, 0, 0, 255) * 4))
    img_off = len(buf)
    buf.extend(png_bytes)

    doc = {
        "asset": {"version": "2.0"},
        "extensionsUsed": [
            "KHR_materials_sheen",
            "KHR_materials_anisotropy",
            "KHR_texture_transform",
        ],
        "buffers": [{"uri": "data:application/octet-stream;base64," + base64.b64encode(buf).decode(), "byteLength": len(buf)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 80, "byteStride": 20, "target": 34962},
            {"buffer": 0, "byteOffset": strip_off, "byteLength": 8, "target": 34963},
            {"buffer": 0, "byteOffset": fan_off, "byteLength": 8, "target": 34963},
            {"buffer": 0, "byteOffset": img_off, "byteLength": len(png_bytes)},
        ],
        "accessors": [
            {"bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": 1, "byteOffset": 0, "componentType": 5123, "count": 4, "type": "SCALAR"},
            {"bufferView": 2, "byteOffset": 0, "componentType": 5123, "count": 4, "type": "SCALAR"},
        ],
        "images": [{"bufferView": 3, "mimeType": "image/png"}],
        "textures": [{"source": 0}],
        "materials": [{
            "name": "VelvetAniso",
            "pbrMetallicRoughness": {
                "baseColorTexture": {
                    "index": 0,
                    "extensions": {"KHR_texture_transform": {"offset": [0.25, 0.5], "scale": [2.0, 3.0], "rotation": 0.4}},
                },
                "metallicFactor": 0.2,
                "roughnessFactor": 0.45,
            },
            "extensions": {
                "KHR_materials_sheen": {"sheenColorFactor": [0.8, 0.4, 0.2], "sheenRoughnessFactor": 0.35},
                "KHR_materials_anisotropy": {"anisotropyStrength": 0.65, "anisotropyRotation": 0.3},
            },
        }],
        "cameras": [
            {"type": "perspective", "perspective": {"yfov": math.radians(50.0), "znear": 0.1, "zfar": 100.0}},
            {"type": "orthographic", "orthographic": {"xmag": 2.0, "ymag": 2.0, "znear": 0.1, "zfar": 50.0}},
        ],
        "meshes": [
            {"name": "StripMesh", "primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "mode": 5, "material": 0}]},
            {"name": "FanMesh", "primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 3, "mode": 6, "material": 0}]},
        ],
        "nodes": [
            {"mesh": 0, "translation": [0, 0, 0]},
            {"mesh": 1, "translation": [2, 0, 0]},
            {"camera": 0, "translation": [0, 1, 5]},
            {"camera": 1, "translation": [0, 1, 6]},
        ],
        "scene": 0,
        "scenes": [{"nodes": [0, 1, 2, 3]}],
    }
    p = tmp / "synthetic_exts.gltf"
    p.write_text(json.dumps(doc), encoding="utf-8")
    scene = gltf_import.load_gltf(p)
    assert scene.unique_triangles() == 4
    assert len(scene.cameras) == 2
    assert scene.textures[0].has_uv_transform and scene.textures[0].uv_scale == (2.0, 3.0)
    assert abs(scene.materials[0].sheen_weight - 0.8) < 1e-6
    assert abs(scene.materials[0].specular_anisotropy - 0.65) < 1e-6

    wire_path = tmp / "synth.prmw"
    with wire_path.open("wb") as fh:
        gltf_import.serialize_scene_wire(scene, fh)
    cpp = run_cpp_stats(wire_path)
    assert cpp["cameras"] == 2 and cpp["decoded_textures"] == 1
    assert cpp["materials_data"][0]["sheen"] > 0.7
    assert cpp["materials_data"][0]["anisotropy"] > 0.6

    rt = tmp / "synth.rt.glb"
    rt_bytes = gltf_export_ir.export_scene_glb(scene)
    rt.write_bytes(rt_bytes)
    validate_glb_structural(rt_bytes, "synthetic_exts")
    if khronos_runner is not None:
        proc = subprocess.run([*khronos_runner, str(rt)], capture_output=True, text=True)
        assert proc.returncode == 0, f"validator failed synthetic_exts: {proc.stdout}\n{proc.stderr}"
    print("PASS synthetic STRIP/FAN + stride + cameras + sheen + anisotropy + texture_transform")


def check_negative_tests(tmp: Path) -> None:
    def must_fail(fn, label: str) -> None:
        try:
            fn()
            raise AssertionError(f"expected failure: {label}")
        except gltf_import.GltfError:
            pass

    # 1. Truncated GLB
    trunc = tmp / "trunc.glb"
    trunc.write_bytes(b"glTF\x02\x00\x00\x00\xff\x00\x00\x00")
    must_fail(lambda: gltf_import.load_gltf(trunc), "truncated GLB")

    # 2. Buffer out of range
    oob = tmp / "oob.gltf"
    oob.write_text(json.dumps({
        "asset": {"version": "2.0"},
        "buffers": [{"uri": "data:application/octet-stream;base64,AAAA", "byteLength": 4}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 1024}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
    }), encoding="utf-8")
    must_fail(lambda: gltf_import.load_gltf(oob), "bufferView out of range")

    # 3. Path traversal ../
    trav = tmp / "trav.gltf"
    trav.write_text(json.dumps({
        "asset": {"version": "2.0"},
        "buffers": [{"uri": "../../etc/passwd", "byteLength": 4}],
    }), encoding="utf-8")
    must_fail(lambda: gltf_import.load_gltf(trav), "glTF path traversal")

    trav_obj = tmp / "trav.obj"
    trav_obj.write_text("mtllib ../secret.mtl\n", encoding="utf-8")
    must_fail(lambda: obj_import.load_obj(trav_obj), "OBJ path traversal")

    # 4. Cyclic node hierarchy
    cyc = tmp / "cycle.gltf"
    cyc.write_text(json.dumps({
        "asset": {"version": "2.0"},
        "nodes": [{"children": [1]}, {"children": [0]}],
        "scenes": [{"nodes": [0]}],
    }), encoding="utf-8")
    must_fail(lambda: gltf_import.load_gltf(cyc), "cyclic node hierarchy")

    # 5. C++ wire negative tests
    proc = subprocess.run([str(BIN), "--negative"], capture_output=True, text=True)
    assert proc.returncode == 0, f"C++ negative tests failed: {proc.stderr}\n{proc.stdout}"
    print("PASS Python + C++ negative security tests (9/9)")


def main() -> None:
    assert BIN.is_file(), "run make build/test-wire-scene first"
    check_standalone_header()
    khronos_runner = find_khronos_validator_runner()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        check_khronos_fixtures(tmp, khronos_runner)
        check_obj_pipeline(tmp)
        check_synthetic_extensions(tmp, khronos_runner)
        check_negative_tests(tmp)


if __name__ == "__main__":
    main()
