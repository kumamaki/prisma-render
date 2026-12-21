"""Wavefront OBJ + MTL importer for Prisma Engine v2 (Python 3.9+ stdlib only).

Loads:
- Vertices (v), normals (vn), UVs (vt).
- Triangular and n-gon faces (f) triangulated via fan, supporting negative relative indices.
- Groups/objects (g/o) and material assignments (usemtl / mtllib).
- MTL properties: Kd, Ks, Ns, d, Tr, Ni, Pr, Pm, map_Kd.
Emits the exact same SceneIR and PRMW v1 / PWS1 wire stream as studio/gltf_import.py.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from gltf_import import (  # noqa: E402
    COLOR_SRGB,
    GltfError,
    GeometryIR,
    InstanceIR,
    MaterialIR,
    SceneIR,
    TextureIR,
    _generate_normals,
    _normalize_vec3,
    _safe_resolve_uri,
    decode_image_bytes,
    serialize_scene_wire,
)

MAX_OBJ_BYTES = 256 * 1024 * 1024


def _parse_obj_index(token: str, count: int) -> int:
    idx = int(token)
    if idx < 0:
        resolved = count + idx
    else:
        resolved = idx - 1
    if not (0 <= resolved < count):
        raise GltfError(f"OBJ index out of range: {token} (count={count})")
    return resolved


def _parse_mtl(mtl_path: Path, scene: SceneIR) -> dict[str, int]:
    """Parse an MTL file and append MaterialIR/TextureIR entries into scene."""
    if mtl_path.stat().st_size > MAX_OBJ_BYTES:
        raise GltfError(f"MTL exceeds size limit: {mtl_path}")
    mat_ids: dict[str, int] = {}
    current: MaterialIR | None = None
    has_pr = False
    base_dir = mtl_path.parent

    def finalize() -> None:
        nonlocal current, has_pr
        if current is not None:
            scene.materials.append(current)
            mat_ids[current.name] = current.id
        current = None
        has_pr = False

    for raw_line in mtl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        key = parts[0]
        if key == "newmtl" and len(parts) >= 2:
            finalize()
            name = " ".join(parts[1:])
            current = MaterialIR(id=len(scene.materials) + 1, name=name)
        elif current is None:
            continue
        elif key == "Kd" and len(parts) >= 4:
            current.base_color = (float(parts[1]), float(parts[2]), float(parts[3]))
        elif key == "Ks" and len(parts) >= 4:
            ks = (float(parts[1]), float(parts[2]), float(parts[3]))
            if max(ks) > 0.0 and not has_pr:
                # Modest specular hint when neither Pr nor Ns was set explicitly.
                current.specular_ior = 1.5
        elif key == "Ns" and len(parts) >= 2:
            ns = max(0.0, float(parts[1]))
            if not has_pr:
                # Approximate Phong shininess -> GGX roughness.
                current.specular_roughness = max(0.04, min(1.0, math.sqrt(2.0 / (ns + 2.0))))
        elif key == "Pr" and len(parts) >= 2:
            current.specular_roughness = max(0.0, min(1.0, float(parts[1])))
            has_pr = True
        elif key == "Pm" and len(parts) >= 2:
            current.metalness = max(0.0, min(1.0, float(parts[1])))
        elif key == "d" and len(parts) >= 2:
            current.opacity = max(0.0, min(1.0, float(parts[1])))
        elif key == "Tr" and len(parts) >= 2:
            current.opacity = max(0.0, min(1.0, 1.0 - float(parts[1])))
        elif key == "Ni" and len(parts) >= 2:
            ni = float(parts[1])
            current.specular_ior = max(1.0, ni)
            if current.opacity < 0.999 and ni > 1.01:
                current.transmission_weight = 1.0 - current.opacity
        elif key == "map_Kd" and len(parts) >= 2:
            tex_ref = " ".join(parts[1:])
            tex_path = _safe_resolve_uri(base_dir, tex_ref)
            raw_img = tex_path.read_bytes()
            w, h, ch, fmt, payload, is_enc = decode_image_bytes(raw_img)
            tid = len(scene.textures) + 1
            scene.textures.append(
                TextureIR(
                    id=tid,
                    name=tex_path.name,
                    width=w,
                    height=h,
                    channels=ch,
                    format=fmt,
                    color_space=COLOR_SRGB,
                    path=str(tex_path),
                    data=payload,
                    is_encoded=is_enc,
                )
            )
            current.base_color_tex = tid

    finalize()
    return mat_ids


def load_obj(path: str | Path, flat_normals: bool = False) -> SceneIR:
    """Load a Wavefront .obj (and referenced .mtl) into a SceneIR."""
    obj_path = Path(path)
    if not obj_path.is_file():
        raise GltfError(f"OBJ file not found: {obj_path}")
    if obj_path.stat().st_size > MAX_OBJ_BYTES:
        raise GltfError(f"OBJ exceeds size limit: {obj_path}")

    scene = SceneIR(name=obj_path.stem, source_path=str(obj_path.resolve()))
    positions_pool: list[tuple[float, float, float]] = []
    normals_pool: list[tuple[float, float, float]] = []
    uvs_pool: list[tuple[float, float]] = []
    mat_ids: dict[str, int] = {}

    cur_group = obj_path.stem
    cur_mat = ""
    # Bucket faces by (group_name, material_name) so each submesh maps to one Material.
    buckets: dict[tuple[str, str], list[list[tuple[int, int | None, int | None]]]] = {}

    for raw_line in obj_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cmd = parts[0]
        if cmd == "v" and len(parts) >= 4:
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                raise GltfError("non-finite vertex in OBJ")
            positions_pool.append((x, y, z))
        elif cmd == "vn" and len(parts) >= 4:
            nx, ny, nz = float(parts[1]), float(parts[2]), float(parts[3])
            normals_pool.append(_normalize_vec3((nx, ny, nz)))
        elif cmd == "vt" and len(parts) >= 3:
            uvs_pool.append((float(parts[1]), float(parts[2])))
        elif cmd in ("o", "g") and len(parts) >= 2:
            cur_group = " ".join(parts[1:])
        elif cmd == "usemtl" and len(parts) >= 2:
            cur_mat = " ".join(parts[1:])
        elif cmd == "mtllib" and len(parts) >= 2:
            mtl_ref = " ".join(parts[1:])
            mtl_path = _safe_resolve_uri(obj_path.parent, mtl_ref)
            mat_ids.update(_parse_mtl(mtl_path, scene))
        elif cmd == "f" and len(parts) >= 4:
            face: list[tuple[int, int | None, int | None]] = []
            for tok in parts[1:]:
                comps = tok.split("/")
                vi = _parse_obj_index(comps[0], len(positions_pool))
                vti = _parse_obj_index(comps[1], len(uvs_pool)) if len(comps) > 1 and comps[1] else None
                vni = _parse_obj_index(comps[2], len(normals_pool)) if len(comps) > 2 and comps[2] else None
                face.append((vi, vti, vni))
            buckets.setdefault((cur_group, cur_mat), []).append(face)

    for (gname, mname), faces in buckets.items():
        remap: dict[tuple[int, int | None, int | None], int] = {}
        out_pos: list[tuple[float, float, float]] = []
        out_norm: list[tuple[float, float, float]] = []
        out_uv: list[tuple[float, float]] = []
        out_idx: list[int] = []
        has_all_normals = True
        has_all_uvs = True

        for face in faces:
            tri_verts: list[int] = []
            for key in face:
                if key not in remap:
                    vi, vti, vni = key
                    remap[key] = len(out_pos)
                    out_pos.append(positions_pool[vi])
                    if vni is not None:
                        out_norm.append(normals_pool[vni])
                    else:
                        has_all_normals = False
                        out_norm.append((0.0, 1.0, 0.0))
                    if vti is not None:
                        out_uv.append(uvs_pool[vti])
                    else:
                        has_all_uvs = False
                        out_uv.append((0.0, 0.0))
                tri_verts.append(remap[key])
            # Fan triangulation for triangles and convex n-gons.
            v0 = tri_verts[0]
            for i in range(1, len(tri_verts) - 1):
                out_idx.extend((v0, tri_verts[i], tri_verts[i + 1]))

        if not out_idx:
            continue
        if not has_all_normals or flat_normals:
            out_pos, out_norm, out_idx = _generate_normals(out_pos, out_idx, flat=flat_normals)
            if flat_normals:
                has_all_uvs = False

        gid = len(scene.geometries) + 1
        geo = GeometryIR(
            id=gid,
            name=gname,
            positions=out_pos,
            normals=out_norm,
            indices=out_idx,
            uvs=out_uv if has_all_uvs else [],
        )
        geo.compute_bounds()
        scene.geometries.append(geo)

        mat_id = mat_ids.get(mname, 0)
        iid = len(scene.instances) + 1
        scene.instances.append(
            InstanceIR(id=iid, name=gname, geometry_id=gid, material_id=mat_id)
        )

    return scene


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import Wavefront OBJ + MTL into Prisma PRMW v1 wire stream.")
    parser.add_argument("input", help="Path to .obj file")
    parser.add_argument("--wire", help="Write PRMW v1 binary wire stream to this path")
    parser.add_argument("--summary", help="Write JSON summary to this path (default: stdout)")
    parser.add_argument("--flat-normals", action="store_true", help="Generate flat normals")
    args = parser.parse_args(argv)

    scene = load_obj(args.input, flat_normals=args.flat_normals)
    if args.wire:
        out_path = Path(args.wire)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as fh:
            serialize_scene_wire(scene, fh)
    summary_json = json.dumps(scene.summary(), indent=2)
    if args.summary:
        s_path = Path(args.summary)
        s_path.parent.mkdir(parents=True, exist_ok=True)
        s_path.write_text(summary_json + "\n", encoding="utf-8")
    else:
        print(summary_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
