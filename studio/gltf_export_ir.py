"""Round-trip glTF 2.0 / GLB exporter from Prisma SceneIR (Python 3.9+ stdlib only).

Exports geometries (positions, normals, UVs, tangents, skin weights, morph targets),
OpenPBR materials + KHR_materials_* extensions, embedded textures (PNG/JPEG),
node hierarchies/instances (sharing unique meshes), cameras, skeletons, and
animation clips (STEP, LINEAR, CUBICSPLINE) into a valid glTF 2.0 GLB container.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any
import zlib

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from gltf_import import (  # noqa: E402
    FILTER_LINEAR,
    FILTER_NEAREST,
    INTERP_CUBICSPLINE,
    INTERP_LINEAR,
    INTERP_STEP,
    PUNCTUAL,
    SceneIR,
    TEX_FORMAT_RGB8,
    TextureIR,
    WRAP_CLAMP,
    WRAP_MIRROR,
    WRAP_REPEAT,
    load_gltf,
)
from obj_import import load_obj  # noqa: E402

_GL_WRAP = {WRAP_REPEAT: 10497, WRAP_CLAMP: 33071, WRAP_MIRROR: 33648}
_GL_FILTER = {FILTER_NEAREST: 9728, FILTER_LINEAR: 9729}
_INTERP_STR = {INTERP_STEP: "STEP", INTERP_LINEAR: "LINEAR", INTERP_CUBICSPLINE: "CUBICSPLINE"}


def _encode_png(width: int, height: int, channels: int, raw: bytes) -> bytes:
    """Minimal stdlib PNG encoder for RGB8/RGBA8 raw pixels."""
    color_type = 2 if channels == 3 else 6
    stride = width * channels
    rows = bytearray()
    for y in range(height):
        rows.append(0)
        rows.extend(raw[y * stride : (y + 1) * stride])

    def chunk(tag: bytes, body: bytes) -> bytes:
        crc = zlib.crc32(tag + body) & 0xFFFFFFFF
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(rows), 3))
        + chunk(b"IEND", b"")
    )


def _normalize_quat(q: tuple[float, ...]) -> tuple[float, float, float, float]:
    qx, qy, qz, qw = q[0], q[1], q[2], q[3]
    ln = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if ln <= 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    inv = 1.0 / ln
    return (qx * inv, qy * inv, qz * inv, qw * inv)


def _quat_from_basis(
    right: tuple[float, float, float],
    up: tuple[float, float, float],
    back: tuple[float, float, float],
) -> list[float]:
    m00, m01, m02 = right[0], up[0], back[0]
    m10, m11, m12 = right[1], up[1], back[1]
    m20, m21, m22 = right[2], up[2], back[2]
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw, qx, qy, qz = 0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        qw, qx, qy, qz = (m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        qw, qx, qy, qz = (m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        qw, qx, qy, qz = (m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s
    return list(_normalize_quat((qx, qy, qz, qw)))


def _texture_png_bytes(tex: TextureIR) -> tuple[bytes, str]:
    if tex.is_encoded and tex.data:
        mime = "image/jpeg" if tex.data.startswith(b"\xff\xd8") else "image/png"
        return tex.data, mime
    if tex.data and tex.width > 0 and tex.height > 0:
        ch = 3 if tex.format == TEX_FORMAT_RGB8 else 4
        return _encode_png(tex.width, tex.height, ch, tex.data), "image/png"
    # Fallback 1x1 white PNG if raw pixels were unavailable.
    return _encode_png(1, 1, 4, bytes((255, 255, 255, 255))), "image/png"


def _norm3(v: tuple[float, float, float]) -> tuple[float, float, float]:
    ln = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if ln <= 1e-12:
        return (0.0, 1.0, 0.0)
    return (v[0] / ln, v[1] / ln, v[2] / ln)


def _cross3(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _clean_mat4(m: list[float]) -> list[float]:
    return [float(x) if math.isfinite(x) else 0.0 for x in m]


def _is_identity_mat4(m: list[float], tol: float = 1e-6) -> bool:
    ident = (
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    )
    return len(m) == 16 and all(abs(a - b) <= tol for a, b in zip(m, ident))


def export_scene_glb(scene: SceneIR) -> bytes:
    """Export a SceneIR to valid glTF 2.0 GLB bytes."""
    buf = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []
    samplers: list[dict[str, Any]] = []
    textures: list[dict[str, Any]] = []
    materials: list[dict[str, Any]] = []
    meshes: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    cameras: list[dict[str, Any]] = []
    skins: list[dict[str, Any]] = []
    animations: list[dict[str, Any]] = []
    extensions_used: set[str] = set()

    def align4() -> None:
        rem = len(buf) % 4
        if rem:
            buf.extend(b"\x00" * (4 - rem))

    def add_view(data: bytes, target: int = 0) -> int:
        align4()
        idx = len(buffer_views)
        bv: dict[str, Any] = {
            "buffer": 0,
            "byteOffset": len(buf),
            "byteLength": len(data),
        }
        if target:
            bv["target"] = target
        buffer_views.append(bv)
        buf.extend(data)
        return idx

    def add_accessor(
        data: bytes,
        comp_type: int,
        atype: str,
        count: int,
        target: int = 0,
        vmin: list[float] | None = None,
        vmax: list[float] | None = None,
        normalized: bool = False,
    ) -> int:
        bv_idx = add_view(data, target=target)
        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "type": atype,
            "count": count,
        }
        if vmin is not None and vmax is not None:
            acc["min"] = vmin
            acc["max"] = vmax
        if normalized:
            acc["normalized"] = True
        idx = len(accessors)
        accessors.append(acc)
        return idx

    def pack_vec_accessor(
        values: list[tuple[float, ...]],
        atype: str,
        target: int = 0,
        include_minmax: bool = False,
    ) -> int:
        flat = [float(c) for item in values for c in item]
        data = struct.pack(f"<{len(flat)}f", *flat)
        vmin = vmax = None
        if include_minmax and values:
            dim = len(values[0])
            vmin = [min(item[d] for item in values) for d in range(dim)]
            vmax = [max(item[d] for item in values) for d in range(dim)]
        return add_accessor(data, 5126, atype, len(values), target=target, vmin=vmin, vmax=vmax)

    # 1. Textures / Images / Samplers
    tex_id_to_idx: dict[int, int] = {}
    tex_id_to_ir: dict[int, TextureIR] = {}
    for tex in scene.textures:
        img_bytes, mime = _texture_png_bytes(tex)
        bv_idx = add_view(img_bytes)
        img_idx = len(images)
        images.append({"bufferView": bv_idx, "mimeType": mime, "name": tex.name or f"image_{img_idx}"})
        smp_idx = len(samplers)
        samplers.append(
            {
                "wrapS": _GL_WRAP.get(tex.wrap_u, 10497),
                "wrapT": _GL_WRAP.get(tex.wrap_v, 10497),
                "magFilter": _GL_FILTER.get(tex.filter, 9729),
                "minFilter": _GL_FILTER.get(tex.filter, 9729),
            }
        )
        tidx = len(textures)
        textures.append({"source": img_idx, "sampler": smp_idx, "name": tex.name or f"tex_{tidx}"})
        tex_id_to_idx[tex.id] = tidx
        tex_id_to_ir[tex.id] = tex

    def tex_info(tid: int) -> dict[str, Any] | None:
        if not tid or tid not in tex_id_to_idx:
            return None
        info: dict[str, Any] = {"index": tex_id_to_idx[tid]}
        tex = tex_id_to_ir[tid]
        if tex.tex_coord:
            info["texCoord"] = tex.tex_coord
        if tex.has_uv_transform:
            info["extensions"] = {
                "KHR_texture_transform": {
                    "offset": [tex.uv_offset[0], tex.uv_offset[1]],
                    "scale": [tex.uv_scale[0], tex.uv_scale[1]],
                    "rotation": tex.uv_rotation,
                }
            }
            if tex.tex_coord_override is not None:
                info["extensions"]["KHR_texture_transform"]["texCoord"] = tex.tex_coord_override
            extensions_used.add("KHR_texture_transform")
        return info

    # 2. Materials (OpenPBR -> glTF 2.0 PBR + KHR_materials_*)
    mat_id_to_idx: dict[int, int] = {}
    for m in scene.materials:
        pbr: dict[str, Any] = {
            "baseColorFactor": [
                max(0.0, min(1.0, m.base_color[0])),
                max(0.0, min(1.0, m.base_color[1])),
                max(0.0, min(1.0, m.base_color[2])),
                max(0.0, min(1.0, m.opacity)),
            ],
            "metallicFactor": max(0.0, min(1.0, m.metalness)),
            "roughnessFactor": max(0.0, min(1.0, m.specular_roughness)),
        }
        bct = tex_info(m.base_color_tex)
        if bct:
            pbr["baseColorTexture"] = bct
        mrt = tex_info(m.metallic_tex or m.roughness_tex)
        if mrt:
            pbr["metallicRoughnessTexture"] = mrt

        mat: dict[str, Any] = {"name": m.name or f"mat_{m.id}", "pbrMetallicRoughness": pbr}
        ao = tex_info(m.occlusion_tex)
        if ao:
            ao["strength"] = m.occlusion_strength
            mat["occlusionTexture"] = ao
        if m.normal_tex:
            nt = tex_info(m.normal_tex)
            if nt:
                nt["scale"] = m.normal_scale
                mat["normalTexture"] = nt
        if m.emission_luminance > 0.0:
            strength = m.emissive_strength if m.emissive_strength > 1.0 else max(1.0, m.emission_luminance)
            scale = m.emission_luminance / strength if strength > 0.0 else 0.0
            mat["emissiveFactor"] = [
                max(0.0, min(1.0, m.emission_color[0] * scale)),
                max(0.0, min(1.0, m.emission_color[1] * scale)),
                max(0.0, min(1.0, m.emission_color[2] * scale)),
            ]
            if strength > 1.0:
                mat.setdefault("extensions", {})["KHR_materials_emissive_strength"] = {
                    "emissiveStrength": strength
                }
        if m.emission_tex:
            et = tex_info(m.emission_tex)
            if et:
                mat["emissiveTexture"] = et
        if m.alpha_mode in ("MASK", "BLEND"):
            mat["alphaMode"] = m.alpha_mode
            if m.alpha_mode == "MASK":
                mat["alphaCutoff"] = max(0.0, min(1.0, m.alpha_cutoff))
        if m.double_sided:
            mat["doubleSided"] = True

        # KHR material extensions
        exts = mat.setdefault("extensions", {})
        if abs(m.specular_ior - 1.5) > 1e-4 or "KHR_materials_ior" in m.extensions_seen:
            exts["KHR_materials_ior"] = {"ior": max(1.0, m.specular_ior)}
        if m.transmission_weight > 0.0:
            exts["KHR_materials_transmission"] = {
                "transmissionFactor": max(0.0, min(1.0, m.transmission_weight))
            }
        if m.transmission_depth > 0.0 or m.volume_thickness > 0.0:
            vol: dict[str, Any] = {
                "thicknessFactor": max(0.0, m.volume_thickness),
                "attenuationColor": [
                    max(0.0, min(1.0, m.transmission_color[0])),
                    max(0.0, min(1.0, m.transmission_color[1])),
                    max(0.0, min(1.0, m.transmission_color[2])),
                ],
            }
            if m.transmission_depth > 0.0:
                vol["attenuationDistance"] = m.transmission_depth
            exts["KHR_materials_volume"] = vol
        if m.coat_weight > 0.0:
            exts["KHR_materials_clearcoat"] = {
                "clearcoatFactor": max(0.0, min(1.0, m.coat_weight)),
                "clearcoatRoughnessFactor": max(0.0, min(1.0, m.coat_roughness)),
            }
        if m.sheen_weight > 0.0:
            exts["KHR_materials_sheen"] = {
                "sheenColorFactor": [
                    max(0.0, min(1.0, m.sheen_color[0] * m.sheen_weight)),
                    max(0.0, min(1.0, m.sheen_color[1] * m.sheen_weight)),
                    max(0.0, min(1.0, m.sheen_color[2] * m.sheen_weight)),
                ],
                "sheenRoughnessFactor": max(0.0, min(1.0, m.sheen_roughness)),
            }
        if m.specular_anisotropy > 0.0:
            exts["KHR_materials_anisotropy"] = {
                "anisotropyStrength": max(0.0, min(1.0, m.specular_anisotropy)),
                "anisotropyRotation": m.specular_rotation,
            }
        if m.thin_film_weight > 0.0:
            exts["KHR_materials_iridescence"] = {
                "iridescenceFactor": max(0.0, min(1.0, m.thin_film_weight)),
                "iridescenceIor": max(1.0, m.thin_film_ior),
                "iridescenceThicknessMaximum": max(0.0, m.thin_film_thickness_nm),
            }
        if exts:
            extensions_used.update(exts.keys())
        else:
            del mat["extensions"]

        mat_id_to_idx[m.id] = len(materials)
        materials.append(mat)

    # 3. Unique Geometries -> glTF meshes (shared across instances)
    geo_cache: dict[tuple[int, int], int] = {}
    geo_by_id = {g.id: g for g in scene.geometries}
    # Build primitive payload once per unique geometry_id.
    prim_payload: dict[int, dict[str, Any]] = {}
    for g in scene.geometries:
        if not g.positions or not g.indices:
            continue
        pos_acc = pack_vec_accessor(g.positions, "VEC3", target=34962, include_minmax=True)
        attrs: dict[str, int] = {"POSITION": pos_acc}
        if len(g.normals) == len(g.positions):
            norm_list = [_norm3(n) for n in g.normals]
            attrs["NORMAL"] = pack_vec_accessor(norm_list, "VEC3", target=34962)
        if g.uvs or g.extra_uvs:
            for index, coords in enumerate((g.uvs, *g.extra_uvs)):
                if len(coords) != len(g.positions):
                    raise ValueError(f"TEXCOORD_{index} count mismatch")
                attrs[f"TEXCOORD_{index}"] = pack_vec_accessor(coords, "VEC2", target=34962)
        if len(g.tangents) == len(g.positions):
            # Ensure tangent xyz is unit length and w is ±1 for glTF validator.
            clean_t = []
            for tx, ty, tz, tw in g.tangents:
                nx, ny, nz = _norm3((tx, ty, tz))
                clean_t.append((nx, ny, nz, 1.0 if tw >= 0.0 else -1.0))
            attrs["TANGENT"] = pack_vec_accessor(clean_t, "VEC4", target=34962)
        if len(g.joints) == len(g.positions) and len(g.weights) == len(g.positions):
            j_data = struct.pack(
                f"<{len(g.joints) * 4}H", *(j for j4 in g.joints for j in j4)
            )
            attrs["JOINTS_0"] = add_accessor(j_data, 5123, "VEC4", len(g.joints), target=34962)
            # Normalize weights so sum == 1.0 (required by glTF 2.0 validator).
            clean_w = []
            for w4 in g.weights:
                s = sum(max(0.0, x) for x in w4)
                if s > 1e-8:
                    clean_w.append(tuple(max(0.0, x) / s for x in w4))
                else:
                    clean_w.append((1.0, 0.0, 0.0, 0.0))
            attrs["WEIGHTS_0"] = pack_vec_accessor(clean_w, "VEC4", target=34962)

        idx_data = struct.pack(f"<{len(g.indices)}I", *g.indices)
        idx_acc = add_accessor(idx_data, 5125, "SCALAR", len(g.indices), target=34963)
        prim: dict[str, Any] = {"attributes": attrs, "indices": idx_acc}

        if g.morph_targets:
            targets_list: list[dict[str, int]] = []
            for mt in g.morph_targets:
                td: dict[str, int] = {}
                if len(mt.position_deltas) == len(g.positions):
                    td["POSITION"] = pack_vec_accessor(
                        mt.position_deltas, "VEC3", target=34962, include_minmax=True
                    )
                if len(mt.normal_deltas) == len(g.positions):
                    td["NORMAL"] = pack_vec_accessor(mt.normal_deltas, "VEC3", target=34962)
                if len(mt.tangent_deltas) == len(g.positions):
                    td["TANGENT"] = pack_vec_accessor(mt.tangent_deltas, "VEC3", target=34962)
                if td:
                    targets_list.append(td)
            if targets_list:
                prim["targets"] = targets_list
        prim_payload[g.id] = prim

    # 4. Skeletons -> joint nodes + skins
    root_nodes: list[int] = []
    skel_id_to_idx: dict[int, int] = {}
    skel_joint_nodes: dict[tuple[int, int], int] = {}  # (skeleton_id, joint_idx) -> glTF node_idx
    for sk in scene.skeletons:
        j_node_indices: list[int] = []
        for jidx, j in enumerate(sk.joints):
            ni = len(nodes)
            nodes.append({"name": j.name or f"joint_{jidx}", "matrix": _clean_mat4(j.local_bind)})
            j_node_indices.append(ni)
            skel_joint_nodes[(sk.id, jidx)] = ni
        for jidx, j in enumerate(sk.joints):
            if 0 <= j.parent < len(j_node_indices):
                nodes[j_node_indices[j.parent]].setdefault("children", []).append(j_node_indices[jidx])
            else:
                root_nodes.append(j_node_indices[jidx])
        ibm_flat = [float(x) for j in sk.joints for x in j.inverse_bind]
        ibm_acc = add_accessor(
            struct.pack(f"<{len(ibm_flat)}f", *ibm_flat), 5126, "MAT4", len(sk.joints)
        )
        skel_id_to_idx[sk.id] = len(skins)
        skins.append(
            {
                "name": sk.name or f"skin_{sk.id}",
                "joints": j_node_indices,
                "inverseBindMatrices": ibm_acc,
            }
        )

    # 5. Instances -> nodes referencing shared meshes
    inst_id_to_node: dict[int, int] = {}
    for inst in scene.instances:
        if inst.geometry_id not in prim_payload:
            continue
        key = (inst.geometry_id, inst.material_id)
        if key not in geo_cache:
            prim = dict(prim_payload[inst.geometry_id])
            if inst.material_id and inst.material_id in mat_id_to_idx:
                prim["material"] = mat_id_to_idx[inst.material_id]
            mesh_idx = len(meshes)
            g = geo_by_id[inst.geometry_id]
            mesh_doc: dict[str, Any] = {"name": g.name or f"mesh_{g.id}", "primitives": [prim]}
            if inst.morph_weights and "targets" in prim:
                mesh_doc["weights"] = list(inst.morph_weights)
            meshes.append(mesh_doc)
            geo_cache[key] = mesh_idx
        node: dict[str, Any] = {
            "name": inst.name or f"inst_{inst.id}",
            "mesh": geo_cache[key],
        }
        if inst.skeleton_id and inst.skeleton_id in skel_id_to_idx:
            # Per glTF 2.0 spec, local transform of a skinned mesh node is ignored;
            # omitting it prevents NODE_SKINNED_MESH_LOCAL_TRANSFORMS warnings.
            node["skin"] = skel_id_to_idx[inst.skeleton_id]
        elif not _is_identity_mat4(inst.transform):
            node["matrix"] = _clean_mat4(inst.transform)
        nidx = len(nodes)
        nodes.append(node)
        root_nodes.append(nidx)
        inst_id_to_node[inst.id] = nidx

    # 6. Cameras
    for c in scene.cameras:
        cidx = len(cameras)
        if c.projection_type == "orthographic":
            cameras.append(
                {
                    "name": c.name or f"camera_{c.id}",
                    "type": "orthographic",
                    "orthographic": {
                        "xmag": max(1e-4, c.xmag),
                        "ymag": max(1e-4, c.ymag),
                        "znear": max(1e-5, c.znear),
                        "zfar": max(c.znear + 1e-3, c.zfar),
                    },
                }
            )
        else:
            cameras.append(
                {
                    "name": c.name or f"camera_{c.id}",
                    "type": "perspective",
                    "perspective": {
                        "yfov": max(1e-3, min(math.pi - 1e-3, math.radians(c.fov_deg))),
                        "znear": max(1e-5, c.znear),
                        "zfar": max(c.znear + 1e-3, c.zfar),
                    },
                }
            )
        fwd = _norm3((c.target[0] - c.eye[0], c.target[1] - c.eye[1], c.target[2] - c.eye[2]))
        back = (-fwd[0], -fwd[1], -fwd[2])
        right = _norm3(_cross3(c.up, back))
        up = _cross3(back, right)
        nidx = len(nodes)
        nodes.append(
            {
                "name": c.name or f"camera_{c.id}",
                "camera": cidx,
                "translation": list(c.eye),
                "rotation": _quat_from_basis(right, up, back),
            }
        )
        root_nodes.append(nidx)

    # 7. Animations (ensure animated target nodes use TRS instead of matrix per glTF 2.0 spec)
    def ensure_trs_node(nidx: int) -> None:
        node = nodes[nidx]
        if "matrix" not in node:
            return
        m = node.pop("matrix")
        sx = math.sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]) or 1.0
        sy = math.sqrt(m[4] * m[4] + m[5] * m[5] + m[6] * m[6]) or 1.0
        sz = math.sqrt(m[8] * m[8] + m[9] * m[9] + m[10] * m[10]) or 1.0
        rx = (m[0] / sx, m[1] / sx, m[2] / sx)
        ry = (m[4] / sy, m[5] / sy, m[6] / sy)
        rz = (m[8] / sz, m[9] / sz, m[10] / sz)
        node["translation"] = [m[12], m[13], m[14]]
        node["rotation"] = _quat_from_basis(rx, ry, rz)
        node["scale"] = [sx, sy, sz]

    inst_by_id = {inst.id: inst for inst in scene.instances}
    for clip in scene.animations:
        samplers_a: list[dict[str, Any]] = []
        channels_a: list[dict[str, Any]] = []

        def emit_track(
            target_node: int,
            path: str,
            kfs: list[Any],
            interp: int,
            atype: str,
            is_quat: bool = False,
        ) -> None:
            if not kfs:
                return
            ensure_trs_node(target_node)
            times = [(float(k.time),) for k in kfs]
            t_acc = pack_vec_accessor(times, "SCALAR", include_minmax=True)
            vals: list[tuple[float, ...]] = []
            for k in kfs:
                v = _normalize_quat(k.value) if is_quat else tuple(float(x) for x in k.value)
                if interp == INTERP_CUBICSPLINE:
                    in_t = tuple(float(x) for x in k.in_tangent)
                    out_t = tuple(float(x) for x in k.out_tangent)
                    vals.extend((in_t, v, out_t))
                else:
                    vals.append(v)
            o_acc = pack_vec_accessor(vals, atype)
            sidx = len(samplers_a)
            samplers_a.append(
                {
                    "input": t_acc,
                    "output": o_acc,
                    "interpolation": _INTERP_STR.get(interp, "LINEAR"),
                }
            )
            channels_a.append({"sampler": sidx, "target": {"node": target_node, "path": path}})

        for tr in clip.transform_tracks:
            if tr.target_joint != 0xFFFFFFFF:
                inst = inst_by_id.get(tr.target_instance)
                if not inst:
                    continue
                tn = skel_joint_nodes.get((inst.skeleton_id, tr.target_joint))
            else:
                tn = inst_id_to_node.get(tr.target_instance)
            if tn is None:
                continue
            emit_track(tn, "translation", tr.translations, tr.interpolation, "VEC3")
            emit_track(tn, "rotation", tr.rotations, tr.interpolation, "VEC4", is_quat=True)
            emit_track(tn, "scale", tr.scales, tr.interpolation, "VEC3")

        # Group morph tracks by (target_instance, interpolation) for glTF multi-weight outputs.
        morph_groups: dict[tuple[int, int], list[Any]] = {}
        for mt in clip.morph_tracks:
            morph_groups.setdefault((mt.target_instance, mt.interpolation), []).append(mt)
        for (iid, interp), tracks in morph_groups.items():
            tn = inst_id_to_node.get(iid)
            if tn is None:
                continue
            tracks.sort(key=lambda t: t.target_index)
            inst = inst_by_id.get(iid)
            n_targets = len(inst.morph_weights) if (inst and inst.morph_weights) else (max(t.target_index for t in tracks) + 1)
            by_idx = {t.target_index: t for t in tracks}
            sample_track = tracks[0]
            if not sample_track.weights:
                continue
            kcount = len(sample_track.weights)
            if any(len(t.weights) != kcount for t in tracks):
                continue
            times = [(float(sample_track.weights[k].time),) for k in range(kcount)]
            t_acc = pack_vec_accessor(times, "SCALAR", include_minmax=True)
            out_scalars: list[tuple[float, ...]] = []
            for k in range(kcount):
                if interp == INTERP_CUBICSPLINE:
                    for part in ("in_tangent", "value", "out_tangent"):
                        for ti in range(n_targets):
                            tr = by_idx.get(ti)
                            out_scalars.append((float(getattr(tr.weights[k], part)[0]) if tr else 0.0,))
                else:
                    for ti in range(n_targets):
                        tr = by_idx.get(ti)
                        out_scalars.append((float(tr.weights[k].value[0]) if tr else 0.0,))
            o_acc = pack_vec_accessor(out_scalars, "SCALAR")
            sidx = len(samplers_a)
            samplers_a.append(
                {
                    "input": t_acc,
                    "output": o_acc,
                    "interpolation": _INTERP_STR.get(interp, "LINEAR"),
                }
            )
            channels_a.append({"sampler": sidx, "target": {"node": tn, "path": "weights"}})

        if channels_a:
            animations.append(
                {"name": clip.name or f"anim_{clip.id}", "samplers": samplers_a, "channels": channels_a}
            )

    # Static light nodes share definitions and may refer to parents that come later.
    if scene.punctual_nodes:
        light_ids = {lid: i for i, lid in enumerate(sorted(scene.punctual_lights))}
        node_ids = {nid: len(nodes) + i for i, nid in enumerate(sorted(scene.punctual_nodes))}
        for nid in node_ids:
            source = scene.punctual_nodes[nid]
            node = dict(source.local)
            if source.light is not None:
                node["extensions"] = {PUNCTUAL: {"light": light_ids[source.light]}}
            nodes.append(node)
        for nid, idx in node_ids.items():
            parent = scene.punctual_nodes[nid].parent
            if parent is None:
                root_nodes.append(idx)
            else:
                nodes[node_ids[parent]].setdefault("children", []).append(idx)

    # Assemble valid glTF 2.0 JSON + GLB container.
    if not nodes:
        nodes.append({"name": scene.name or "empty"})
        root_nodes.append(0)
    doc: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "Prisma Engine v2 gltf_export_ir"},
        "scene": 0,
        "scenes": [{"name": scene.name or "Scene", "nodes": root_nodes}],
        "nodes": nodes,
    }
    if meshes:
        doc["meshes"] = meshes
    if materials:
        doc["materials"] = materials
    if textures:
        doc["textures"] = textures
        doc["images"] = images
        doc["samplers"] = samplers
    if cameras:
        doc["cameras"] = cameras
    if skins:
        doc["skins"] = skins
    if animations:
        doc["animations"] = animations
    if accessors:
        doc["accessors"] = accessors
    if buffer_views:
        doc["bufferViews"] = buffer_views
    if buf:
        doc["buffers"] = [{"byteLength": len(buf)}]
    if scene.punctual_nodes:
        extensions_used.add(PUNCTUAL)
        doc["extensions"] = {PUNCTUAL: {"lights": [scene.punctual_lights[i] for i in light_ids]}}
    required = extensions_used.intersection(scene.extensions_required)
    if required:
        doc["extensionsRequired"] = sorted(required)
    if extensions_used:
        doc["extensionsUsed"] = sorted(extensions_used)

    json_bytes = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode("utf-8")
    json_pad = (-len(json_bytes)) % 4
    json_bytes += b" " * json_pad
    bin_pad = (-len(buf)) % 4
    if bin_pad:
        buf.extend(b"\x00" * bin_pad)

    if buf:
        total_len = 12 + 8 + len(json_bytes) + 8 + len(buf)
        return (
            struct.pack("<4sIIII", b"glTF", 2, total_len, len(json_bytes), 0x4E4F534A)
            + json_bytes
            + struct.pack("<II", len(buf), 0x004E4942)
            + bytes(buf)
        )
    total_len = 12 + 8 + len(json_bytes)
    return (
        struct.pack("<4sIIII", b"glTF", 2, total_len, len(json_bytes), 0x4E4F534A)
        + json_bytes
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Round-trip glTF/GLB/OBJ through Prisma SceneIR to GLB.")
    parser.add_argument("input", help="Input .gltf, .glb, or .obj file")
    parser.add_argument("output", help="Output .glb file")
    args = parser.parse_args(argv)

    in_path = Path(args.input)
    scene = load_obj(in_path) if in_path.suffix.lower() == ".obj" else load_gltf(in_path)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(export_scene_glb(scene))
    print(json.dumps({"output": str(out_path), "bytes": out_path.stat().st_size, **scene.summary()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
