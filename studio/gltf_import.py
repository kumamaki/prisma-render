"""Generic glTF 2.0 / GLB importer for Prisma Engine v2 (Python 3.9+ stdlib only).

Supports:
- .glb binary containers (header + JSON + BIN chunks) and .gltf JSON (external .bin + base64 data URIs).
- Full accessor decoding: BYTE/UNSIGNED_BYTE/SHORT/UNSIGNED_SHORT/UNSIGNED_INT/FLOAT,
  SCALAR/VEC2/VEC3/VEC4/MAT2/MAT3/MAT4, normalized, byteStride, sparse accessors.
- Primitive triangulation for TRIANGLES, TRIANGLE_STRIP, and TRIANGLE_FAN.
- Vertex attributes: POSITION, NORMAL (auto-generated smooth/flat when missing),
  TEXCOORD_n, TANGENT (vec4 with handedness), JOINTS_0, WEIGHTS_0, and morph targets.
- Node hierarchies (matrix or TRS), cycle detection, cameras (perspective/orthographic),
  skins (inverseBindMatrices + joints), animations (STEP, LINEAR, CUBICSPLINE).
- Textures (embedded/external PNG, JPEG, PPM; stdlib PNG & PPM decoder; sampler wrap/filter;
  KHR_texture_transform) and OpenPBR material mapping including KHR_materials_ior,
  KHR_materials_transmission, KHR_materials_volume, KHR_materials_clearcoat,
  KHR_materials_sheen, KHR_materials_anisotropy, KHR_materials_iridescence,
  and KHR_materials_emissive_strength.
- Incremental binary serialization via studio/wire.py (PRMW v1, PWS1 scene encoding)
  and clean JSON summary output.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any, BinaryIO
from urllib.parse import unquote
import zlib

# Allow running both as `python3 studio/gltf_import.py` and `import studio.gltf_import`.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import wire  # noqa: E402

SCENE_WIRE_MAGIC = b"PWS1"
FLAG_ENCODED_IMAGE = 1 << 8

PUNCTUAL = "KHR_lights_punctual"
SUPPORTED_EXTENSIONS = {
    PUNCTUAL, "KHR_texture_transform", "KHR_materials_ior", "KHR_materials_transmission",
    "KHR_materials_volume", "KHR_materials_clearcoat", "KHR_materials_sheen",
    "KHR_materials_anisotropy", "KHR_materials_iridescence", "KHR_materials_emissive_strength",
}
GLB_MAGIC = b"glTF"
GLB_CHUNK_JSON = 0x4E4F534A
GLB_CHUNK_BIN = 0x004E4942

MAX_FILE_BYTES = 256 * 1024 * 1024
MAX_JSON_BYTES = 64 * 1024 * 1024
MAX_BUFFER_BYTES = 256 * 1024 * 1024
MAX_VERTICES = 20_000_000
MAX_INDICES = 60_000_000
MAX_TEXTURE_DIM = 16384
MAX_NODES = 100_000

COMPONENT_FORMATS: dict[int, tuple[str, int]] = {
    5120: ("b", 1),  # BYTE
    5121: ("B", 1),  # UNSIGNED_BYTE
    5122: ("h", 2),  # SHORT
    5123: ("H", 2),  # UNSIGNED_SHORT
    5125: ("I", 4),  # UNSIGNED_INT
    5126: ("f", 4),  # FLOAT
}

TYPE_COUNTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

# TextureFormat / ColorSpace / WrapMode / FilterMode matching include/prisma/scene_ir.hpp.
TEX_FORMAT_RGB8 = 0
TEX_FORMAT_RGBA8 = 1
TEX_FORMAT_F32 = 2
COLOR_LINEAR = 0
COLOR_SRGB = 1
WRAP_REPEAT = 0
WRAP_CLAMP = 1
WRAP_MIRROR = 2
FILTER_NEAREST = 0
FILTER_LINEAR = 1

INTERP_STEP = 0
INTERP_LINEAR = 1
INTERP_CUBICSPLINE = 2

_WRAP_MAP = {
    10497: WRAP_REPEAT,
    33071: WRAP_CLAMP,
    33648: WRAP_MIRROR,
}
_FILTER_MAP = {
    9728: FILTER_NEAREST,
    9984: FILTER_NEAREST,
    9986: FILTER_NEAREST,
    9729: FILTER_LINEAR,
    9985: FILTER_LINEAR,
    9987: FILTER_LINEAR,
}


class GltfError(ValueError):
    """Raised on malformed, unsupported, or unsafe glTF/GLB inputs."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GltfError(message)


def _check_finite(values: list[float], label: str) -> None:
    for v in values:
        if not math.isfinite(v):
            raise GltfError(f"non-finite float in {label}")


def _identity_mat4() -> list[float]:
    return [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]


def _mat4_mul(a: list[float], b: list[float]) -> list[float]:
    """Column-major 4x4 matrix multiply (matching glTF 2.0 and prisma::scene::Mat4)."""
    out = [0.0] * 16
    for c in range(4):
        bc0, bc1, bc2, bc3 = b[c * 4], b[c * 4 + 1], b[c * 4 + 2], b[c * 4 + 3]
        for r in range(4):
            out[c * 4 + r] = (
                a[r] * bc0 + a[4 + r] * bc1 + a[8 + r] * bc2 + a[12 + r] * bc3
            )
    return out


def _mat4_from_trs(t: list[float], q: list[float], s: list[float]) -> list[float]:
    qx, qy, qz, qw = q
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm > 1e-12:
        inv = 1.0 / norm
        qx, qy, qz, qw = qx * inv, qy * inv, qz * inv, qw * inv
    else:
        qx, qy, qz, qw = 0.0, 0.0, 0.0, 1.0
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    sx, sy, sz = s
    return [
        (1.0 - 2.0 * (yy + zz)) * sx, (2.0 * (xy + wz)) * sx, (2.0 * (xz - wy)) * sx, 0.0,
        (2.0 * (xy - wz)) * sy, (1.0 - 2.0 * (xx + zz)) * sy, (2.0 * (yz + wx)) * sy, 0.0,
        (2.0 * (xz + wy)) * sz, (2.0 * (yz - wx)) * sz, (1.0 - 2.0 * (xx + yy)) * sz, 0.0,
        t[0], t[1], t[2], 1.0,
    ]


def _transform_point(m: list[float], p: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, z = p
    return (
        m[0] * x + m[4] * y + m[8] * z + m[12],
        m[1] * x + m[5] * y + m[9] * z + m[13],
        m[2] * x + m[6] * y + m[10] * z + m[14],
    )


def _normalize_vec3(v: tuple[float, float, float]) -> tuple[float, float, float]:
    ln = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if ln <= 1e-12:
        return (0.0, 1.0, 0.0)
    inv = 1.0 / ln
    return (v[0] * inv, v[1] * inv, v[2] * inv)


def _cross(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _decode_data_uri(uri: str, max_bytes: int) -> tuple[bytes, str]:
    """Decode RFC 2397 base64 data URI. Returns (payload, mime_type)."""
    _require(uri.startswith("data:"), "unsupported URI scheme")
    comma = uri.find(",")
    _require(comma > 0, "malformed data URI")
    meta = uri[5:comma]
    data_str = uri[comma + 1 :]
    _require(";base64" in meta, "only base64 data URIs are supported")
    mime = meta.split(";", 1)[0] or "application/octet-stream"
    # Rough bound before decoding.
    _require((len(data_str) * 3) // 4 <= max_bytes + 64, "data URI exceeds size limit")
    try:
        raw = base64.b64decode(data_str, validate=True)
    except Exception as exc:
        raise GltfError(f"invalid base64 data URI: {exc}") from exc
    _require(len(raw) <= max_bytes, "decoded data URI exceeds size limit")
    return raw, mime


def _safe_resolve_uri(base_dir: Path, uri: str) -> Path:
    """Resolve a relative URI strictly inside base_dir (blocks traversal & absolute paths)."""
    _require(isinstance(uri, str) and len(uri) > 0, "empty URI")
    _require("\x00" not in uri, "null byte in URI")
    lower = uri.lower()
    _require("://" not in lower and not lower.startswith("file:"), f"disallowed URI scheme: {uri}")
    decoded = unquote(uri)
    _require("\x00" not in decoded, "null byte in decoded URI")
    _require("\\" not in decoded, f"backslash disallowed in URI: {uri}")
    rel = Path(decoded)
    _require(not rel.is_absolute(), f"absolute URI path disallowed: {uri}")
    _require(".." not in rel.parts, f"path traversal disallowed: {uri}")
    root_real = base_dir.resolve()
    target = (root_real / rel).resolve()
    try:
        target.relative_to(root_real)
    except ValueError as exc:
        raise GltfError(f"URI escapes asset directory: {uri}") from exc
    _require(target.is_file(), f"referenced file not found: {uri}")
    return target


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _unfilter_png(raw: bytes, width: int, height: int, bpp: int, stride: int) -> bytes:
    out = bytearray(height * stride)
    pos = 0
    for y in range(height):
        _require(pos < len(raw), "truncated PNG scanline")
        ftype = raw[pos]
        pos += 1
        _require(pos + stride <= len(raw), "truncated PNG scanline data")
        dst = y * stride
        prev = dst - stride
        for x in range(stride):
            val = raw[pos + x]
            left = out[dst + x - bpp] if x >= bpp else 0
            up = out[prev + x] if y > 0 else 0
            up_left = out[prev + x - bpp] if (y > 0 and x >= bpp) else 0
            if ftype == 0:
                out[dst + x] = val
            elif ftype == 1:
                out[dst + x] = (val + left) & 0xFF
            elif ftype == 2:
                out[dst + x] = (val + up) & 0xFF
            elif ftype == 3:
                out[dst + x] = (val + ((left + up) >> 1)) & 0xFF
            elif ftype == 4:
                out[dst + x] = (val + _paeth(left, up, up_left)) & 0xFF
            else:
                raise GltfError(f"unsupported PNG filter type {ftype}")
        pos += stride
    return bytes(out)


def decode_image_bytes(data: bytes, mime_hint: str = "") -> tuple[int, int, int, int, bytes, bool]:
    """Inspect/decode PNG, PPM, or JPEG bytes.

    Returns (width, height, channels, format_code, payload_bytes, is_encoded).
    When is_encoded is False, payload_bytes holds raw RGB8/RGBA8 pixels.
    When is_encoded is True (e.g. JPEG or interlaced PNG), payload_bytes holds original file bytes.
    """
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        pos = 8
        width = height = bit_depth = color_type = interlace = 0
        plte = b""
        trns = b""
        idat = bytearray()
        while pos + 8 <= len(data):
            length, ctype = struct.unpack_from(">I4s", data, pos)
            pos += 8
            _require(pos + length + 4 <= len(data), "truncated PNG chunk")
            body = data[pos : pos + length]
            pos += length + 4
            if ctype == b"IHDR":
                _require(length == 13, "invalid PNG IHDR")
                width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                    ">IIBBBBB", body
                )
                _require(
                    0 < width <= MAX_TEXTURE_DIM and 0 < height <= MAX_TEXTURE_DIM,
                    "PNG dimensions out of range",
                )
                _require(comp == 0 and filt == 0, "unsupported PNG compression/filter")
            elif ctype == b"PLTE":
                plte = body
            elif ctype == b"tRNS":
                trns = body
            elif ctype == b"IDAT":
                idat.extend(body)
            elif ctype == b"IEND":
                break
        if interlace == 0 and bit_depth in (8, 16) and color_type in (0, 2, 3, 4, 6):
            comp_per_px = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color_type]
            bpp = comp_per_px * (bit_depth // 8)
            stride = width * bpp
            expected_raw = height * (1 + stride)
            _require(expected_raw <= MAX_BUFFER_BYTES, "PNG uncompressed size exceeds limit")
            decoder = zlib.decompressobj()
            decomp = decoder.decompress(idat, expected_raw + 1)
            _require(decoder.eof and len(decomp) == expected_raw, "invalid PNG stream length")
            if len(decomp) == expected_raw:
                scan = _unfilter_png(decomp, width, height, bpp, stride)
                if bit_depth == 16:
                    # Downsample 16-bit big-endian to 8-bit MSB.
                    scan = scan[0::2]
                if color_type == 6:
                    return width, height, 4, TEX_FORMAT_RGBA8, scan, False
                if color_type == 2:
                    return width, height, 3, TEX_FORMAT_RGB8, scan, False
                if color_type == 0:
                    rgb = bytearray(width * height * 3)
                    for i, g in enumerate(scan):
                        rgb[3 * i] = g
                        rgb[3 * i + 1] = g
                        rgb[3 * i + 2] = g
                    return width, height, 3, TEX_FORMAT_RGB8, bytes(rgb), False
                if color_type == 4:
                    rgba = bytearray(width * height * 4)
                    for i in range(width * height):
                        g, a = scan[2 * i], scan[2 * i + 1]
                        rgba[4 * i : 4 * i + 4] = bytes((g, g, g, a))
                    return width, height, 4, TEX_FORMAT_RGBA8, bytes(rgba), False
                if color_type == 3 and plte:
                    has_alpha = len(trns) > 0
                    ch = 4 if has_alpha else 3
                    out = bytearray(width * height * ch)
                    num_entries = len(plte) // 3
                    for i, idx in enumerate(scan):
                        _require(idx < num_entries, "PNG palette index out of range")
                        r, g, b = plte[3 * idx : 3 * idx + 3]
                        if has_alpha:
                            a = trns[idx] if idx < len(trns) else 255
                            out[4 * i : 4 * i + 4] = bytes((r, g, b, a))
                        else:
                            out[3 * i : 3 * i + 3] = bytes((r, g, b))
                    return (
                        width,
                        height,
                        ch,
                        TEX_FORMAT_RGBA8 if has_alpha else TEX_FORMAT_RGB8,
                        bytes(out),
                        False,
                    )
        return width, height, 4, TEX_FORMAT_RGBA8, data, True

    if data.startswith(b"\xff\xd8"):
        # Parse JPEG dimensions from SOF0/SOF1/SOF2 marker; preserve original bytes.
        pos = 2
        width = height = 0
        while pos + 4 <= len(data):
            if data[pos] != 0xFF:
                break
            while pos < len(data) and data[pos] == 0xFF:
                pos += 1
            if pos >= len(data):
                break
            marker = data[pos]
            pos += 1
            if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
                continue
            if pos + 2 > len(data):
                break
            seg_len = struct.unpack_from(">H", data, pos)[0]
            if marker in (0xC0, 0xC1, 0xC2) and pos + 7 <= len(data):
                height, width = struct.unpack_from(">HH", data, pos + 3)
                break
            pos += seg_len
        return width, height, 3, TEX_FORMAT_RGB8, data, True

    if data[:2] in (b"P6", b"P3"):
        # Simple PPM parser (comments allowed).
        magic = data[:2]
        tokens: list[bytes] = []
        i = 2
        n = len(data)
        while len(tokens) < 3 and i < n:
            while i < n and data[i] in b" \t\r\n":
                i += 1
            if i < n and data[i] == ord("#"):
                while i < n and data[i] != ord("\n"):
                    i += 1
                continue
            start = i
            while i < n and data[i] not in b" \t\r\n#":
                i += 1
            if i > start:
                tokens.append(data[start:i])
        _require(len(tokens) == 3, "malformed PPM header")
        width, height, maxval = int(tokens[0]), int(tokens[1]), int(tokens[2])
        _require(
            0 < width <= MAX_TEXTURE_DIM and 0 < height <= MAX_TEXTURE_DIM and 1 <= maxval <= 65535,
            "PPM header out of range",
        )
        i += 1  # single whitespace separator
        if magic == b"P6":
            expected = width * height * 3 * (1 if maxval <= 255 else 2)
            _require(i + expected <= n, "truncated P6 PPM payload")
            raw = data[i : i + expected]
            if maxval == 255:
                return width, height, 3, TEX_FORMAT_RGB8, raw, False
            if maxval < 255:
                return (
                    width,
                    height,
                    3,
                    TEX_FORMAT_RGB8,
                    bytes(min(255, (b * 255 + maxval // 2) // maxval) for b in raw),
                    False,
                )
            vals = struct.unpack(f">{width * height * 3}H", raw)
            return (
                width,
                height,
                3,
                TEX_FORMAT_RGB8,
                bytes(min(255, (v * 255 + maxval // 2) // maxval) for v in vals),
                False,
            )
        else:
            nums = [int(tok) for tok in data[i:].split() if tok]
            _require(len(nums) >= width * height * 3, "truncated P3 PPM payload")
            return (
                width,
                height,
                3,
                TEX_FORMAT_RGB8,
                bytes(
                    min(255, (v * 255 + maxval // 2) // maxval)
                    for v in nums[: width * height * 3]
                ),
                False,
            )

    _ = mime_hint
    return 0, 0, 4, TEX_FORMAT_RGBA8, data, True


# ---------- Intermediate Scene IR dataclasses ----------


@dataclass
class TextureIR:
    id: int
    name: str = ""
    width: int = 0
    height: int = 0
    channels: int = 4
    format: int = TEX_FORMAT_RGBA8
    color_space: int = COLOR_SRGB
    wrap_u: int = WRAP_REPEAT
    wrap_v: int = WRAP_REPEAT
    filter: int = FILTER_LINEAR
    path: str = ""
    mime_type: str = ""
    data: bytes = b""
    is_encoded: bool = False
    uv_offset: tuple[float, float] = (0.0, 0.0)
    uv_scale: tuple[float, float] = (1.0, 1.0)
    uv_rotation: float = 0.0
    has_uv_transform: bool = False
    tex_coord: int = 0
    tex_coord_override: int | None = None


@dataclass
class MaterialIR:
    id: int
    name: str = ""
    base_color: tuple[float, float, float] = (0.8, 0.8, 0.8)
    base_weight: float = 1.0
    metalness: float = 0.0
    specular_roughness: float = 0.5
    specular_ior: float = 1.5
    specular_anisotropy: float = 0.0
    specular_rotation: float = 0.0
    coat_weight: float = 0.0
    coat_roughness: float = 0.08
    coat_ior: float = 1.5
    coat_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    sheen_weight: float = 0.0
    sheen_roughness: float = 0.3
    sheen_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    thin_film_weight: float = 0.0
    thin_film_thickness_nm: float = 500.0
    thin_film_ior: float = 1.5
    transmission_weight: float = 0.0
    transmission_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    transmission_depth: float = 0.0
    transmission_priority: int = 0
    subsurface_weight: float = 0.0
    subsurface_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    subsurface_radius: float = 1.0
    emission_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    emission_luminance: float = 0.0
    opacity: float = 1.0
    legacy_grain: float = 0.0
    base_color_tex: int = 0
    roughness_tex: int = 0
    normal_tex: int = 0
    height_tex: int = 0
    metallic_tex: int = 0
    emission_tex: int = 0
    opacity_tex: int = 0
    displacement_scale: float = 0.0
    normal_scale: float = 1.0
    # Extra glTF metadata for lossless round-trip export.
    alpha_mode: str = "OPAQUE"
    alpha_cutoff: float = 0.5
    double_sided: bool = False
    volume_thickness: float = 0.0
    emissive_strength: float = 1.0
    extensions_seen: list[str] = field(default_factory=list)
    occlusion_tex: int = 0
    occlusion_strength: float = 1.0


@dataclass
class MorphTargetIR:
    name: str
    position_deltas: list[tuple[float, float, float]] = field(default_factory=list)
    normal_deltas: list[tuple[float, float, float]] = field(default_factory=list)
    tangent_deltas: list[tuple[float, float, float]] = field(default_factory=list)


@dataclass
class GeometryIR:
    id: int
    name: str = ""
    positions: list[tuple[float, float, float]] = field(default_factory=list)
    normals: list[tuple[float, float, float]] = field(default_factory=list)
    indices: list[int] = field(default_factory=list)
    uvs: list[tuple[float, float]] = field(default_factory=list)
    tangents: list[tuple[float, float, float, float]] = field(default_factory=list)
    joints: list[tuple[int, int, int, int]] = field(default_factory=list)
    weights: list[tuple[float, float, float, float]] = field(default_factory=list)
    morph_targets: list[MorphTargetIR] = field(default_factory=list)
    bounds_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bounds_max: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # glTF TEXCOORD_1 and up. The PRMW v1 wire format carries only uvs.
    extra_uvs: list[list[tuple[float, float]]] = field(default_factory=list)

    def compute_bounds(self) -> None:
        if not self.positions:
            self.bounds_min = (0.0, 0.0, 0.0)
            self.bounds_max = (0.0, 0.0, 0.0)
            return
        xs = [p[0] for p in self.positions]
        ys = [p[1] for p in self.positions]
        zs = [p[2] for p in self.positions]
        self.bounds_min = (min(xs), min(ys), min(zs))
        self.bounds_max = (max(xs), max(ys), max(zs))


@dataclass
class InstanceIR:
    id: int
    name: str = ""
    geometry_id: int = 0
    material_id: int = 0
    transform: list[float] = field(default_factory=_identity_mat4)
    prev_transform: list[float] = field(default_factory=_identity_mat4)
    local_transform: list[float] = field(default_factory=_identity_mat4)
    parent_instance_id: int = 0
    skeleton_id: int = 0
    morph_weights: list[float] = field(default_factory=list)
    ray_mask: int = 0xFFFFFFFF
    visible: bool = True


@dataclass
class CameraIR:
    id: int
    name: str = ""
    eye: tuple[float, float, float] = (0.0, 1.0, 5.0)
    target: tuple[float, float, float] = (0.0, 0.0, 0.0)
    up: tuple[float, float, float] = (0.0, 1.0, 0.0)
    fov_deg: float = 45.0
    focal_mm: float = 0.0
    f_stop: float = 0.0
    focus_mm: float = 0.0
    shutter_open: float = 0.0
    shutter_close: float = 0.0
    znear: float = 0.01
    zfar: float = 1000.0
    projection_type: str = "perspective"
    xmag: float = 1.0
    ymag: float = 1.0
    world_transform: list[float] = field(default_factory=_identity_mat4)


@dataclass
class LightIR:
    id: int
    name: str = ""
    light_type: int = 2  # Point default
    position: tuple[float, float, float] = (0.0, 3.0, 0.0)
    direction: tuple[float, float, float] = (0.0, -1.0, 0.0)
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    size: tuple[float, float] = (1.0, 1.0)
    radiance: tuple[float, float, float] = (1.0, 1.0, 1.0)
    rotation_rad: float = 0.0
    gain: float = 1.0
    environment_tex: int = 0
    flags: int = 0x1F


@dataclass
class PunctualNodeIR:
    # Original node and light indices keep shared definitions and ancestors distinct.
    parent: int | None
    local: dict[str, Any]
    light: int | None


@dataclass
class JointIR:
    name: str
    parent: int
    local_bind: list[float]
    inverse_bind: list[float]
    node_index: int = -1


@dataclass
class SkeletonIR:
    id: int
    name: str = ""
    joints: list[JointIR] = field(default_factory=list)


@dataclass
class KeyframeIR:
    time: float
    value: tuple[float, ...]
    in_tangent: tuple[float, ...]
    out_tangent: tuple[float, ...]


@dataclass
class TransformTrackIR:
    target_instance: int
    target_joint: int = 0xFFFFFFFF
    interpolation: int = INTERP_LINEAR
    translations: list[KeyframeIR] = field(default_factory=list)
    rotations: list[KeyframeIR] = field(default_factory=list)
    scales: list[KeyframeIR] = field(default_factory=list)


@dataclass
class MorphTrackIR:
    target_instance: int
    target_index: int = 0
    interpolation: int = INTERP_LINEAR
    weights: list[KeyframeIR] = field(default_factory=list)


@dataclass
class AnimationClipIR:
    id: int
    name: str = ""
    duration: float = 0.0
    loop: bool = True
    transform_tracks: list[TransformTrackIR] = field(default_factory=list)
    morph_tracks: list[MorphTrackIR] = field(default_factory=list)


@dataclass
class SceneIR:
    name: str = ""
    source_path: str = ""
    version: int = 1
    active_camera_id: int = 0
    time_sec: float = 0.0
    geometries: list[GeometryIR] = field(default_factory=list)
    instances: list[InstanceIR] = field(default_factory=list)
    materials: list[MaterialIR] = field(default_factory=list)
    textures: list[TextureIR] = field(default_factory=list)
    cameras: list[CameraIR] = field(default_factory=list)
    lights: list[LightIR] = field(default_factory=list)
    skeletons: list[SkeletonIR] = field(default_factory=list)
    animations: list[AnimationClipIR] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    extensions_used: list[str] = field(default_factory=list)

    # Static glTF interchange only. The PRMW v1 LightBatch has a different model.
    punctual_lights: dict[int, dict[str, Any]] = field(default_factory=dict)
    punctual_nodes: dict[int, PunctualNodeIR] = field(default_factory=dict)
    extensions_required: list[str] = field(default_factory=list)

    def unique_triangles(self) -> int:
        return sum(len(g.indices) // 3 for g in self.geometries)

    def instanced_triangles(self) -> int:
        tri_by_id = {g.id: len(g.indices) // 3 for g in self.geometries}
        return sum(tri_by_id.get(i.geometry_id, 0) for i in self.instances if i.visible)

    def world_bounds(self) -> tuple[list[float], list[float]]:
        gmap = {g.id: g for g in self.geometries}
        lo = [float("inf"), float("inf"), float("inf")]
        hi = [float("-inf"), float("-inf"), float("-inf")]
        for inst in self.instances:
            if not inst.visible:
                continue
            g = gmap.get(inst.geometry_id)
            if not g or not g.positions:
                continue
            bmin, bmax = g.bounds_min, g.bounds_max
            for mask in range(8):
                cx = bmax[0] if (mask & 1) else bmin[0]
                cy = bmax[1] if (mask & 2) else bmin[1]
                cz = bmax[2] if (mask & 4) else bmin[2]
                wx, wy, wz = _transform_point(inst.transform, (cx, cy, cz))
                lo[0], hi[0] = min(lo[0], wx), max(hi[0], wx)
                lo[1], hi[1] = min(lo[1], wy), max(hi[1], wy)
                lo[2], hi[2] = min(lo[2], wz), max(hi[2], wz)
        if not math.isfinite(lo[0]):
            return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        return lo, hi

    def summary(self) -> dict[str, Any]:
        wmin, wmax = self.world_bounds()
        return {
            "name": self.name,
            "source_path": self.source_path,
            "version": self.version,
            "geometries": len(self.geometries),
            "unique_triangles": self.unique_triangles(),
            "instances": len(self.instances),
            "instanced_triangles": self.instanced_triangles(),
            "materials": len(self.materials),
            "textures": len(self.textures),
            "cameras": len(self.cameras),
            "lights": len(self.lights) + sum(n.light is not None for n in self.punctual_nodes.values()),
            "skeletons": len(self.skeletons),
            "animations": len(self.animations),
            "transform_tracks": sum(len(a.transform_tracks) for a in self.animations),
            "morph_tracks": sum(len(a.morph_tracks) for a in self.animations),
            "active_camera_id": self.active_camera_id,
            "world_bounds_min": wmin,
            "world_bounds_max": wmax,
            "extensions_used": sorted(set(self.extensions_used)),
            "material_extensions": sorted(
                {e for m in self.materials for e in m.extensions_seen}
            ),
            "warnings": list(self.warnings),
        }


# ---------- Binary PRMW v1 / PWS1 wire serialization ----------


def _pack_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


_MAT_FLOATS_STRUCT = struct.Struct(
    "<3fff ffff fff3f ff3f fff f3ffi f3ff 3ff ff 7I ff"
)


def serialize_scene_wire(scene: SceneIR, stream: BinaryIO | None = None) -> bytes:
    """Serialize SceneIR to a PRMW v1 binary wire stream (PWS1 scene encoding)."""
    chunks: list[bytes] = []

    def emit(opcode: int, resource_id: int, payload: bytes, flags: int = wire.FLAG_NONE) -> None:
        frame = wire.encode_frame(opcode, resource_id, payload, flags)
        if stream is not None:
            stream.write(frame)
        else:
            chunks.append(frame)

    # 1. Hello / PWS1 marker
    hello = (
        SCENE_WIRE_MAGIC
        + struct.pack("<QId", scene.version, scene.active_camera_id, scene.time_sec)
        + _pack_str(scene.name)
    )
    emit(wire.Opcode.HELLO, 0, hello)

    # 2. Textures
    for tex in scene.textures:
        hdr = wire.TEXTURE_HEADER_STRUCT.pack(
            tex.width, tex.height, tex.format, tex.color_space, tex.channels, len(tex.data)
        )
        meta = struct.pack(
            "<BBBBfffff",
            tex.wrap_u,
            tex.wrap_v,
            tex.filter,
            1 if tex.has_uv_transform else 0,
            tex.uv_offset[0],
            tex.uv_offset[1],
            tex.uv_scale[0],
            tex.uv_scale[1],
            tex.uv_rotation,
        )
        payload = hdr + meta + _pack_str(tex.name) + _pack_str(tex.path) + tex.data
        flags = FLAG_ENCODED_IMAGE if tex.is_encoded else wire.FLAG_NONE
        emit(wire.Opcode.TEXTURE_DATA, tex.id, payload, flags)

    # 3. Materials
    if scene.materials:
        mat_buf = bytearray(b"MAT1")
        mat_buf.extend(struct.pack("<I", len(scene.materials)))
        for m in scene.materials:
            mat_buf.extend(struct.pack("<I", m.id))
            mat_buf.extend(_pack_str(m.name))
            mat_buf.extend(
                _MAT_FLOATS_STRUCT.pack(
                    m.base_color[0], m.base_color[1], m.base_color[2],
                    m.base_weight, m.metalness,
                    m.specular_roughness, m.specular_ior, m.specular_anisotropy, m.specular_rotation,
                    m.coat_weight, m.coat_roughness, m.coat_ior,
                    m.coat_color[0], m.coat_color[1], m.coat_color[2],
                    m.sheen_weight, m.sheen_roughness,
                    m.sheen_color[0], m.sheen_color[1], m.sheen_color[2],
                    m.thin_film_weight, m.thin_film_thickness_nm, m.thin_film_ior,
                    m.transmission_weight,
                    m.transmission_color[0], m.transmission_color[1], m.transmission_color[2],
                    m.transmission_depth, m.transmission_priority,
                    m.subsurface_weight,
                    m.subsurface_color[0], m.subsurface_color[1], m.subsurface_color[2],
                    m.subsurface_radius,
                    m.emission_color[0], m.emission_color[1], m.emission_color[2],
                    m.emission_luminance,
                    m.opacity, m.legacy_grain,
                    m.base_color_tex, m.roughness_tex, m.normal_tex, m.height_tex,
                    m.metallic_tex, m.emission_tex, m.opacity_tex,
                    m.displacement_scale, m.normal_scale,
                )
            )
        emit(wire.Opcode.MATERIAL_BATCH, 0, bytes(mat_buf))

    # 4. Geometries (unique meshes shared across instances)
    for g in scene.geometries:
        gmeta = (
            b"GMET"
            + _pack_str(g.name)
            + struct.pack("<6f", *g.bounds_min, *g.bounds_max)
        )
        emit(wire.Opcode.GEOMETRY_CURVES, g.id, gmeta)
        if g.positions:
            pos_flat = [c for p in g.positions for c in p]
            emit(wire.Opcode.GEOMETRY_VERTICES, g.id, wire.pack_floats(pos_flat))
        if g.normals:
            n_flat = [c for n in g.normals for c in n]
            emit(wire.Opcode.GEOMETRY_NORMALS, g.id, wire.pack_floats(n_flat))
        if g.uvs:
            uv_flat = [c for uv in g.uvs for c in uv]
            emit(wire.Opcode.GEOMETRY_UVS, g.id, wire.pack_floats(uv_flat))
        if g.tangents:
            t_flat = [c for t in g.tangents for c in t]
            emit(wire.Opcode.GEOMETRY_TANGENTS, g.id, wire.pack_floats(t_flat))
        if g.joints and g.weights and len(g.joints) == len(g.weights):
            sbuf = bytearray(b"GSKN")
            sbuf.extend(struct.pack("<I", len(g.joints)))
            for j4, w4 in zip(g.joints, g.weights):
                sbuf.extend(struct.pack("<4H4f", j4[0], j4[1], j4[2], j4[3], w4[0], w4[1], w4[2], w4[3]))
            emit(wire.Opcode.GEOMETRY_CURVES, g.id, bytes(sbuf))
        for mt in g.morph_targets:
            flags = 0
            if mt.position_deltas:
                flags |= 1
            if mt.normal_deltas:
                flags |= 2
            if mt.tangent_deltas:
                flags |= 4
            count = len(mt.position_deltas) or len(mt.normal_deltas) or len(mt.tangent_deltas)
            mbuf = bytearray(b"GMRP")
            mbuf.extend(_pack_str(mt.name))
            mbuf.extend(struct.pack("<II", count, flags))
            if flags & 1:
                mbuf.extend(wire.pack_floats(c for v in mt.position_deltas for c in v))
            if flags & 2:
                mbuf.extend(wire.pack_floats(c for v in mt.normal_deltas for c in v))
            if flags & 4:
                mbuf.extend(wire.pack_floats(c for v in mt.tangent_deltas for c in v))
            emit(wire.Opcode.GEOMETRY_CURVES, g.id, bytes(mbuf))
        if g.indices:
            emit(
                wire.Opcode.GEOMETRY_INDICES,
                g.id,
                wire.pack_u32s(g.indices),
                wire.FLAG_END_OF_BATCH,
            )

    # 5. Skeletons
    if scene.skeletons:
        kbuf = bytearray(b"SKL1")
        kbuf.extend(struct.pack("<I", len(scene.skeletons)))
        for sk in scene.skeletons:
            kbuf.extend(struct.pack("<I", sk.id))
            kbuf.extend(_pack_str(sk.name))
            kbuf.extend(struct.pack("<I", len(sk.joints)))
            for j in sk.joints:
                kbuf.extend(_pack_str(j.name))
                kbuf.extend(struct.pack("<i", j.parent))
                kbuf.extend(struct.pack("<16f", *j.local_bind))
                kbuf.extend(struct.pack("<16f", *j.inverse_bind))
        emit(wire.Opcode.INSTANCE_BATCH, 0, bytes(kbuf))

    # 6. Instances
    if scene.instances:
        ibuf = bytearray(b"INS1")
        ibuf.extend(struct.pack("<I", len(scene.instances)))
        for inst in scene.instances:
            ibuf.extend(
                struct.pack(
                    "<IIIIIB3x",
                    inst.id,
                    inst.geometry_id,
                    inst.material_id,
                    inst.skeleton_id,
                    inst.ray_mask,
                    1 if inst.visible else 0,
                )
            )
            ibuf.extend(_pack_str(inst.name))
            ibuf.extend(struct.pack("<16f", *inst.transform))
            ibuf.extend(struct.pack("<16f", *inst.prev_transform))
            ibuf.extend(struct.pack("<I", len(inst.morph_weights)))
            if inst.morph_weights:
                ibuf.extend(struct.pack(f"<{len(inst.morph_weights)}f", *inst.morph_weights))
        emit(wire.Opcode.INSTANCE_BATCH, 0, bytes(ibuf))

    # 7. Cameras
    if scene.cameras:
        cbuf = bytearray(b"CAM1")
        cbuf.extend(struct.pack("<I", len(scene.cameras)))
        for c in scene.cameras:
            cbuf.extend(struct.pack("<I", c.id))
            cbuf.extend(_pack_str(c.name))
            cbuf.extend(
                struct.pack(
                    "<3f3f3f6f3f3f3f",
                    *c.eye, *c.target, *c.up,
                    c.fov_deg, c.focal_mm, c.f_stop, c.focus_mm, c.shutter_open, c.shutter_close,
                    *c.eye, *c.target, *c.up,
                )
            )
        emit(wire.Opcode.CAMERA_STATE, 0, bytes(cbuf))

    # 8. Lights
    if scene.lights:
        lbuf = bytearray(b"LGT1")
        lbuf.extend(struct.pack("<I", len(scene.lights)))
        for lt in scene.lights:
            lbuf.extend(struct.pack("<IB3xII", lt.id, lt.light_type, lt.flags, lt.environment_tex))
            lbuf.extend(_pack_str(lt.name))
            lbuf.extend(
                struct.pack(
                    "<3f3f3f2f3fff",
                    *lt.position, *lt.direction, *lt.up,
                    lt.size[0], lt.size[1],
                    *lt.radiance, lt.rotation_rad, lt.gain,
                )
            )
        emit(wire.Opcode.LIGHT_BATCH, 0, bytes(lbuf))

    # 9. Animations
    if scene.animations:
        abuf = bytearray(b"ANM1")
        abuf.extend(struct.pack("<I", len(scene.animations)))
        for clip in scene.animations:
            abuf.extend(struct.pack("<I", clip.id))
            abuf.extend(_pack_str(clip.name))
            abuf.extend(
                struct.pack(
                    "<fB3xII",
                    clip.duration,
                    1 if clip.loop else 0,
                    len(clip.transform_tracks),
                    len(clip.morph_tracks),
                )
            )
            for tr in clip.transform_tracks:
                abuf.extend(
                    struct.pack(
                        "<IIB3xIII",
                        tr.target_instance,
                        tr.target_joint,
                        tr.interpolation,
                        len(tr.translations),
                        len(tr.rotations),
                        len(tr.scales),
                    )
                )
                for kf in tr.translations:
                    abuf.extend(struct.pack("<f3f3f3f", kf.time, *kf.value, *kf.in_tangent, *kf.out_tangent))
                for kf in tr.rotations:
                    abuf.extend(struct.pack("<f4f4f4f", kf.time, *kf.value, *kf.in_tangent, *kf.out_tangent))
                for kf in tr.scales:
                    abuf.extend(struct.pack("<f3f3f3f", kf.time, *kf.value, *kf.in_tangent, *kf.out_tangent))
            for mt in clip.morph_tracks:
                abuf.extend(
                    struct.pack(
                        "<IIB3xI",
                        mt.target_instance,
                        mt.target_index,
                        mt.interpolation,
                        len(mt.weights),
                    )
                )
                for kf in mt.weights:
                    abuf.extend(struct.pack("<4f", kf.time, kf.value[0], kf.in_tangent[0], kf.out_tangent[0]))
        emit(wire.Opcode.INSTANCE_BATCH, 0, bytes(abuf))

    # 10. SceneSync end marker
    sync_payload = wire.SCENE_SYNC_STRUCT.pack(scene.version, 0xFF, 0)
    emit(wire.Opcode.SCENE_SYNC, 0, sync_payload, wire.FLAG_END_OF_BATCH)

    return b"" if stream is not None else b"".join(chunks)


# ---------- glTF 2.0 / GLB Loader ----------


def _normalize_component(raw_val: int | float, comp_type: int, normalized: bool) -> float:
    if not normalized or comp_type == 5126:
        return float(raw_val)
    if comp_type == 5120:  # BYTE
        return max(float(raw_val) / 127.0, -1.0)
    if comp_type == 5121:  # UNSIGNED_BYTE
        return float(raw_val) / 255.0
    if comp_type == 5122:  # SHORT
        return max(float(raw_val) / 32767.0, -1.0)
    if comp_type == 5123:  # UNSIGNED_SHORT
        return float(raw_val) / 65535.0
    if comp_type == 5125:  # UNSIGNED_INT
        return float(raw_val) / 4294967295.0
    return float(raw_val)


def _read_element_list(
    buf: bytes,
    offset: int,
    stride: int,
    count: int,
    comp_fmt: str,
    comp_size: int,
    ncomp: int,
    comp_type: int,
    normalized: bool,
    as_int: bool = False,
) -> list[tuple[Any, ...]]:
    elem_size = comp_size * ncomp
    _require(stride >= elem_size, "bufferView byteStride smaller than accessor element size")
    if count == 0:
        return []
    end = offset + (count - 1) * stride + elem_size
    _require(0 <= offset and end <= len(buf), "accessor reads past buffer boundary")
    st = struct.Struct(f"<{ncomp}{comp_fmt}")
    out: list[tuple[Any, ...]] = []
    pos = offset
    for _ in range(count):
        vals = st.unpack_from(buf, pos)
        if as_int:
            out.append(tuple(int(v) for v in vals))
        elif normalized and comp_type != 5126:
            out.append(tuple(_normalize_component(v, comp_type, True) for v in vals))
        elif comp_type == 5126:
            for v in vals:
                if not math.isfinite(v):
                    raise GltfError("non-finite float in accessor")
            out.append(vals)
        else:
            out.append(tuple(float(v) for v in vals))
        pos += stride
    return out


class _GltfReader:
    def __init__(self, doc: dict[str, Any], base_dir: Path, bin_chunk: bytes | None) -> None:
        self.doc = doc
        self.base_dir = base_dir
        self.bin_chunk = bin_chunk
        self.buffers: list[bytes] = []
        self._load_buffers()

    def _load_buffers(self) -> None:
        buf_defs = self.doc.get("buffers", [])
        _require(isinstance(buf_defs, list), "buffers must be a list")
        for idx, bdef in enumerate(buf_defs):
            _require(isinstance(bdef, dict), f"buffer[{idx}] must be an object")
            byte_len = bdef.get("byteLength", 0)
            _require(
                isinstance(byte_len, int) and 0 <= byte_len <= MAX_BUFFER_BYTES,
                f"buffer[{idx}] invalid byteLength",
            )
            uri = bdef.get("uri")
            if uri is None:
                _require(idx == 0 and self.bin_chunk is not None, f"buffer[{idx}] missing URI/BIN chunk")
                assert self.bin_chunk is not None
                _require(byte_len <= len(self.bin_chunk), f"buffer[{idx}] exceeds GLB BIN chunk length")
                self.buffers.append(self.bin_chunk[:byte_len])
            elif uri.startswith("data:"):
                raw, _ = _decode_data_uri(uri, MAX_BUFFER_BYTES)
                _require(byte_len <= len(raw), f"buffer[{idx}] data URI shorter than byteLength")
                self.buffers.append(raw[:byte_len])
            else:
                path = _safe_resolve_uri(self.base_dir, uri)
                _require(path.stat().st_size <= MAX_BUFFER_BYTES, f"buffer[{idx}] exceeds size limit")
                raw = path.read_bytes()
                _require(byte_len <= len(raw), f"buffer[{idx}] file shorter than byteLength")
                self.buffers.append(raw[:byte_len])

    def _buffer_view_slice(self, bv_index: int) -> tuple[bytes, int, int, int]:
        views = self.doc.get("bufferViews", [])
        _require(isinstance(bv_index, int) and 0 <= bv_index < len(views), "bufferView index out of range")
        bv = views[bv_index]
        buf_idx = bv.get("buffer")
        _require(isinstance(buf_idx, int) and 0 <= buf_idx < len(self.buffers), "buffer index out of range")
        buf = self.buffers[buf_idx]
        offset = int(bv.get("byteOffset", 0))
        length = int(bv.get("byteLength", -1))
        stride = int(bv.get("byteStride", 0))
        _require(offset >= 0 and length >= 0 and offset + length <= len(buf), "bufferView out of bounds")
        return buf, offset, length, stride

    def read_accessor(self, acc_index: int, as_int: bool = False) -> list[tuple[Any, ...]]:
        accessors = self.doc.get("accessors", [])
        _require(
            isinstance(acc_index, int) and 0 <= acc_index < len(accessors),
            f"accessor index out of range: {acc_index}",
        )
        acc = accessors[acc_index]
        comp_type = acc.get("componentType")
        _require(comp_type in COMPONENT_FORMATS, f"unsupported componentType: {comp_type}")
        comp_fmt, comp_size = COMPONENT_FORMATS[comp_type]
        atype = acc.get("type")
        _require(atype in TYPE_COUNTS, f"unsupported accessor type: {atype}")
        ncomp = TYPE_COUNTS[atype]
        count = int(acc.get("count", -1))
        _require(0 <= count <= MAX_INDICES, f"accessor count out of range: {count}")
        normalized = bool(acc.get("normalized", False))

        if "bufferView" in acc:
            buf, bv_off, bv_len, bv_stride = self._buffer_view_slice(acc["bufferView"])
            acc_off = int(acc.get("byteOffset", 0))
            _require(acc_off >= 0 and acc_off <= bv_len, "accessor byteOffset out of range")
            elem_size = comp_size * ncomp
            stride = bv_stride if bv_stride else elem_size
            # Slice view strictly so accessor cannot read beyond its bufferView.
            view = buf[bv_off : bv_off + bv_len]
            values = _read_element_list(
                view, acc_off, stride, count, comp_fmt, comp_size, ncomp, comp_type, normalized, as_int
            )
        else:
            zero = 0 if as_int else 0.0
            values = [tuple([zero] * ncomp) for _ in range(count)]

        sparse = acc.get("sparse")
        if sparse is not None:
            _require(isinstance(sparse, dict), "sparse must be an object")
            sp_count = int(sparse.get("count", 0))
            _require(0 <= sp_count <= count, "sparse count exceeds accessor count")
            if sp_count > 0:
                sp_idx_def = sparse["indices"]
                sp_val_def = sparse["values"]
                idx_ctype = sp_idx_def["componentType"]
                _require(idx_ctype in (5121, 5123, 5125), "invalid sparse index componentType")
                idx_fmt, idx_size = COMPONENT_FORMATS[idx_ctype]
                ibuf, ibv_off, ibv_len, _ = self._buffer_view_slice(sp_idx_def["bufferView"])
                ioff = int(sp_idx_def.get("byteOffset", 0))
                _require(ioff >= 0 and ioff <= ibv_len, "sparse indices byteOffset out of range")
                sp_indices = _read_element_list(
                    ibuf[ibv_off : ibv_off + ibv_len],
                    ioff, idx_size, sp_count, idx_fmt, idx_size, 1, idx_ctype, False, True,
                )
                vbuf, vbv_off, vbv_len, _ = self._buffer_view_slice(sp_val_def["bufferView"])
                voff = int(sp_val_def.get("byteOffset", 0))
                _require(voff >= 0 and voff <= vbv_len, "sparse values byteOffset out of range")
                sp_values = _read_element_list(
                    vbuf[vbv_off : vbv_off + vbv_len],
                    voff, comp_size * ncomp, sp_count, comp_fmt, comp_size, ncomp, comp_type, normalized, as_int,
                )
                for (dst_idx,), val in zip(sp_indices, sp_values):
                    _require(0 <= dst_idx < count, f"sparse index out of range: {dst_idx}")
                    values[dst_idx] = val

        return values

    def read_image(self, image_index: int) -> tuple[bytes, str, str]:
        images = self.doc.get("images", [])
        _require(isinstance(image_index, int) and 0 <= image_index < len(images), "image index out of range")
        img = images[image_index]
        mime = str(img.get("mimeType", ""))
        if "bufferView" in img:
            buf, off, length, _ = self._buffer_view_slice(img["bufferView"])
            return buf[off : off + length], mime, str(img.get("name", f"image_{image_index}"))
        uri = img.get("uri", "")
        if uri.startswith("data:"):
            raw, detected = _decode_data_uri(uri, MAX_BUFFER_BYTES)
            return raw, mime or detected, str(img.get("name", f"image_{image_index}"))
        path = _safe_resolve_uri(self.base_dir, uri)
        _require(path.stat().st_size <= MAX_BUFFER_BYTES, "image file exceeds size limit")
        return path.read_bytes(), mime, str(img.get("name", path.name))


def _generate_normals(
    positions: list[tuple[float, float, float]],
    indices: list[int],
    flat: bool = False,
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]], list[int]]:
    if not flat:
        accum = [[0.0, 0.0, 0.0] for _ in positions]
        for i in range(0, len(indices), 3):
            ia, ib, ic = indices[i], indices[i + 1], indices[i + 2]
            pa, pb, pc = positions[ia], positions[ib], positions[ic]
            e1 = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
            e2 = (pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2])
            fn = _cross(e1, e2)
            for idx in (ia, ib, ic):
                accum[idx][0] += fn[0]
                accum[idx][1] += fn[1]
                accum[idx][2] += fn[2]
        normals = [_normalize_vec3((n[0], n[1], n[2])) for n in accum]
        return positions, normals, indices
    # Flat normals duplicate vertices per triangle face.
    new_pos: list[tuple[float, float, float]] = []
    new_norm: list[tuple[float, float, float]] = []
    new_idx: list[int] = []
    for i in range(0, len(indices), 3):
        pa, pb, pc = positions[indices[i]], positions[indices[i + 1]], positions[indices[i + 2]]
        e1 = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
        e2 = (pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2])
        fn = _normalize_vec3(_cross(e1, e2))
        base = len(new_pos)
        new_pos.extend((pa, pb, pc))
        new_norm.extend((fn, fn, fn))
        new_idx.extend((base, base + 1, base + 2))
    return new_pos, new_norm, new_idx


def _triangulate(raw_indices: list[int], mode: int, vertex_count: int) -> list[int]:
    for idx in raw_indices:
        _require(0 <= idx < vertex_count, f"triangle index out of range: {idx} >= {vertex_count}")
    if mode == 4:  # TRIANGLES
        usable = (len(raw_indices) // 3) * 3
        return raw_indices[:usable]
    if mode == 5:  # TRIANGLE_STRIP
        out: list[int] = []
        for i in range(len(raw_indices) - 2):
            a, b, c = raw_indices[i], raw_indices[i + 1], raw_indices[i + 2]
            if a == b or b == c or c == a:
                continue
            if i & 1:
                out.extend((b, a, c))
            else:
                out.extend((a, b, c))
        return out
    if mode == 6:  # TRIANGLE_FAN
        out = []
        if len(raw_indices) >= 3:
            v0 = raw_indices[0]
            for i in range(1, len(raw_indices) - 1):
                out.extend((v0, raw_indices[i], raw_indices[i + 1]))
        return out
    return []


def _punctual_definition(light: Any) -> dict[str, Any]:
    def number(v: Any) -> bool:
        return type(v) in (int, float) and math.isfinite(v)

    _require(isinstance(light, dict), "expected punctual light object")
    _require(isinstance(light.get("name", ""), str), "invalid light name")
    kind = light.get("type")
    _require(kind in ("point", "spot", "directional"), "invalid punctual light type")
    color = light.get("color", [1, 1, 1])
    _require(
        isinstance(color, list) and len(color) == 3 and all(number(c) and 0 <= c <= 1 for c in color),
        "invalid light color",
    )
    intensity = light.get("intensity", 1)
    _require(number(intensity) and intensity >= 0, "invalid light intensity")
    result = {k: light[k] for k in ("name", "type", "color", "intensity") if k in light}
    if "range" in light and kind != "directional":
        distance = light["range"]
        _require(number(distance) and distance > 0, "invalid light range")
        result["range"] = distance
    if kind == "spot":
        spot = light.get("spot")
        _require(isinstance(spot, dict), "expected spot light parameters")
        inner = spot.get("innerConeAngle", 0)
        outer = spot.get("outerConeAngle", math.pi / 4)
        _require(
            number(inner) and number(outer) and 0 <= inner < outer <= math.pi / 2,
            "invalid spot cone angles",
        )
        result["spot"] = {k: spot[k] for k in ("innerConeAngle", "outerConeAngle") if k in spot}
    return result


def _load_punctual_lights(
    scene: SceneIR, doc: dict[str, Any], active: set[int], parent_of: dict[int, int]
) -> None:
    # Flattening a rotated child under nonuniform scale can yield a shear matrix
    # that glTF forbids. Keep the local transform chain without duplicating meshes.
    nodes = doc.get("nodes", [])
    extension = doc.get("extensions", {}).get(PUNCTUAL, {})
    _require(isinstance(extension, dict), "invalid punctual lights extension")
    lights = extension.get("lights", [])
    _require(isinstance(lights, list), "expected punctual lights array")
    for idx in active:
        extensions = nodes[idx].get("extensions", {})
        if PUNCTUAL not in extensions:
            continue
        ref = extensions[PUNCTUAL]
        _require(isinstance(ref, dict), "invalid punctual light reference")
        lid = ref.get("light")
        _require(type(lid) is int and 0 <= lid < len(lights), "invalid punctual light index")
        if lid not in scene.punctual_lights:
            scene.punctual_lights[lid] = _punctual_definition(lights[lid])
        node = idx
        while node not in scene.punctual_nodes:
            nd = nodes[node]
            local = {k: nd[k] for k in ("name", "matrix", "translation", "rotation", "scale") if k in nd}
            parent = parent_of.get(node)
            _require(parent is None or parent in active, "light ancestor outside active scene")
            scene.punctual_nodes[node] = PunctualNodeIR(parent, local, None)
            if parent is None:
                break
            node = parent
        scene.punctual_nodes[idx].light = lid


def load_gltf(path: str | Path, flat_normals: bool = False) -> SceneIR:
    """Load a .gltf or .glb file into a SceneIR."""
    asset_path = Path(path)
    _require(asset_path.is_file(), f"file not found: {asset_path}")
    file_size = asset_path.stat().st_size
    _require(0 < file_size <= MAX_FILE_BYTES, f"file size out of range: {file_size}")

    bin_chunk: bytes | None = None
    raw = asset_path.read_bytes()
    if raw[:4] == GLB_MAGIC:
        _require(len(raw) >= 20, "truncated GLB header")
        magic, version, total_len = struct.unpack_from("<4sII", raw, 0)
        _require(magic == GLB_MAGIC, "invalid GLB magic")
        _require(version == 2, f"unsupported GLB version: {version}")
        _require(20 <= total_len <= len(raw), "truncated GLB container")
        pos = 12
        json_bytes: bytes | None = None
        while pos + 8 <= total_len:
            clen, ctype = struct.unpack_from("<II", raw, pos)
            pos += 8
            _require(pos + clen <= total_len, "truncated GLB chunk")
            chunk = raw[pos : pos + clen]
            pos += clen
            if ctype == GLB_CHUNK_JSON and json_bytes is None:
                _require(clen <= MAX_JSON_BYTES, "GLB JSON chunk exceeds limit")
                json_bytes = chunk
            elif ctype == GLB_CHUNK_BIN and bin_chunk is None:
                bin_chunk = chunk
        _require(json_bytes is not None, "GLB missing JSON chunk")
        assert json_bytes is not None
        try:
            doc = json.loads(json_bytes.decode("utf-8"))
        except Exception as exc:
            raise GltfError(f"invalid GLB JSON chunk: {exc}") from exc
    else:
        _require(len(raw) <= MAX_JSON_BYTES, "glTF JSON exceeds limit")
        try:
            doc = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise GltfError(f"invalid glTF JSON: {exc}") from exc

    _require(isinstance(doc, dict), "glTF root must be an object")
    asset = doc.get("asset", {})
    _require(isinstance(asset, dict), "glTF asset must be an object")
    _require(str(asset.get("version", "")).startswith("2."), f"unsupported glTF version: {asset.get('version')}")

    for key in ("extensionsUsed", "extensionsRequired"):
        names = doc.get(key, [])
        _require(isinstance(names, list) and all(isinstance(n, str) and n for n in names)
                 and len(set(names)) == len(names), f"invalid {key}")
    used = doc.get("extensionsUsed", [])
    required = doc.get("extensionsRequired", [])
    _require(set(required) <= set(used), "extensionsRequired must be a subset of extensionsUsed")
    for name in required:
        _require(name in SUPPORTED_EXTENSIONS, f"unsupported required extension: {name}")

    reader = _GltfReader(doc, asset_path.parent, bin_chunk)
    scene = SceneIR(
        name=asset_path.stem,
        source_path=str(asset_path.resolve()),
        extensions_used=used,
        extensions_required=required,
        warnings=[f"unsupported optional extension: {n}" for n in used if n not in SUPPORTED_EXTENSIONS],
    )

    # 1. Textures (cache by (tex_index, color_space, transform_key) -> TextureId)
    tex_defs = doc.get("textures", [])
    sampler_defs = doc.get("samplers", [])
    tex_cache: dict[tuple[Any, ...], int] = {}
    # Each primitive must provide all sets referenced by its material, including
    # the fallback coordinates for clients without KHR_texture_transform.
    material_uvs: list[set[int]] = []

    def get_texture(tex_info: dict[str, Any] | None, color_space: int) -> int:
        if not isinstance(tex_info, dict) or "index" not in tex_info:
            return 0
        tidx = tex_info["index"]
        _require(isinstance(tidx, int) and 0 <= tidx < len(tex_defs), "texture index out of range")
        tdef = tex_defs[tidx]
        ext_tt = (tex_info.get("extensions") or {}).get("KHR_texture_transform")
        has_tt = isinstance(ext_tt, dict)
        off = tuple(float(x) for x in ext_tt.get("offset", (0.0, 0.0))) if has_tt else (0.0, 0.0)
        scl = tuple(float(x) for x in ext_tt.get("scale", (1.0, 1.0))) if has_tt else (1.0, 1.0)
        rot = float(ext_tt.get("rotation", 0.0)) if has_tt else 0.0
        coord = tex_info.get("texCoord", 0)
        _require(type(coord) is int and coord >= 0, "invalid texture texCoord")
        override = None
        if has_tt and "texCoord" in ext_tt:
            override = ext_tt["texCoord"]
            _require(type(override) is int and override >= 0, "invalid KHR_texture_transform texCoord")
            material_uvs[-1].add(override)
        material_uvs[-1].add(coord)
        key = (tidx, color_space, has_tt, off, scl, rot, coord, override)
        if key in tex_cache:
            return tex_cache[key]
        img_idx = tdef.get("source")
        if img_idx is None:
            return 0
        raw_img, mime, img_name = reader.read_image(img_idx)
        w, h, ch, fmt, payload, is_enc = decode_image_bytes(raw_img, mime)
        wrap_u = wrap_v = WRAP_REPEAT
        filt = FILTER_LINEAR
        if "sampler" in tdef:
            sidx = tdef["sampler"]
            _require(isinstance(sidx, int) and 0 <= sidx < len(sampler_defs), "sampler index out of range")
            sdef = sampler_defs[sidx]
            wrap_u = _WRAP_MAP.get(sdef.get("wrapS", 10497), WRAP_REPEAT)
            wrap_v = _WRAP_MAP.get(sdef.get("wrapT", 10497), WRAP_REPEAT)
            mag = sdef.get("magFilter", sdef.get("minFilter", 9729))
            filt = _FILTER_MAP.get(mag, FILTER_LINEAR)
        tid = len(scene.textures) + 1
        scene.textures.append(
            TextureIR(
                id=tid,
                name=str(tdef.get("name", img_name)),
                width=w,
                height=h,
                channels=ch,
                format=fmt,
                color_space=color_space,
                wrap_u=wrap_u,
                wrap_v=wrap_v,
                filter=filt,
                mime_type=mime,
                data=payload,
                is_encoded=is_enc,
                uv_offset=(off[0], off[1]),
                uv_scale=(scl[0], scl[1]),
                uv_rotation=rot,
                has_uv_transform=has_tt,
                tex_coord=coord,
                tex_coord_override=override,
            )
        )
        tex_cache[key] = tid
        return tid

    # 2. Materials (OpenPBR + KHR_materials_*)
    mat_defs = doc.get("materials", [])
    for midx, mdef in enumerate(mat_defs):
        pbr = mdef.get("pbrMetallicRoughness", {})
        bcf = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
        _require(len(bcf) == 4, "baseColorFactor must have 4 elements")
        _check_finite([float(x) for x in bcf], "baseColorFactor")
        em = [float(x) for x in mdef.get("emissiveFactor", [0.0, 0.0, 0.0])]
        em_max = max(em) if em else 0.0
        exts = mdef.get("extensions") or {}
        em_strength = float((exts.get("KHR_materials_emissive_strength") or {}).get("emissiveStrength", 1.0))

        mat = MaterialIR(
            id=midx + 1,
            name=str(mdef.get("name", f"material_{midx}")),
            base_color=(float(bcf[0]), float(bcf[1]), float(bcf[2])),
            opacity=float(bcf[3]),
            metalness=float(pbr.get("metallicFactor", 1.0)),
            specular_roughness=float(pbr.get("roughnessFactor", 1.0)),
            emission_color=(
                (em[0] / em_max, em[1] / em_max, em[2] / em_max) if em_max > 0.0 else (1.0, 1.0, 1.0)
            ),
            emission_luminance=em_max * em_strength,
            emissive_strength=em_strength,
            alpha_mode=str(mdef.get("alphaMode", "OPAQUE")),
            alpha_cutoff=float(mdef.get("alphaCutoff", 0.5)),
            double_sided=bool(mdef.get("doubleSided", False)),
            extensions_seen=sorted(exts.keys()),
        )
        # Textures
        material_uvs.append(set())
        mat.base_color_tex = get_texture(pbr.get("baseColorTexture"), COLOR_SRGB)
        mr_tex = get_texture(pbr.get("metallicRoughnessTexture"), COLOR_LINEAR)
        mat.metallic_tex = mr_tex
        mat.roughness_tex = mr_tex
        if "occlusionTexture" in mdef:
            ao = mdef["occlusionTexture"]
            _require(isinstance(ao, dict) and type(ao.get("index")) is int, "invalid occlusion texture")
            strength = ao.get("strength", 1.0)
            _require(type(strength) in (int, float) and 0 <= strength <= 1, "invalid occlusion strength")
            mat.occlusion_tex = get_texture(ao, COLOR_LINEAR)
            mat.occlusion_strength = float(strength)
        if "normalTexture" in mdef:
            nt = mdef["normalTexture"]
            mat.normal_tex = get_texture(nt, COLOR_LINEAR)
            mat.normal_scale = float(nt.get("scale", 1.0))
        if "emissiveTexture" in mdef:
            mat.emission_tex = get_texture(mdef["emissiveTexture"], COLOR_SRGB)
        if mat.alpha_mode == "MASK" and mat.base_color_tex:
            mat.opacity_tex = mat.base_color_tex

        # KHR material extensions
        if "KHR_materials_ior" in exts:
            mat.specular_ior = float(exts["KHR_materials_ior"].get("ior", 1.5))
        if "KHR_materials_transmission" in exts:
            mat.transmission_weight = float(
                exts["KHR_materials_transmission"].get("transmissionFactor", 0.0)
            )
        if "KHR_materials_volume" in exts:
            vol = exts["KHR_materials_volume"]
            ac = vol.get("attenuationColor", [1.0, 1.0, 1.0])
            mat.transmission_color = (float(ac[0]), float(ac[1]), float(ac[2]))
            dist = float(vol.get("attenuationDistance", 0.0))
            mat.transmission_depth = dist if math.isfinite(dist) and dist > 0.0 else 0.0
            mat.volume_thickness = float(vol.get("thicknessFactor", 0.0))
        if "KHR_materials_clearcoat" in exts:
            cc = exts["KHR_materials_clearcoat"]
            mat.coat_weight = float(cc.get("clearcoatFactor", 0.0))
            mat.coat_roughness = float(cc.get("clearcoatRoughnessFactor", 0.08))
        if "KHR_materials_sheen" in exts:
            sh = exts["KHR_materials_sheen"]
            sc = [float(x) for x in sh.get("sheenColorFactor", [0.0, 0.0, 0.0])]
            smax = max(sc) if sc else 0.0
            if smax > 0.0:
                sw = min(1.0, smax)
                mat.sheen_weight = sw
                mat.sheen_color = (sc[0] / sw, sc[1] / sw, sc[2] / sw)
            mat.sheen_roughness = float(sh.get("sheenRoughnessFactor", 0.5))
        if "KHR_materials_anisotropy" in exts:
            an = exts["KHR_materials_anisotropy"]
            mat.specular_anisotropy = float(an.get("anisotropyStrength", 0.0))
            mat.specular_rotation = float(an.get("anisotropyRotation", 0.0))
        if "KHR_materials_iridescence" in exts:
            ir = exts["KHR_materials_iridescence"]
            mat.thin_film_weight = float(ir.get("iridescenceFactor", 0.0))
            mat.thin_film_ior = float(ir.get("iridescenceIor", 1.3))
            tmin = float(ir.get("iridescenceThicknessMinimum", 100.0))
            tmax = float(ir.get("iridescenceThicknessMaximum", 400.0))
            mat.thin_film_thickness_nm = 0.5 * (tmin + tmax) if tmax >= tmin else tmax

        scene.materials.append(mat)

    # 3. Meshes / Primitives -> unique GeometryIR entries (no duplication across instances)
    mesh_defs = doc.get("meshes", [])
    prim_map: dict[tuple[int, int], tuple[int, int, list[float]]] = {}
    for mesh_idx, mdef in enumerate(mesh_defs):
        mname = str(mdef.get("name", f"mesh_{mesh_idx}"))
        default_weights = [float(w) for w in mdef.get("weights", [])]
        for prim_idx, prim in enumerate(mdef.get("primitives", [])):
            mode = int(prim.get("mode", 4))
            if mode not in (4, 5, 6):
                scene.warnings.append(f"mesh[{mesh_idx}].prim[{prim_idx}] skipped unsupported mode {mode}")
                continue
            attrs = prim.get("attributes", {})
            _require("POSITION" in attrs, f"mesh[{mesh_idx}].prim[{prim_idx}] missing POSITION")
            positions = [(float(v[0]), float(v[1]), float(v[2])) for v in reader.read_accessor(attrs["POSITION"])]
            _require(len(positions) <= MAX_VERTICES, "mesh vertex count exceeds limit")

            if "indices" in prim:
                raw_indices = [int(v[0]) for v in reader.read_accessor(prim["indices"], as_int=True)]
            else:
                raw_indices = list(range(len(positions)))
            indices = _triangulate(raw_indices, mode, len(positions))
            _require(len(indices) <= MAX_INDICES, "mesh index count exceeds limit")
            if not indices:
                continue

            # Split every UV stream in the same triangle order as flat normals,
            # before _generate_normals replaces the source indices.
            uv_sets = []
            for i in range(sum(name.startswith("TEXCOORD_") for name in attrs)):
                name = f"TEXCOORD_{i}"
                _require(name in attrs, f"missing {name} in consecutive UV sets")
                coords = reader.read_accessor(attrs[name])
                _require(len(coords) == len(positions), f"{name} count mismatch")
                _require(len(coords[0]) == 2, f"{name} must be VEC2")
                values = [(float(u), float(v)) for u, v in coords]
                uv_sets.append([values[j] for j in indices] if flat_normals else values)

            normals: list[tuple[float, float, float]] = []
            if "NORMAL" in attrs and not flat_normals:
                normals = [_normalize_vec3((float(v[0]), float(v[1]), float(v[2]))) for v in reader.read_accessor(attrs["NORMAL"])]
                _require(len(normals) == len(positions), "NORMAL count mismatch")
            else:
                positions, normals, indices = _generate_normals(positions, indices, flat=flat_normals)

            tangents: list[tuple[float, float, float, float]] = []
            if "TANGENT" in attrs and not flat_normals:
                tangents = [(float(v[0]), float(v[1]), float(v[2]), float(v[3])) for v in reader.read_accessor(attrs["TANGENT"])]
                if len(tangents) != len(positions):
                    tangents = []

            joints: list[tuple[int, int, int, int]] = []
            weights: list[tuple[float, float, float, float]] = []
            if "JOINTS_0" in attrs and "WEIGHTS_0" in attrs and not flat_normals:
                raw_j = reader.read_accessor(attrs["JOINTS_0"], as_int=True)
                raw_w = reader.read_accessor(attrs["WEIGHTS_0"])
                if len(raw_j) == len(positions) and len(raw_w) == len(positions):
                    joints = [(j[0], j[1], j[2], j[3]) for j in raw_j]
                    weights = [(float(w[0]), float(w[1]), float(w[2]), float(w[3])) for w in raw_w]

            morph_targets: list[MorphTargetIR] = []
            target_names = (mdef.get("extras") or {}).get("targetNames", [])
            for tidx, tdict in enumerate(prim.get("targets", [])):
                tname = str(target_names[tidx]) if tidx < len(target_names) else f"target_{tidx}"
                mt = MorphTargetIR(name=tname)
                if "POSITION" in tdict:
                    mt.position_deltas = [(float(v[0]), float(v[1]), float(v[2])) for v in reader.read_accessor(tdict["POSITION"])]
                if "NORMAL" in tdict:
                    mt.normal_deltas = [(float(v[0]), float(v[1]), float(v[2])) for v in reader.read_accessor(tdict["NORMAL"])]
                if "TANGENT" in tdict:
                    mt.tangent_deltas = [(float(v[0]), float(v[1]), float(v[2])) for v in reader.read_accessor(tdict["TANGENT"])]
                morph_targets.append(mt)

            gid = len(scene.geometries) + 1
            geo = GeometryIR(
                id=gid,
                name=mname if len(mdef.get("primitives", [])) == 1 else f"{mname}_p{prim_idx}",
                positions=positions,
                normals=normals,
                indices=indices,
                uvs=uv_sets[0] if uv_sets else [],
                extra_uvs=uv_sets[1:],
                tangents=tangents,
                joints=joints,
                weights=weights,
                morph_targets=morph_targets,
            )
            geo.compute_bounds()
            scene.geometries.append(geo)
            mat_id = (int(prim["material"]) + 1) if "material" in prim else 0
            if mat_id > len(scene.materials):
                raise GltfError(f"primitive material index out of range: {prim['material']}")
            if mat_id > 0:
                for channel in material_uvs[mat_id - 1]:
                    _require(channel < len(uv_sets), f"material references missing TEXCOORD_{channel}")
            prim_map[(mesh_idx, prim_idx)] = (gid, mat_id, default_weights)

    # 4. Node hierarchy, local/world matrices, cameras, instances
    node_defs = doc.get("nodes", [])
    _require(len(node_defs) <= MAX_NODES, "node count exceeds limit")

    def node_local_matrix(nd: dict[str, Any]) -> list[float]:
        if "matrix" in nd:
            m = [float(x) for x in nd["matrix"]]
            _require(len(m) == 16, "node matrix must have 16 elements")
            _check_finite(m, "node.matrix")
            return m
        t = [float(x) for x in nd.get("translation", [0.0, 0.0, 0.0])]
        r = [float(x) for x in nd.get("rotation", [0.0, 0.0, 0.0, 1.0])]
        s = [float(x) for x in nd.get("scale", [1.0, 1.0, 1.0])]
        _check_finite(t + r + s, "node.TRS")
        return _mat4_from_trs(t, r, s)

    local_mats = [node_local_matrix(nd) for nd in node_defs]
    world_mats = [_identity_mat4() for _ in node_defs]
    parent_of: dict[int, int] = {}
    for nidx, nd in enumerate(node_defs):
        for ch in nd.get("children", []):
            _require(isinstance(ch, int) and 0 <= ch < len(node_defs), f"child node index out of range: {ch}")
            _require(ch not in parent_of, f"node {ch} has multiple parents")
            parent_of[ch] = nidx

    # Determine root nodes from active scene (or all nodes without parents).
    scenes = doc.get("scenes", [])
    active_scene = int(doc.get("scene", 0)) if scenes else -1
    if 0 <= active_scene < len(scenes):
        root_nodes = [int(i) for i in scenes[active_scene].get("nodes", [])]
    else:
        root_nodes = [i for i in range(len(node_defs)) if i not in parent_of]

    visiting: set[int] = set()
    visited: set[int] = set()

    def walk(nidx: int, parent_world: list[float]) -> None:
        _require(0 <= nidx < len(node_defs), f"root node index out of range: {nidx}")
        _require(nidx not in visiting, f"cycle detected in node hierarchy at node {nidx}")
        if nidx in visited:
            return
        visiting.add(nidx)
        w = _mat4_mul(parent_world, local_mats[nidx])
        world_mats[nidx] = w
        for ch in node_defs[nidx].get("children", []):
            walk(ch, w)
        visiting.remove(nidx)
        visited.add(nidx)

    ident = _identity_mat4()
    for ridx in root_nodes:
        walk(ridx, ident)
    _load_punctual_lights(scene, doc, visited, parent_of)
    # Also compute transforms for unreferenced nodes (e.g., skeleton joints).
    for nidx in range(len(node_defs)):
        if nidx not in visited and nidx not in parent_of:
            walk(nidx, ident)

    # 5. Skins -> SkeletonIR
    skin_defs = doc.get("skins", [])
    joint_map: dict[tuple[int, int], int] = {}  # (node_index, skin_id) -> joint index
    node_to_skeletons: dict[int, list[tuple[int, int]]] = {}
    for sidx, sdef in enumerate(skin_defs):
        j_nodes = [int(j) for j in sdef.get("joints", [])]
        if "inverseBindMatrices" in sdef:
            raw_ibm = reader.read_accessor(sdef["inverseBindMatrices"])
            _require(len(raw_ibm) == len(j_nodes), "inverseBindMatrices count mismatch")
            ibms = [[float(x) for x in m] for m in raw_ibm]
        else:
            ibms = [_identity_mat4() for _ in j_nodes]
        node_to_jidx = {n: i for i, n in enumerate(j_nodes)}
        joints_ir: list[JointIR] = []
        sid = sidx + 1
        for i, nidx in enumerate(j_nodes):
            _require(0 <= nidx < len(node_defs), "skin joint node index out of range")
            p_node = parent_of.get(nidx, -1)
            p_jidx = node_to_jidx.get(p_node, -1)
            joints_ir.append(
                JointIR(
                    name=str(node_defs[nidx].get("name", f"joint_{i}")),
                    parent=p_jidx,
                    local_bind=local_mats[nidx],
                    inverse_bind=ibms[i],
                    node_index=nidx,
                )
            )
            joint_map[(nidx, sid)] = i
            node_to_skeletons.setdefault(nidx, []).append((sid, i))
        scene.skeletons.append(
            SkeletonIR(id=sid, name=str(sdef.get("name", f"skin_{sidx}")), joints=joints_ir)
        )

    # 6. Instantiate meshes & cameras from nodes
    node_to_instances: dict[int, list[int]] = {}
    skin_to_instances: dict[int, list[int]] = {}
    cam_defs = doc.get("cameras", [])
    for nidx, nd in enumerate(node_defs):
        if nidx not in visited:
            continue
        wmat = world_mats[nidx]
        nname = str(nd.get("name", f"node_{nidx}"))
        if "camera" in nd:
            cidx = int(nd["camera"])
            _require(0 <= cidx < len(cam_defs), "camera index out of range")
            cdef = cam_defs[cidx]
            ctype = cdef.get("type", "perspective")
            eye = (wmat[12], wmat[13], wmat[14])
            fwd = _normalize_vec3((-wmat[8], -wmat[9], -wmat[10]))
            up = _normalize_vec3((wmat[4], wmat[5], wmat[6]))
            target = (eye[0] + fwd[0], eye[1] + fwd[1], eye[2] + fwd[2])
            cid = len(scene.cameras) + 1
            if ctype == "perspective":
                persp = cdef.get("perspective", {})
                fov_deg = math.degrees(float(persp.get("yfov", math.radians(45.0))))
                scene.cameras.append(
                    CameraIR(
                        id=cid,
                        name=str(cdef.get("name", nname)),
                        eye=eye,
                        target=target,
                        up=up,
                        fov_deg=fov_deg,
                        znear=float(persp.get("znear", 0.01)),
                        zfar=float(persp.get("zfar", 1000.0)),
                        projection_type="perspective",
                        world_transform=wmat,
                    )
                )
            else:
                ortho = cdef.get("orthographic", {})
                scene.cameras.append(
                    CameraIR(
                        id=cid,
                        name=str(cdef.get("name", nname)),
                        eye=eye,
                        target=target,
                        up=up,
                        fov_deg=45.0,
                        znear=float(ortho.get("znear", 0.01)),
                        zfar=float(ortho.get("zfar", 1000.0)),
                        projection_type="orthographic",
                        xmag=float(ortho.get("xmag", 1.0)),
                        ymag=float(ortho.get("ymag", 1.0)),
                        world_transform=wmat,
                    )
                )
            if scene.active_camera_id == 0:
                scene.active_camera_id = cid

        if "mesh" in nd:
            mesh_idx = int(nd["mesh"])
            _require(0 <= mesh_idx < len(mesh_defs), "mesh index out of range")
            skel_id = (int(nd["skin"]) + 1) if "skin" in nd else 0
            node_weights = [float(w) for w in nd.get("weights", [])]
            for prim_idx in range(len(mesh_defs[mesh_idx].get("primitives", []))):
                entry = prim_map.get((mesh_idx, prim_idx))
                if entry is None:
                    continue
                gid, mat_id, def_w = entry
                iid = len(scene.instances) + 1
                inst = InstanceIR(
                    id=iid,
                    name=nname if prim_idx == 0 else f"{nname}_p{prim_idx}",
                    geometry_id=gid,
                    material_id=mat_id,
                    transform=list(wmat),
                    prev_transform=list(wmat),
                    local_transform=list(local_mats[nidx]),
                    skeleton_id=skel_id,
                    morph_weights=list(node_weights if node_weights else def_w),
                )
                scene.instances.append(inst)
                node_to_instances.setdefault(nidx, []).append(iid)
                if skel_id:
                    skin_to_instances.setdefault(skel_id, []).append(iid)

    # 7. Animations (STEP, LINEAR, CUBICSPLINE)
    interp_map = {"STEP": INTERP_STEP, "LINEAR": INTERP_LINEAR, "CUBICSPLINE": INTERP_CUBICSPLINE}
    for aidx, adef in enumerate(doc.get("animations", [])):
        samplers = adef.get("samplers", [])
        channels = adef.get("channels", [])
        clip = AnimationClipIR(id=aidx + 1, name=str(adef.get("name", f"animation_{aidx}")))
        ttracks: dict[tuple[int, int, int], TransformTrackIR] = {}
        mtracks: dict[tuple[int, int, int], MorphTrackIR] = {}

        for ch in channels:
            sidx = ch.get("sampler")
            _require(isinstance(sidx, int) and 0 <= sidx < len(samplers), "animation sampler out of range")
            sampler = samplers[sidx]
            interp = interp_map.get(sampler.get("interpolation", "LINEAR"), INTERP_LINEAR)
            target = ch.get("target", {})
            t_node = target.get("node")
            t_path = target.get("path")
            if t_node is None or t_path not in ("translation", "rotation", "scale", "weights"):
                continue
            _require(0 <= t_node < len(node_defs), "animation target node out of range")
            if t_node in scene.punctual_nodes and t_path != "weights":
                scene.warnings.append(
                    f"{PUNCTUAL}: animation[{aidx}] affects node[{t_node}].{t_path}, "
                    "exporting affected lights at their static transforms"
                )
            times = [float(v[0]) for v in reader.read_accessor(sampler["input"])]
            if times:
                clip.duration = max(clip.duration, max(times))
            outputs = [tuple(float(x) for x in v) for v in reader.read_accessor(sampler["output"])]

            # Resolve target (instance_id, joint_index) pairs.
            targets: list[tuple[int, int]] = []
            if t_node in node_to_instances:
                for iid in node_to_instances[t_node]:
                    targets.append((iid, 0xFFFFFFFF))
            elif t_node in node_to_skeletons:
                for sid, jidx in node_to_skeletons[t_node]:
                    for iid in skin_to_instances.get(sid, []):
                        targets.append((iid, jidx))
            else:
                # Non-mesh parent node (e.g., BoxAnimated root transform). Find descendant instances.
                stack = list(node_defs[t_node].get("children", []))
                seen_desc: set[int] = set()
                while stack:
                    cur = stack.pop()
                    if cur in seen_desc:
                        continue
                    seen_desc.add(cur)
                    for iid in node_to_instances.get(cur, []):
                        targets.append((iid, 0xFFFFFFFF))
                    stack.extend(node_defs[cur].get("children", []))

            if not targets:
                continue

            if t_path == "weights":
                if not times:
                    continue
                stride = len(outputs) // len(times)
                if interp == INTERP_CUBICSPLINE:
                    target_count = stride // 3
                else:
                    target_count = stride
                for iid, _ in targets:
                    for mti in range(target_count):
                        key = (iid, mti, interp)
                        if key not in mtracks:
                            mtracks[key] = MorphTrackIR(
                                target_instance=iid, target_index=mti, interpolation=interp
                            )
                        mt = mtracks[key]
                        for ki, tm in enumerate(times):
                            if interp == INTERP_CUBICSPLINE:
                                base = ki * 3 * target_count
                                iv = outputs[base + mti][0]
                                vv = outputs[base + target_count + mti][0]
                                ov = outputs[base + 2 * target_count + mti][0]
                            else:
                                iv = ov = 0.0
                                vv = outputs[ki * target_count + mti][0]
                            mt.weights.append(KeyframeIR(tm, (vv,), (iv,), (ov,)))
                continue

            # translation / rotation / scale
            expected = len(times) * (3 if interp == INTERP_CUBICSPLINE else 1)
            _require(len(outputs) == expected, f"animation output count mismatch for {t_path}")
            kfs: list[KeyframeIR] = []
            zdim = 4 if t_path == "rotation" else 3
            zero = tuple([0.0] * zdim)
            for ki, tm in enumerate(times):
                if interp == INTERP_CUBICSPLINE:
                    in_t, val, out_t = outputs[3 * ki], outputs[3 * ki + 1], outputs[3 * ki + 2]
                else:
                    in_t, val, out_t = zero, outputs[ki], zero
                kfs.append(KeyframeIR(tm, val, in_t, out_t))

            for iid, jidx in targets:
                key = (iid, jidx, interp)
                if key not in ttracks:
                    ttracks[key] = TransformTrackIR(
                        target_instance=iid, target_joint=jidx, interpolation=interp
                    )
                tr = ttracks[key]
                if t_path == "translation":
                    tr.translations = list(kfs)
                elif t_path == "rotation":
                    tr.rotations = list(kfs)
                elif t_path == "scale":
                    tr.scales = list(kfs)

        clip.transform_tracks = list(ttracks.values())
        clip.morph_tracks = list(mtracks.values())
        if clip.transform_tracks or clip.morph_tracks:
            scene.animations.append(clip)

    return scene


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import glTF 2.0 / GLB into Prisma PRMW v1 wire stream.")
    parser.add_argument("input", help="Path to .gltf or .glb file")
    parser.add_argument("--wire", help="Write PRMW v1 binary wire stream to this path")
    parser.add_argument("--summary", help="Write JSON summary to this path (default: stdout)")
    parser.add_argument("--flat-normals", action="store_true", help="Generate flat normals")
    args = parser.parse_args(argv)

    scene = load_gltf(args.input, flat_normals=args.flat_normals)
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
