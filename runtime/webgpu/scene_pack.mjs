// Prisma Engine v2 WebGPU runtime binary packer, PRMW v1 wire codec,
// flat stackless BVH builder, dirty-range uploader, and pure-Node PNG writer.
// Exact ABI counterpart: include/prisma/gpu_abi.hpp & examples/compute/scene_abi.wgsl.
// Exact wire counterpart: include/prisma/wire.hpp & studio/wire.py.

import { deflateSync } from 'node:zlib';

export const ABI_MAGIC = 0x41425250; // "PRBA" little-endian
export const ABI_VERSION = 1;
export const INVALID_ID = 0;

export const STRUCT_SIZES = Object.freeze({
  instance: 288,
  material: 208,
  light: 80,
  camera: 112,
  filmHeader: 64,
  bvhHeader: 64,
  bvhNode: 32,
  triangle: 96,
});

export const AOV = Object.freeze({
  BEAUTY: 1 << 0,
  ALBEDO: 1 << 1,
  SHADING_NORMAL: 1 << 2,
  GEO_NORMAL: 1 << 3,
  DEPTH: 1 << 4,
  MOTION_VECTOR: 1 << 5,
  INSTANCE_ID: 1 << 6,
  SAMPLE_COUNT: 1 << 7,
  VARIANCE: 1 << 8,
});

export const WIRE_MAGIC = 0x574D5250; // "PRMW" little-endian
export const WIRE_VERSION = 1;
export const WIRE_HEADER_SIZE = 24;
export const MAX_PAYLOAD_BYTES = 256 * 1024 * 1024;

export const FLAG_NONE = 0;
export const FLAG_INCREMENTAL = 1 << 0;
export const FLAG_END_OF_BATCH = 1 << 1;

export const Opcode = Object.freeze({
  HELLO: 0x0001,
  ACK: 0x0002,
  ERROR: 0x0003,
  GEOMETRY_VERTICES: 0x0010,
  GEOMETRY_NORMALS: 0x0011,
  GEOMETRY_INDICES: 0x0012,
  GEOMETRY_UVS: 0x0013,
  GEOMETRY_TANGENTS: 0x0014,
  GEOMETRY_CURVES: 0x0015,
  INSTANCE_TRANSFORMS: 0x0020,
  INSTANCE_BATCH: 0x0021,
  TEXTURE_DATA: 0x0030,
  MATERIAL_BATCH: 0x0040,
  LIGHT_BATCH: 0x0050,
  CAMERA_STATE: 0x0060,
  FILM_HEADER: 0x0070,
  SCENE_SYNC: 0x0080,
});

export const LightType = Object.freeze({
  AreaRect: 0,
  AreaDisc: 1,
  Point: 2,
  Directional: 3,
  EnvironmentHDRI: 4,
});

export const LightFlags = Object.freeze({
  None: 0,
  VisibleToCamera: 1 << 0,
  VisibleToDiffuse: 1 << 1,
  VisibleToSpecular: 1 << 2,
  EnableMIS: 1 << 3,
  CastShadow: 1 << 4,
  Default: 0x1f,
});

export class WireError extends Error {
  constructor(message) {
    super(message);
    this.name = 'WireError';
  }
}

// ---------- IEEE 802.3 CRC-32 (matches Python zlib.crc32 & C++ prisma::wire::crc32) ----------

const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
    }
    table[i] = c >>> 0;
  }
  return table;
})();

export function crc32(data) {
  const bytes = data instanceof Uint8Array
    ? data
    : new Uint8Array(data.buffer || data, data.byteOffset || 0, data.byteLength ?? data.length);
  let crc = 0xFFFFFFFF;
  for (let i = 0; i < bytes.length; i++) {
    crc = CRC32_TABLE[(crc ^ bytes[i]) & 0xFF] ^ (crc >>> 8);
  }
  return (crc ^ 0xFFFFFFFF) >>> 0;
}

// ---------- PRMW v1 binary wire framing ----------

function validateWireHeader(magic, version, payloadLength) {
  if (magic !== WIRE_MAGIC) {
    throw new WireError(`invalid magic: 0x${magic.toString(16)}`);
  }
  if (version !== WIRE_VERSION) {
    throw new WireError(`unsupported version: ${version}`);
  }
  if (payloadLength > MAX_PAYLOAD_BYTES) {
    throw new WireError(`payload exceeds limit: ${payloadLength}`);
  }
}

export function encodeWireFrame(opcode, resourceId = 0, payload = new Uint8Array(0), flags = FLAG_NONE) {
  const bytes = payload instanceof Uint8Array ? payload : new Uint8Array(payload);
  if (bytes.byteLength > MAX_PAYLOAD_BYTES) {
    throw new WireError(`payload exceeds limit: ${bytes.byteLength}`);
  }
  const out = new Uint8Array(WIRE_HEADER_SIZE + bytes.byteLength);
  const view = new DataView(out.buffer, out.byteOffset, out.byteLength);
  view.setUint32(0, WIRE_MAGIC, true);
  view.setUint16(4, WIRE_VERSION, true);
  view.setUint16(6, opcode & 0xFFFF, true);
  view.setUint32(8, resourceId >>> 0, true);
  view.setUint32(12, flags >>> 0, true);
  view.setUint32(16, bytes.byteLength >>> 0, true);
  view.setUint32(20, crc32(bytes), true);
  if (bytes.byteLength > 0) out.set(bytes, WIRE_HEADER_SIZE);
  return out;
}

export function decodeWireFrame(buffer, byteOffset = 0) {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  if (bytes.byteLength - byteOffset < WIRE_HEADER_SIZE) {
    throw new WireError('truncated frame header');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset + byteOffset, bytes.byteLength - byteOffset);
  const magic = view.getUint32(0, true);
  const version = view.getUint16(4, true);
  const opcode = view.getUint16(6, true);
  const resourceId = view.getUint32(8, true);
  const flags = view.getUint32(12, true);
  const payloadLength = view.getUint32(16, true);
  const checksum = view.getUint32(20, true);
  validateWireHeader(magic, version, payloadLength);
  const total = WIRE_HEADER_SIZE + payloadLength;
  if (bytes.byteLength - byteOffset < total) {
    throw new WireError('truncated frame payload');
  }
  const payload = bytes.slice(byteOffset + WIRE_HEADER_SIZE, byteOffset + total);
  if (crc32(payload) !== checksum) {
    throw new WireError('CRC32 mismatch');
  }
  return {
    frame: {
      header: {
        magic,
        version,
        opcode,
        resource_id: resourceId,
        flags,
        payload_length: payloadLength,
        crc32: checksum,
      },
      payload,
    },
    bytesConsumed: total,
  };
}

export function readWireStream(buffer) {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const frames = [];
  let offset = 0;
  while (offset < bytes.byteLength) {
    const { frame, bytesConsumed } = decodeWireFrame(bytes, offset);
    frames.push(frame);
    offset += bytesConsumed;
  }
  return frames;
}

export function encodeSceneSync(version, dirtyMask, flags = FLAG_INCREMENTAL) {
  const payload = new Uint8Array(16);
  const view = new DataView(payload.buffer);
  view.setBigUint64(0, BigInt(version), true);
  view.setUint32(8, dirtyMask >>> 0, true);
  view.setUint32(12, 0, true);
  return encodeWireFrame(Opcode.SCENE_SYNC, 0, payload, flags);
}

export function decodeSceneSync(payload) {
  const bytes = payload instanceof Uint8Array ? payload : new Uint8Array(payload);
  if (bytes.byteLength !== 16) {
    throw new WireError('unexpected SceneSync payload size');
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, 16);
  return {
    version: view.getBigUint64(0, true),
    dirtyMask: view.getUint32(8, true),
  };
}

// ---------- Column-major 4x4 matrix math (matches prisma::scene::Mat4) ----------

export function identityMat4() {
  return [
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ];
}

export function normalizeQuat(q = [0, 0, 0, 1]) {
  const [x, y, z, w] = q;
  const len = Math.hypot(x, y, z, w);
  if (len <= 1e-12) return [0, 0, 0, 1];
  return [x / len, y / len, z / len, w / len];
}

export function mat4FromTrs(t = [0, 0, 0], r = [0, 0, 0, 1], s = [1, 1, 1]) {
  const [qx, qy, qz, qw] = normalizeQuat(r);
  const [sx, sy, sz] = Array.isArray(s) ? s : [s, s, s];
  const xx = qx * qx, yy = qy * qy, zz = qz * qz;
  const xy = qx * qy, xz = qx * qz, yz = qy * qz;
  const wx = qw * qx, wy = qw * qy, wz = qw * qz;
  return [
    (1 - 2 * (yy + zz)) * sx, (2 * (xy + wz)) * sx, (2 * (xz - wy)) * sx, 0,
    (2 * (xy - wz)) * sy, (1 - 2 * (xx + zz)) * sy, (2 * (yz + wx)) * sy, 0,
    (2 * (xz + wy)) * sz, (2 * (yz - wx)) * sz, (1 - 2 * (xx + yy)) * sz, 0,
    t[0], t[1], t[2], 1,
  ];
}

export function invertAffineMat4(m) {
  const a00 = m[0], a01 = m[4], a02 = m[8];
  const a10 = m[1], a11 = m[5], a12 = m[9];
  const a20 = m[2], a21 = m[6], a22 = m[10];
  const c00 = a11 * a22 - a12 * a21;
  const c01 = a12 * a20 - a10 * a22;
  const c02 = a10 * a21 - a11 * a20;
  const det = a00 * c00 + a01 * c01 + a02 * c02;
  if (Math.abs(det) < 1e-18 || !Number.isFinite(det)) {
    throw new RangeError('singular transform matrix');
  }
  const invDet = 1 / det;
  const i00 = c00 * invDet;
  const i01 = (a02 * a21 - a01 * a22) * invDet;
  const i02 = (a01 * a12 - a02 * a11) * invDet;
  const i10 = c01 * invDet;
  const i11 = (a00 * a22 - a02 * a20) * invDet;
  const i12 = (a02 * a10 - a00 * a12) * invDet;
  const i20 = c02 * invDet;
  const i21 = (a01 * a20 - a00 * a21) * invDet;
  const i22 = (a00 * a11 - a01 * a10) * invDet;
  const tx = m[12], ty = m[13], tz = m[14];
  return [
    i00, i10, i20, 0,
    i01, i11, i21, 0,
    i02, i12, i22, 0,
    -(i00 * tx + i01 * ty + i02 * tz),
    -(i10 * tx + i11 * ty + i12 * tz),
    -(i20 * tx + i21 * ty + i22 * tz),
    1,
  ];
}

export function normalMatrixFromInverse(inv) {
  // Inverse-transpose of upper-left 3x3, zero translation, column-major.
  return [
    inv[0], inv[4], inv[8], 0,
    inv[1], inv[5], inv[9], 0,
    inv[2], inv[6], inv[10], 0,
    0, 0, 0, 1,
  ];
}

export function transformPoint(m, p) {
  return [
    m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
    m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
    m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
  ];
}

// ---------- ABI v1 struct packers ----------

function allocOrSlice(size, target, byteOffset) {
  if (!target) {
    const out = new Uint8Array(size);
    return { out, view: new DataView(out.buffer, out.byteOffset, size), off: 0 };
  }
  if (byteOffset + size > target.byteLength) {
    throw new RangeError(`buffer overflow: need ${byteOffset + size}, have ${target.byteLength}`);
  }
  return {
    out: target,
    view: new DataView(target.buffer, target.byteOffset, target.byteLength),
    off: byteOffset,
  };
}

function writeMat4(view, off, m) {
  for (let i = 0; i < 16; i++) {
    view.setFloat32(off + i * 4, m[i], true);
  }
}

function writeVec4f(view, off, x, y, z, w) {
  view.setFloat32(off, x, true);
  view.setFloat32(off + 4, y, true);
  view.setFloat32(off + 8, z, true);
  view.setFloat32(off + 12, w, true);
}

function writeVec4u(view, off, x, y, z, w) {
  view.setUint32(off, x >>> 0, true);
  view.setUint32(off + 4, y >>> 0, true);
  view.setUint32(off + 8, z >>> 0, true);
  view.setUint32(off + 12, w >>> 0, true);
}

export function packInstance(inst, target = null, byteOffset = 0) {
  const { out, view, off } = allocOrSlice(STRUCT_SIZES.instance, target, byteOffset);
  const transform = inst.transform
    ? inst.transform
    : mat4FromTrs(inst.translation ?? [0, 0, 0], inst.rotation ?? [0, 0, 0, 1], inst.scale ?? [1, 1, 1]);
  const invTransform = inst.inv_transform ?? inst.inverse_transform ?? invertAffineMat4(transform);
  const normalMatrix = inst.normal_matrix ?? normalMatrixFromInverse(invTransform);
  const prevTransform = inst.prev_transform ?? transform;

  writeMat4(view, off + 0, transform);
  writeMat4(view, off + 64, invTransform);
  writeMat4(view, off + 128, normalMatrix);
  writeMat4(view, off + 192, prevTransform);
  writeVec4u(
    view,
    off + 256,
    inst.id ?? inst.instance_id ?? 0,
    inst.geometry_id ?? 0,
    inst.material_id ?? 0,
    inst.ray_mask ?? 0xFFFFFFFF,
  );
  writeVec4u(
    view,
    off + 272,
    inst.visible === false ? 0 : 1,
    inst.skeleton_id ?? 0,
    inst.blas_index ?? 0,
    0,
  );
  return out;
}

export function packMaterial(mat, target = null, byteOffset = 0) {
  const { out, view, off } = allocOrSlice(STRUCT_SIZES.material, target, byteOffset);
  const base = mat.base_color ?? [0.8, 0.8, 0.8];
  const coat = mat.coat_color ?? [1, 1, 1];
  const sheen = mat.sheen_color ?? [1, 1, 1];
  const trans = mat.transmission_color ?? [1, 1, 1];
  const sss = mat.subsurface_color ?? [1, 1, 1];
  const emit = mat.emission_color ?? [1, 1, 1];

  writeVec4f(view, off + 0, base[0], base[1], base[2], mat.base_weight ?? 1);
  writeVec4f(
    view,
    off + 16,
    mat.metalness ?? 0,
    mat.specular_roughness ?? 0.5,
    mat.specular_ior ?? 1.5,
    mat.specular_anisotropy ?? 0,
  );
  writeVec4f(view, off + 32, coat[0], coat[1], coat[2], mat.coat_weight ?? 0);
  writeVec4f(
    view,
    off + 48,
    mat.coat_roughness ?? 0.08,
    mat.coat_ior ?? 1.5,
    mat.specular_rotation ?? 0,
    mat.opacity ?? 1,
  );
  writeVec4f(view, off + 64, sheen[0], sheen[1], sheen[2], mat.sheen_weight ?? 0);
  writeVec4f(
    view,
    off + 80,
    mat.sheen_roughness ?? 0.3,
    mat.thin_film_weight ?? 0,
    mat.thin_film_thickness_nm ?? 500,
    mat.thin_film_ior ?? 1.5,
  );
  writeVec4f(view, off + 96, trans[0], trans[1], trans[2], mat.transmission_weight ?? 0);
  writeVec4f(
    view,
    off + 112,
    mat.transmission_depth ?? 0,
    mat.subsurface_weight ?? 0,
    mat.subsurface_radius ?? 1,
    mat.legacy_grain ?? 0,
  );
  writeVec4f(view, off + 128, sss[0], sss[1], sss[2], mat.displacement_scale ?? 0);
  writeVec4f(view, off + 144, emit[0], emit[1], emit[2], mat.emission_luminance ?? 0);
  writeVec4u(
    view,
    off + 160,
    mat.base_color_tex ?? 0,
    mat.roughness_tex ?? 0,
    mat.normal_tex ?? 0,
    mat.height_tex ?? 0,
  );
  view.setUint32(off + 176, (mat.metallic_tex ?? 0) >>> 0, true);
  view.setUint32(off + 180, (mat.emission_tex ?? 0) >>> 0, true);
  view.setUint32(off + 184, (mat.opacity_tex ?? 0) >>> 0, true);
  // transmission_priority is signed int32 bitcast to u32 in WGSL/C++.
  view.setInt32(off + 188, (mat.transmission_priority ?? 0) | 0, true);
  writeVec4f(view, off + 192, mat.normal_scale ?? 1, 0, 0, 0);
  return out;
}

const LIGHT_TYPE_NAMES = {
  area_rect: LightType.AreaRect,
  area_disc: LightType.AreaDisc,
  point: LightType.Point,
  directional: LightType.Directional,
  environment_hdri: LightType.EnvironmentHDRI,
};

export function packLight(light, target = null, byteOffset = 0) {
  const { out, view, off } = allocOrSlice(STRUCT_SIZES.light, target, byteOffset);
  const pos = light.position ?? [0, 3, 0];
  const dir = light.direction ?? [0, -1, 0];
  const up = light.up ?? [0, 0, 1];
  const size = light.size ?? [1, 1];
  const rad = light.radiance ?? [1, 1, 1];
  const typeVal = typeof light.type === 'string'
    ? (LIGHT_TYPE_NAMES[light.type.toLowerCase()] ?? LightType.AreaRect)
    : (light.type ?? LightType.AreaRect);

  writeVec4f(view, off + 0, pos[0], pos[1], pos[2], light.gain ?? 1);
  writeVec4f(view, off + 16, dir[0], dir[1], dir[2], light.rotation_rad ?? 0);
  writeVec4f(view, off + 32, up[0], up[1], up[2], size[0]);
  writeVec4f(view, off + 48, rad[0], rad[1], rad[2], size[1]);
  writeVec4u(
    view,
    off + 64,
    light.id ?? 0,
    typeVal,
    light.flags ?? LightFlags.Default,
    light.environment_tex ?? 0,
  );
  return out;
}

export function packCamera(cam, width, height, frameIndex = 0, target = null, byteOffset = 0) {
  const { out, view, off } = allocOrSlice(STRUCT_SIZES.camera, target, byteOffset);
  const eye = cam.eye ?? [0, 1, 5];
  const tgt = cam.target ?? [0, 0, 0];
  const up = cam.up ?? [0, 1, 0];
  const pEye = cam.prev_eye ?? eye;
  const pTgt = cam.prev_target ?? tgt;
  const pUp = cam.prev_up ?? up;

  writeVec4f(view, off + 0, eye[0], eye[1], eye[2], cam.fov_deg ?? 45);
  writeVec4f(view, off + 16, tgt[0], tgt[1], tgt[2], cam.focal_mm ?? 0);
  writeVec4f(view, off + 32, up[0], up[1], up[2], cam.f_stop ?? 0);
  writeVec4f(view, off + 48, pEye[0], pEye[1], pEye[2], cam.focus_mm ?? 0);
  writeVec4f(view, off + 64, pTgt[0], pTgt[1], pTgt[2], cam.shutter_open ?? 0);
  writeVec4f(view, off + 80, pUp[0], pUp[1], pUp[2], cam.shutter_close ?? 0);
  writeVec4u(view, off + 96, cam.id ?? 1, width, height, frameIndex);
  return out;
}

export function packFilmHeader(
  cfg,
  startSpp,
  endSpp,
  seed = 0,
  frameIndex = 0,
  timeSec = 0,
  sampleCountTotal = 0n,
  target = null,
  byteOffset = 0,
) {
  const { out, view, off } = allocOrSlice(STRUCT_SIZES.filmHeader, target, byteOffset);
  const total = BigInt(sampleCountTotal);
  const lo = Number(total & 0xFFFFFFFFn);
  const hi = Number((total >> 32n) & 0xFFFFFFFFn);
  const flags = cfg.denoise ? 1 : 0;

  writeVec4u(view, off + 0, cfg.width, cfg.height, startSpp, endSpp);
  writeVec4u(
    view,
    off + 16,
    cfg.target_spp ?? endSpp,
    cfg.aovs ?? AOV.BEAUTY,
    cfg.min_adaptive_spp ?? 8,
    flags,
  );
  writeVec4f(
    view,
    off + 32,
    cfg.exposure_ev ?? 0,
    cfg.max_sample_luminance ?? 0,
    cfg.adaptive_threshold ?? 0,
    timeSec,
  );
  writeVec4u(view, off + 48, seed, frameIndex, lo, hi);
  return out;
}

export function packBvhHeader(hdr, target = null, byteOffset = 0) {
  const { out, view, off } = allocOrSlice(STRUCT_SIZES.bvhHeader, target, byteOffset);
  const lo = hdr.bounds_min ?? hdr.lo ?? [0, 0, 0];
  const hi = hdr.bounds_max ?? hdr.hi ?? [0, 0, 0];
  const ver = BigInt(hdr.version ?? 1);
  writeVec4f(view, off + 0, lo[0], lo[1], lo[2], 0);
  writeVec4f(view, off + 16, hi[0], hi[1], hi[2], 0);
  writeVec4u(
    view,
    off + 32,
    hdr.node_offset ?? 0,
    hdr.node_count ?? 0,
    hdr.prim_offset ?? 0,
    hdr.prim_count ?? 0,
  );
  writeVec4u(
    view,
    off + 48,
    hdr.level ?? 0,
    hdr.id ?? 0,
    Number(ver & 0xFFFFFFFFn),
    Number((ver >> 32n) & 0xFFFFFFFFn),
  );
  return out;
}

export function packBvhNode(node, target = null, byteOffset = 0) {
  const { out, view, off } = allocOrSlice(STRUCT_SIZES.bvhNode, target, byteOffset);
  view.setFloat32(off + 0, node.lo[0], true);
  view.setFloat32(off + 4, node.lo[1], true);
  view.setFloat32(off + 8, node.lo[2], true);
  view.setUint32(off + 12, node.first >>> 0, true);
  view.setFloat32(off + 16, node.hi[0], true);
  view.setFloat32(off + 20, node.hi[1], true);
  view.setFloat32(off + 24, node.hi[2], true);
  view.setUint32(off + 28, node.count >>> 0, true);
  return out;
}

export function packTriangle(tri, target = null, byteOffset = 0) {
  const { out, view, off } = allocOrSlice(STRUCT_SIZES.triangle, target, byteOffset);
  writeVec4f(view, off + 0, tri.a[0], tri.a[1], tri.a[2], tri.a[3] ?? 0);
  writeVec4f(view, off + 16, tri.b[0], tri.b[1], tri.b[2], tri.b[3] ?? 0);
  writeVec4f(view, off + 32, tri.c[0], tri.c[1], tri.c[2], tri.c[3] ?? 0);
  writeVec4f(view, off + 48, tri.na[0], tri.na[1], tri.na[2], tri.na[3] ?? 0);
  writeVec4f(view, off + 64, tri.nb[0], tri.nb[1], tri.nb[2], tri.nb[3] ?? 0);
  writeVec4f(view, off + 80, tri.nc[0], tri.nc[1], tri.nc[2], tri.nc[3] ?? 0);
  return out;
}

export function packBatch(items, size, packer) {
  const out = new Uint8Array(Math.max(1, items.length) * size);
  for (let i = 0; i < items.length; i++) {
    packer(items[i], out, i * size);
  }
  return out;
}

export const packInstances = items => packBatch(items, STRUCT_SIZES.instance, packInstance);
export const packMaterials = items => packBatch(items, STRUCT_SIZES.material, packMaterial);
export const packLights = items => packBatch(items, STRUCT_SIZES.light, packLight);
export const packBvhHeaders = items => packBatch(items, STRUCT_SIZES.bvhHeader, packBvhHeader);
export const packBvhNodes = items => packBatch(items, STRUCT_SIZES.bvhNode, packBvhNode);
export const packTriangles = items => packBatch(items, STRUCT_SIZES.triangle, packTriangle);

// ---------- Dirty range coalescer for minimal queue.writeBuffer patches ----------

export class DirtyRangeTracker {
  constructor(strideBytes) {
    this.strideBytes = strideBytes;
    this.dirty = new Set();
  }

  mark(index) {
    if (!Number.isInteger(index) || index < 0) {
      throw new RangeError(`invalid dirty index: ${index}`);
    }
    this.dirty.add(index);
  }

  get size() {
    return this.dirty.size;
  }

  flush(backingBuffer) {
    if (this.dirty.size === 0) return [];
    const indices = Array.from(this.dirty).sort((a, b) => a - b);
    this.dirty.clear();
    const patches = [];
    let start = indices[0];
    let end = indices[0];
    for (let i = 1; i < indices.length; i++) {
      const idx = indices[i];
      if (idx === end + 1) {
        end = idx;
      } else {
        const offsetBytes = start * this.strideBytes;
        const lengthBytes = (end - start + 1) * this.strideBytes;
        patches.push({
          startIndex: start,
          endIndex: end,
          offsetBytes,
          lengthBytes,
          data: backingBuffer.subarray(offsetBytes, offsetBytes + lengthBytes),
        });
        start = idx;
        end = idx;
      }
    }
    const offsetBytes = start * this.strideBytes;
    const lengthBytes = (end - start + 1) * this.strideBytes;
    patches.push({
      startIndex: start,
      endIndex: end,
      offsetBytes,
      lengthBytes,
      data: backingBuffer.subarray(offsetBytes, offsetBytes + lengthBytes),
    });
    return patches;
  }
}

// ---------- Flat stackless BVH builder (exact skip-link match with common.wgsl) ----------

function makeEmptyBox() {
  return {
    lo: [Infinity, Infinity, Infinity],
    hi: [-Infinity, -Infinity, -Infinity],
  };
}

function expandBox(box, p) {
  if (p[0] < box.lo[0]) box.lo[0] = p[0];
  if (p[1] < box.lo[1]) box.lo[1] = p[1];
  if (p[2] < box.lo[2]) box.lo[2] = p[2];
  if (p[0] > box.hi[0]) box.hi[0] = p[0];
  if (p[1] > box.hi[1]) box.hi[1] = p[1];
  if (p[2] > box.hi[2]) box.hi[2] = p[2];
}

function unionBox(dst, src) {
  expandBox(dst, src.lo);
  expandBox(dst, src.hi);
}

export function computeBoxBounds(items, leafSize = 4, nodeBaseOffset = 0, primBaseOffset = 0) {
  if (items.length === 0) {
    return {
      nodes: [{ lo: [0, 0, 0], hi: [0, 0, 0], first: primBaseOffset, count: 0 }],
      order: [],
      bounds: { lo: [0, 0, 0], hi: [0, 0, 0] },
    };
  }
  const order = items.map((_, i) => i);
  const nodes = [];

  function build(start, end) {
    const idx = nodes.length;
    nodes.push(null);
    const bounds = makeEmptyBox();
    const centroids = makeEmptyBox();
    for (let i = start; i < end; i++) {
      const box = items[order[i]];
      unionBox(bounds, box);
      expandBox(centroids, [
        0.5 * (box.lo[0] + box.hi[0]),
        0.5 * (box.lo[1] + box.hi[1]),
        0.5 * (box.lo[2] + box.hi[2]),
      ]);
    }
    const count = end - start;
    if (count <= leafSize) {
      nodes[idx] = {
        lo: bounds.lo,
        hi: bounds.hi,
        first: primBaseOffset + start,
        count,
      };
      return bounds;
    }
    const extX = centroids.hi[0] - centroids.lo[0];
    const extY = centroids.hi[1] - centroids.lo[1];
    const extZ = centroids.hi[2] - centroids.lo[2];
    const axis = extX >= extY && extX >= extZ ? 0 : (extY >= extZ ? 1 : 2);
    const slice = order.slice(start, end);
    slice.sort((a, b) => {
      const ca = 0.5 * (items[a].lo[axis] + items[a].hi[axis]);
      const cb = 0.5 * (items[b].lo[axis] + items[b].hi[axis]);
      return ca - cb;
    });
    for (let i = 0; i < slice.length; i++) order[start + i] = slice[i];
    const mid = start + (count >> 1);
    build(start, mid);
    build(mid, end);
    nodes[idx] = {
      lo: bounds.lo,
      hi: bounds.hi,
      first: nodeBaseOffset + nodes.length, // skip link for stackless traversal
      count: 0,
    };
    return bounds;
  }

  const rootBounds = build(0, order.length);
  return { nodes, order, bounds: rootBounds };
}

export function computeMeshLocalBounds(vertices) {
  const box = makeEmptyBox();
  for (let i = 0; i < vertices.length; i += 6) {
    expandBox(box, [vertices[i], vertices[i + 1], vertices[i + 2]]);
  }
  if (!Number.isFinite(box.lo[0])) return { lo: [0, 0, 0], hi: [0, 0, 0] };
  return box;
}

export function transformAabb(localBounds, mat4) {
  const box = makeEmptyBox();
  for (let ix = 0; ix < 2; ix++) {
    for (let iy = 0; iy < 2; iy++) {
      for (let iz = 0; iz < 2; iz++) {
        const p = [
          ix ? localBounds.hi[0] : localBounds.lo[0],
          iy ? localBounds.hi[1] : localBounds.lo[1],
          iz ? localBounds.hi[2] : localBounds.lo[2],
        ];
        expandBox(box, transformPoint(mat4, p));
      }
    }
  }
  return box;
}

export function buildSceneBvh(scene) {
  const blasHeaders = [];
  const blasNodes = [];
  const triangles = [];
  const geomLocalBounds = new Map();
  const geomBlasIndex = new Map();

  for (const geom of scene.geometries) {
    const verts = geom.vertices; // interleaved [px,py,pz,nx,ny,nz]
    const indices = geom.indices;
    const triList = [];
    const triBoxes = [];
    for (let i = 0; i < indices.length; i += 3) {
      const i0 = indices[i] * 6;
      const i1 = indices[i + 1] * 6;
      const i2 = indices[i + 2] * 6;
      const a = [verts[i0], verts[i0 + 1], verts[i0 + 2], 0];
      const b = [verts[i1], verts[i1 + 1], verts[i1 + 2], 0];
      const c = [verts[i2], verts[i2 + 1], verts[i2 + 2], 0];
      const na = [verts[i0 + 3], verts[i0 + 4], verts[i0 + 5], 0];
      const nb = [verts[i1 + 3], verts[i1 + 4], verts[i1 + 5], 0];
      const nc = [verts[i2 + 3], verts[i2 + 4], verts[i2 + 5], 0];
      const box = makeEmptyBox();
      expandBox(box, a);
      expandBox(box, b);
      expandBox(box, c);
      triList.push({ a, b, c, na, nb, nc });
      triBoxes.push(box);
    }
    const localNodeOffset = blasNodes.length;
    const primOffset = triangles.length;
    // Placeholder offset 0; shifted by tlas.nodes.length once TLAS size is known.
    const blas = computeBoxBounds(triBoxes, 4, localNodeOffset, primOffset);
    for (const idx of blas.order) triangles.push(triList[idx]);
    for (const node of blas.nodes) blasNodes.push(node);

    const blasIndex = blasHeaders.length;
    geomBlasIndex.set(geom.id, blasIndex);
    geomLocalBounds.set(geom.id, blas.bounds);
    blasHeaders.push({
      bounds_min: blas.bounds.lo,
      bounds_max: blas.bounds.hi,
      node_offset: localNodeOffset,
      node_count: blas.nodes.length,
      prim_offset: primOffset,
      prim_count: triList.length,
      level: 0,
      id: geom.id,
      version: geom.version ?? 1,
    });
  }

  // Assign blas_index and compute world AABBs for TLAS.
  const instBoxes = [];
  for (let i = 0; i < scene.instances.length; i++) {
    const inst = scene.instances[i];
    const blasIndex = geomBlasIndex.get(inst.geometry_id) ?? 0;
    inst.blas_index = blasIndex;
    const localBounds = geomLocalBounds.get(inst.geometry_id) ?? { lo: [-0.5, -0.5, -0.5], hi: [0.5, 0.5, 0.5] };
    const mat = inst.transform ?? mat4FromTrs(inst.translation, inst.rotation, inst.scale);
    instBoxes.push(transformAabb(localBounds, mat));
  }

  const tlas = computeBoxBounds(instBoxes, 2, 0, 0);
  const tlasNodeCount = tlas.nodes.length;

  // Store reordered TLAS leaf instance indices in a compact mapping:
  // If leaf stores index in tlas.order, store orderedInstanceIds or rebuild instances?
  // Keep stable instance slots by building leaf-per-instance OR storing instIndex in a separate node:
  // Simpler & exact: set leaf count=1 and store first = original instance index!
  const tlasNodesFixed = [];
  function emitTlas(start, end) {
    const idx = tlasNodesFixed.length;
    tlasNodesFixed.push(null);
    const bounds = makeEmptyBox();
    const centroids = makeEmptyBox();
    for (let i = start; i < end; i++) {
      const box = instBoxes[tlas.order[i]];
      unionBox(bounds, box);
      expandBox(centroids, [
        0.5 * (box.lo[0] + box.hi[0]),
        0.5 * (box.lo[1] + box.hi[1]),
        0.5 * (box.lo[2] + box.hi[2]),
      ]);
    }
    const count = end - start;
    if (count === 1) {
      tlasNodesFixed[idx] = {
        lo: bounds.lo,
        hi: bounds.hi,
        first: tlas.order[start], // stable original instance slot!
        count: 1,
      };
      return;
    }
    const extX = centroids.hi[0] - centroids.lo[0];
    const extY = centroids.hi[1] - centroids.lo[1];
    const extZ = centroids.hi[2] - centroids.lo[2];
    const axis = extX >= extY && extX >= extZ ? 0 : (extY >= extZ ? 1 : 2);
    const slice = tlas.order.slice(start, end);
    slice.sort((a, b) => {
      const ca = 0.5 * (instBoxes[a].lo[axis] + instBoxes[a].hi[axis]);
      const cb = 0.5 * (instBoxes[b].lo[axis] + instBoxes[b].hi[axis]);
      return ca - cb;
    });
    for (let i = 0; i < slice.length; i++) tlas.order[start + i] = slice[i];
    const mid = start + (count >> 1);
    emitTlas(start, mid);
    emitTlas(mid, end);
    tlasNodesFixed[idx] = {
      lo: bounds.lo,
      hi: bounds.hi,
      first: tlasNodesFixed.length,
      count: 0,
    };
  }

  let finalTlasNodes;
  if (scene.instances.length > 0) {
    emitTlas(0, scene.instances.length);
    finalTlasNodes = tlasNodesFixed;
  } else {
    finalTlasNodes = [{ lo: [0, 0, 0], hi: [0, 0, 0], first: 0, count: 0 }];
  }

  const shiftedTlasCount = finalTlasNodes.length;
  for (const hdr of blasHeaders) hdr.node_offset += shiftedTlasCount;
  const shiftedBlasNodes = blasNodes.map(node => ({
    lo: node.lo,
    hi: node.hi,
    first: node.count === 0 ? node.first + shiftedTlasCount : node.first,
    count: node.count,
  }));

  const combinedNodes = finalTlasNodes.concat(shiftedBlasNodes);
  return {
    tlasNodeCount: shiftedTlasCount,
    tlasBounds: finalTlasNodes[0] ? { lo: finalTlasNodes[0].lo, hi: finalTlasNodes[0].hi } : { lo: [0, 0, 0], hi: [0, 0, 0] },
    blasHeaders,
    bvhNodes: combinedNodes,
    triangles,
    geomLocalBounds,
    geomBlasIndex,
  };
}

// ---------- Synthetic instanced PBR benchmark scene ----------

export function createCubeGeometry(id = 1, half = 0.42) {
  const faces = [
    // +Z
    { n: [0, 0, 1], v: [[-half, -half, half], [half, -half, half], [half, half, half], [-half, half, half]] },
    // -Z
    { n: [0, 0, -1], v: [[half, -half, -half], [-half, -half, -half], [-half, half, -half], [half, half, -half]] },
    // +X
    { n: [1, 0, 0], v: [[half, -half, half], [half, -half, -half], [half, half, -half], [half, half, half]] },
    // -X
    { n: [-1, 0, 0], v: [[-half, -half, -half], [-half, -half, half], [-half, half, half], [-half, half, -half]] },
    // +Y
    { n: [0, 1, 0], v: [[-half, half, half], [half, half, half], [half, half, -half], [-half, half, -half]] },
    // -Y
    { n: [0, -1, 0], v: [[-half, -half, -half], [half, -half, -half], [half, -half, half], [-half, -half, half]] },
  ];
  const vertices = [];
  const indices = [];
  let base = 0;
  for (const f of faces) {
    for (const p of f.v) {
      vertices.push(p[0], p[1], p[2], f.n[0], f.n[1], f.n[2]);
    }
    indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
    base += 4;
  }
  return { id, name: 'unit_cube', vertices, indices, version: 1 };
}

export function createSphereGeometry(id = 2, radius = 0.48, segU = 20, segV = 12) {
  const vertices = [];
  const indices = [];
  for (let v = 0; v <= segV; v++) {
    const phi = (v / segV) * Math.PI;
    const sinP = Math.sin(phi);
    const cosP = Math.cos(phi);
    for (let u = 0; u <= segU; u++) {
      const theta = (u / segU) * Math.PI * 2;
      const nx = sinP * Math.cos(theta);
      const ny = cosP;
      const nz = sinP * Math.sin(theta);
      vertices.push(nx * radius, ny * radius, nz * radius, nx, ny, nz);
    }
  }
  const stride = segU + 1;
  for (let v = 0; v < segV; v++) {
    for (let u = 0; u < segU; u++) {
      const a = v * stride + u;
      const b = a + 1;
      const c = a + stride;
      const d = c + 1;
      indices.push(a, c, b, b, c, d);
    }
  }
  return { id, name: 'uv_sphere', vertices, indices, version: 1 };
}

export function buildSyntheticScene({
  gridX = 6,
  gridZ = 6,
  spacing = 1.45,
  width = 512,
  height = 512,
  sphereSegments = [18, 10],
} = {}) {
  const geometries = [
    createSphereGeometry(1, 0.48, sphereSegments[0], sphereSegments[1]),
    createCubeGeometry(2, 0.40),
  ];

  const materials = [
    {
      id: 1,
      name: 'lacquer_crimson',
      base_color: [0.78, 0.14, 0.12],
      base_weight: 1.0,
      metalness: 0.0,
      specular_roughness: 0.28,
      specular_ior: 1.5,
      coat_weight: 0.9,
      coat_roughness: 0.06,
      coat_ior: 1.55,
      coat_color: [1.0, 0.98, 0.96],
      normal_scale: 1.0,
    },
    {
      id: 2,
      name: 'brushed_brass',
      base_color: [0.88, 0.68, 0.30],
      base_weight: 1.0,
      metalness: 1.0,
      specular_roughness: 0.22,
      specular_ior: 1.5,
      specular_anisotropy: 0.45,
      normal_scale: 1.0,
    },
    {
      id: 3,
      name: 'velvet_slate',
      base_color: [0.16, 0.22, 0.32],
      base_weight: 1.0,
      metalness: 0.0,
      specular_roughness: 0.72,
      sheen_weight: 0.8,
      sheen_roughness: 0.35,
      sheen_color: [0.75, 0.82, 0.98],
      normal_scale: 1.0,
    },
    {
      id: 4,
      name: 'studio_ceramic',
      base_color: [0.86, 0.84, 0.80],
      base_weight: 1.0,
      metalness: 0.0,
      specular_roughness: 0.18,
      coat_weight: 0.5,
      coat_roughness: 0.08,
      normal_scale: 1.0,
    },
    {
      id: 5,
      name: 'soft_beacon',
      base_color: [0.95, 0.92, 0.85],
      base_weight: 1.0,
      metalness: 0.0,
      specular_roughness: 0.4,
      emission_color: [1.0, 0.88, 0.68],
      emission_luminance: 3.5,
      normal_scale: 1.0,
    },
  ];

  const instances = [];
  let nextId = 1;
  const cx = (gridX - 1) * 0.5;
  const cz = (gridZ - 1) * 0.5;
  for (let z = 0; z < gridZ; z++) {
    for (let x = 0; x < gridX; x++) {
      const idx = z * gridX + x;
      const px = (x - cx) * spacing;
      const pz = (z - cz) * spacing;
      const py = 0.5 + 0.18 * Math.sin(x * 0.9 + z * 0.7);
      const geomId = (idx % 3 === 0) ? 2 : 1;
      const matSlot = (idx === 0) ? 4 : (idx % 4);
      const yaw = (idx * 0.37) % (Math.PI * 2);
      const halfYaw = yaw * 0.5;
      const transform = mat4FromTrs([px, py, pz], [0, Math.sin(halfYaw), 0, Math.cos(halfYaw)], [1, 1, 1]);
      instances.push({
        id: nextId++,
        geometry_id: geomId,
        material_id: matSlot, // 0-based slot in materials buffer
        ray_mask: 0xFFFFFFFF,
        visible: true,
        skeleton_id: 0,
        blas_index: geomId - 1,
        transform,
      });
    }
  }

  const lights = [
    {
      id: 1,
      name: 'key_area',
      type: LightType.AreaRect,
      position: [-4.5, 6.5, 5.0],
      direction: [0.45, -0.75, -0.48],
      up: [0, 1, 0],
      size: [3.2, 2.4],
      radiance: [1.0, 0.95, 0.88],
      gain: 42.0,
      flags: LightFlags.Default,
    },
    {
      id: 2,
      name: 'rim_point',
      type: LightType.Point,
      position: [5.5, 4.0, -5.0],
      direction: [-0.5, -0.5, 0.5],
      up: [0, 1, 0],
      size: [0.2, 0.2],
      radiance: [0.65, 0.82, 1.0],
      gain: 30.0,
      flags: LightFlags.Default,
    },
    {
      id: 3,
      name: 'sun_dir',
      type: LightType.Directional,
      position: [0, 10, 0],
      direction: [0.35, -0.85, 0.38],
      up: [0, 1, 0],
      size: [1, 1],
      radiance: [1.0, 0.98, 0.92],
      gain: 1.6,
      flags: LightFlags.Default,
    },
  ];

  const dist = Math.max(gridX, gridZ) * spacing * 1.15;
  const camera = {
    id: 1,
    eye: [dist * 0.62, dist * 0.48, dist * 0.78],
    target: [0, 0.45, 0],
    up: [0, 1, 0],
    fov_deg: 42,
    focal_mm: 0,
    f_stop: 0,
    focus_mm: 0,
    shutter_open: 0,
    shutter_close: 0,
  };

  const film = {
    width,
    height,
    target_spp: 16,
    exposure_ev: 0.0,
    max_sample_luminance: 0.0,
    adaptive_threshold: 0.0,
    min_adaptive_spp: 8,
    aovs: AOV.BEAUTY | AOV.INSTANCE_ID,
    denoise: false,
  };

  return { geometries, materials, instances, lights, camera, film };
}

// ---------- CPU scene mirror with dirty-range tracking ----------

export class SceneMirror {
  constructor() {
    this.geometries = [];
    this.materials = [];
    this.instances = [];
    this.lights = [];
    this.camera = { eye: [0, 1, 5], target: [0, 0, 0], up: [0, 1, 0], fov_deg: 45 };
    this.film = { width: 512, height: 512, target_spp: 16, exposure_ev: 0, max_sample_luminance: 0 };
    this.materialBytes = new Uint8Array(0);
    this.instanceBytes = new Uint8Array(0);
    this.lightBytes = new Uint8Array(0);
    this.materialDirty = new DirtyRangeTracker(STRUCT_SIZES.material);
    this.instanceDirty = new DirtyRangeTracker(STRUCT_SIZES.instance);
    this.lightDirty = new DirtyRangeTracker(STRUCT_SIZES.light);
    this.bvh = null;
    this.bvhNodeBytes = new Uint8Array(0);
    this.blasHeaderBytes = new Uint8Array(0);
    this.triangleBytes = new Uint8Array(0);
    this.materialIndexById = new Map();
    this.instanceIndexById = new Map();
    this.version = 0;
  }

  load(scene) {
    this.geometries = scene.geometries ?? [];
    this.materials = (scene.materials ?? []).map(m => ({ ...m }));
    this.instances = (scene.instances ?? []).map(inst => ({ ...inst }));
    this.lights = (scene.lights ?? []).map(l => ({ ...l }));
    this.camera = { ...this.camera, ...(scene.camera ?? {}) };
    this.film = { ...this.film, ...(scene.film ?? {}) };

    this.materialIndexById.clear();
    this.materials.forEach((m, i) => {
      if (m.id !== undefined) this.materialIndexById.set(m.id, i);
    });
    this.instanceIndexById.clear();
    this.instances.forEach((inst, i) => {
      if (inst.id !== undefined) this.instanceIndexById.set(inst.id, i);
    });

    this.bvh = buildSceneBvh(this);
    this.materialBytes = packMaterials(this.materials);
    this.instanceBytes = packInstances(this.instances);
    this.lightBytes = packLights(this.lights);
    this.bvhNodeBytes = packBvhNodes(this.bvh.bvhNodes);
    this.blasHeaderBytes = packBvhHeaders(this.bvh.blasHeaders);
    this.triangleBytes = packTriangles(this.bvh.triangles);
    this.materialDirty = new DirtyRangeTracker(STRUCT_SIZES.material);
    this.instanceDirty = new DirtyRangeTracker(STRUCT_SIZES.instance);
    this.lightDirty = new DirtyRangeTracker(STRUCT_SIZES.light);
    this.version += 1;
    return this;
  }

  patchInstance(patch) {
    const slot = patch.index !== undefined
      ? patch.index
      : this.instanceIndexById.get(patch.id ?? patch.instance_id);
    if (slot === undefined || slot < 0 || slot >= this.instances.length) {
      throw new RangeError(`unknown instance: ${patch.id ?? patch.index}`);
    }
    const prev = this.instances[slot];
    const next = {
      ...prev,
      ...patch,
      prev_transform: prev.transform ?? prev.prev_transform,
    };
    if (patch.translation || patch.rotation || patch.scale) {
      next.transform = mat4FromTrs(
        patch.translation ?? [0, 0, 0],
        patch.rotation ?? [0, 0, 0, 1],
        patch.scale ?? [1, 1, 1],
      );
      next.inv_transform = undefined;
      next.normal_matrix = undefined;
    } else if (patch.transform) {
      next.inv_transform = undefined;
      next.normal_matrix = undefined;
    }
    next.blas_index = this.bvh?.geomBlasIndex.get(next.geometry_id) ?? prev.blas_index ?? 0;
    this.instances[slot] = next;
    packInstance(next, this.instanceBytes, slot * STRUCT_SIZES.instance);
    this.instanceDirty.mark(slot);
    this.version += 1;
    return { slot, dirtyBvh: Boolean(patch.transform || patch.translation || patch.rotation || patch.scale) };
  }

  patchMaterial(patch) {
    const slot = patch.index !== undefined
      ? patch.index
      : this.materialIndexById.get(patch.id ?? patch.material_id);
    if (slot === undefined || slot < 0 || slot >= this.materials.length) {
      throw new RangeError(`unknown material: ${patch.id ?? patch.index}`);
    }
    const next = { ...this.materials[slot], ...patch };
    this.materials[slot] = next;
    packMaterial(next, this.materialBytes, slot * STRUCT_SIZES.material);
    this.materialDirty.mark(slot);
    this.version += 1;
    return { slot };
  }

  setCamera(cam) {
    this.camera = {
      ...this.camera,
      prev_eye: this.camera.eye,
      prev_target: this.camera.target,
      prev_up: this.camera.up,
      ...cam,
    };
    this.version += 1;
  }

  refitTlasOnly() {
    if (!this.bvh) return { offsetBytes: 0, data: new Uint8Array(0) };
    const geomLocalBounds = this.bvh.geomLocalBounds;
    const instBoxes = this.instances.map(inst => {
      const localBounds = geomLocalBounds.get(inst.geometry_id) ?? { lo: [-0.5, -0.5, -0.5], hi: [0.5, 0.5, 0.5] };
      const mat = inst.transform ?? mat4FromTrs(inst.translation, inst.rotation, inst.scale);
      return transformAabb(localBounds, mat);
    });
    const order = this.instances.map((_, i) => i);
    const nodes = [];
    function emit(start, end) {
      const idx = nodes.length;
      nodes.push(null);
      const bounds = makeEmptyBox();
      const centroids = makeEmptyBox();
      for (let i = start; i < end; i++) {
        const box = instBoxes[order[i]];
        unionBox(bounds, box);
        expandBox(centroids, [
          0.5 * (box.lo[0] + box.hi[0]),
          0.5 * (box.lo[1] + box.hi[1]),
          0.5 * (box.lo[2] + box.hi[2]),
        ]);
      }
      const count = end - start;
      if (count === 1) {
        nodes[idx] = { lo: bounds.lo, hi: bounds.hi, first: order[start], count: 1 };
        return;
      }
      const extX = centroids.hi[0] - centroids.lo[0];
      const extY = centroids.hi[1] - centroids.lo[1];
      const extZ = centroids.hi[2] - centroids.lo[2];
      const axis = extX >= extY && extX >= extZ ? 0 : (extY >= extZ ? 1 : 2);
      const slice = order.slice(start, end).sort((a, b) =>
        (instBoxes[a].lo[axis] + instBoxes[a].hi[axis]) - (instBoxes[b].lo[axis] + instBoxes[b].hi[axis]));
      for (let i = 0; i < slice.length; i++) order[start + i] = slice[i];
      const mid = start + (count >> 1);
      emit(start, mid);
      emit(mid, end);
      nodes[idx] = { lo: bounds.lo, hi: bounds.hi, first: nodes.length, count: 0 };
    }
    if (this.instances.length > 0) emit(0, this.instances.length);
    else nodes.push({ lo: [0, 0, 0], hi: [0, 0, 0], first: 0, count: 0 });
    const tlasBytes = packBvhNodes(nodes);
    this.bvhNodeBytes.set(tlasBytes, 0);
    return { offsetBytes: 0, data: tlasBytes };
  }

  ingestWireStream(buffer) {
    const frames = readWireStream(buffer);
    const applied = [];
    for (const frame of frames) {
      const op = frame.header.opcode;
      if (op === Opcode.MATERIAL_BATCH) {
        if (frame.payload.byteLength % STRUCT_SIZES.material !== 0) {
          throw new WireError('MATERIAL_BATCH payload not aligned to 208 bytes');
        }
        const count = frame.payload.byteLength / STRUCT_SIZES.material;
        const startSlot = frame.header.resource_id;
        if (startSlot + count > this.materials.length) {
          const next = new Uint8Array((startSlot + count) * STRUCT_SIZES.material);
          next.set(this.materialBytes);
          this.materialBytes = next;
          while (this.materials.length < startSlot + count) this.materials.push({});
        }
        this.materialBytes.set(frame.payload, startSlot * STRUCT_SIZES.material);
        for (let i = 0; i < count; i++) this.materialDirty.mark(startSlot + i);
        applied.push({ opcode: op, count, startSlot });
      } else if (op === Opcode.INSTANCE_BATCH) {
        if (frame.payload.byteLength % STRUCT_SIZES.instance !== 0) {
          throw new WireError('INSTANCE_BATCH payload not aligned to 288 bytes');
        }
        const count = frame.payload.byteLength / STRUCT_SIZES.instance;
        const startSlot = frame.header.resource_id;
        if (startSlot + count > this.instances.length) {
          const next = new Uint8Array((startSlot + count) * STRUCT_SIZES.instance);
          next.set(this.instanceBytes);
          this.instanceBytes = next;
          while (this.instances.length < startSlot + count) this.instances.push({});
        }
        this.instanceBytes.set(frame.payload, startSlot * STRUCT_SIZES.instance);
        for (let i = 0; i < count; i++) this.instanceDirty.mark(startSlot + i);
        applied.push({ opcode: op, count, startSlot });
      } else if (op === Opcode.LIGHT_BATCH) {
        if (frame.payload.byteLength % STRUCT_SIZES.light !== 0) {
          throw new WireError('LIGHT_BATCH payload not aligned to 80 bytes');
        }
        const count = frame.payload.byteLength / STRUCT_SIZES.light;
        const startSlot = frame.header.resource_id;
        if (startSlot + count > this.lights.length) {
          const next = new Uint8Array((startSlot + count) * STRUCT_SIZES.light);
          next.set(this.lightBytes);
          this.lightBytes = next;
          while (this.lights.length < startSlot + count) this.lights.push({});
        }
        this.lightBytes.set(frame.payload, startSlot * STRUCT_SIZES.light);
        for (let i = 0; i < count; i++) this.lightDirty.mark(startSlot + i);
        applied.push({ opcode: op, count, startSlot });
      } else if (op === Opcode.CAMERA_STATE) {
        if (frame.payload.byteLength !== STRUCT_SIZES.camera) {
          throw new WireError('CAMERA_STATE payload must be 112 bytes');
        }
        const dv = new DataView(frame.payload.buffer, frame.payload.byteOffset, 112);
        this.setCamera({
          eye: [dv.getFloat32(0, true), dv.getFloat32(4, true), dv.getFloat32(8, true)],
          fov_deg: dv.getFloat32(12, true),
          target: [dv.getFloat32(16, true), dv.getFloat32(20, true), dv.getFloat32(24, true)],
          focal_mm: dv.getFloat32(28, true),
          up: [dv.getFloat32(32, true), dv.getFloat32(36, true), dv.getFloat32(40, true)],
          f_stop: dv.getFloat32(44, true),
        });
        applied.push({ opcode: op, count: 1, startSlot: 0 });
      } else if (op === Opcode.SCENE_SYNC) {
        const sync = decodeSceneSync(frame.payload);
        this.version = Number(sync.version);
        applied.push({ opcode: op, version: sync.version.toString(), dirtyMask: sync.dirtyMask });
      } else {
        applied.push({ opcode: op, bytes: frame.payload.byteLength });
      }
    }
    return applied;
  }

  stats() {
    let uniqueTriangles = 0;
    for (const g of this.geometries) uniqueTriangles += g.indices.length / 3;
    const geomTriCount = new Map(this.geometries.map(g => [g.id, g.indices.length / 3]));
    let instancedTriangles = 0;
    for (const inst of this.instances) instancedTriangles += geomTriCount.get(inst.geometry_id) ?? 0;
    return {
      geometry_count: this.geometries.length,
      instance_count: this.instances.length,
      material_count: this.materials.length,
      light_count: this.lights.length,
      triangle_count_unique: uniqueTriangles,
      triangle_count_instanced: instancedTriangles,
      bvh_node_count: this.bvh?.bvhNodes.length ?? 0,
      tlas_node_count: this.bvh?.tlasNodeCount ?? 0,
      instance_buffer_bytes: this.instanceBytes.byteLength,
      material_buffer_bytes: this.materialBytes.byteLength,
      light_buffer_bytes: this.lightBytes.byteLength,
    };
  }
}

// ---------- Minimal pure-Node PNG encoder (zero external dependencies) ----------

function pngChunk(type, data) {
  const typeBytes = Buffer.from(type, 'ascii');
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const crcInput = Buffer.concat([typeBytes, data]);
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(crcInput), 0);
  return Buffer.concat([len, crcInput, crcBuf]);
}

export function encodePng(width, height, rgba) {
  const signature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const stride = width * 4;
  const raw = Buffer.alloc((stride + 1) * height);
  for (let y = 0; y < height; y++) {
    const rowStart = y * (stride + 1);
    raw[rowStart] = 0; // filter: None
    const srcStart = y * stride;
    raw.set(rgba.subarray(srcStart, srcStart + stride), rowStart + 1);
  }
  const compressed = deflateSync(raw, { level: 6 });
  return Buffer.concat([
    signature,
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', compressed),
    pngChunk('IEND', Buffer.alloc(0)),
  ]);
}
