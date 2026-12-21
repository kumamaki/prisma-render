// Small vector, quaternion and camera helpers shared by both renderers and the gizmo.
// Conventions match studio/model.py and runtime/webgpu/pbr_raster.wgsl:
// quaternions are [x, y, z, w], world up is +Y, fov is vertical in degrees.

export const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scale = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const len = a => Math.hypot(a[0], a[1], a[2]);
export const norm = a => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
export const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

export function qmul(a, b) {
  const [ax, ay, az, aw] = a, [bx, by, bz, bw] = b;
  return [
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
    aw * bw - ax * bx - ay * by - az * bz,
  ];
}
export const qconj = q => [-q[0], -q[1], -q[2], q[3]];
export function qrot(q, v) {
  return qmul(qmul(q, [v[0], v[1], v[2], 0]), qconj(q)).slice(0, 3);
}

// Column-major 4x4 from translation, quaternion and per-axis scale.
export function trs(t, q, s) {
  const [x, y, z, w] = q;
  const xx = x * x, yy = y * y, zz = z * z, xy = x * y, xz = x * z, yz = y * z, wx = w * x, wy = w * y, wz = w * z;
  const [sx, sy, sz] = s;
  return new Float32Array([
    (1 - 2 * (yy + zz)) * sx, 2 * (xy + wz) * sx, 2 * (xz - wy) * sx, 0,
    2 * (xy - wz) * sy, (1 - 2 * (xx + zz)) * sy, 2 * (yz + wx) * sy, 0,
    2 * (xz + wy) * sz, 2 * (yz - wx) * sz, (1 - 2 * (xx + yy)) * sz, 0,
    t[0], t[1], t[2], 1,
  ]);
}

export function basis(eye, target) {
  const fwd = norm(sub(target, eye));
  let right = cross(fwd, [0, 1, 0]);
  if (len(right) < 1e-6) right = [1, 0, 0];
  right = norm(right);
  const up = cross(right, fwd);
  return { fwd, right, up };
}

// Orbit camera in scene millimetres.
export class OrbitCamera {
  constructor() {
    this.target = [0, 0, 0];
    this.yaw = 0.6;
    this.pitch = 0.5;
    this.dist = 300;
    this.fov = 30;
    this.minDist = 1;
    this.maxDist = 10000;
  }
  setFromEyeTarget(eye, target, fov) {
    const d = sub(eye, target);
    this.target = target.slice();
    this.dist = len(d) || 1;
    this.yaw = Math.atan2(d[0], d[2]);
    this.pitch = Math.asin(clamp(d[1] / this.dist, -1, 1));
    this.pitch = clamp(this.pitch, -1.45, 1.45);
    this.fov = fov;
  }
  get eye() {
    const cp = Math.cos(this.pitch);
    return [
      this.target[0] + this.dist * cp * Math.sin(this.yaw),
      this.target[1] + this.dist * Math.sin(this.pitch),
      this.target[2] + this.dist * cp * Math.cos(this.yaw),
    ];
  }
  orbit(dx, dy) {
    this.yaw -= dx * 0.008;
    this.pitch = clamp(this.pitch + dy * 0.008, -1.45, 1.45);
  }
  pan(dx, dy, viewH) {
    const { right, up } = basis(this.eye, this.target);
    const k = (2 * this.dist * Math.tan((this.fov * Math.PI) / 360)) / Math.max(1, viewH);
    this.target = add(this.target, add(scale(right, -dx * k), scale(up, dy * k)));
  }
  zoom(factor) {
    this.dist = clamp(this.dist * factor, this.minDist, this.maxDist);
  }
  snapshot(aspect) {
    return { eye: this.eye, target: this.target.slice(), fov: this.fov, aspect };
  }
}

// Projects a world point to CSS pixels. Same projection as pbr_raster.wgsl.
export function makeProjector(cam, width, height) {
  const eye = cam.eye, { fwd, right, up } = basis(eye, cam.target);
  const f = 1 / Math.tan((clamp(cam.fov, 5, 150) * Math.PI) / 360);
  const aspect = width / Math.max(1, height);
  return p => {
    const r = sub(p, eye);
    const vz = dot(r, fwd);
    if (vz <= 1e-6) return null;
    const x = ((f / aspect) * dot(r, right)) / vz;
    const y = (f * dot(r, up)) / vz;
    return [(x * 0.5 + 0.5) * width, (1 - (y * 0.5 + 0.5)) * height, vz];
  };
}

// View and projection matrices for WebGL (column-major, right-handed, -Z forward).
export function viewMatrix(eye, target) {
  const { fwd, right, up } = basis(eye, target);
  return new Float32Array([
    right[0], up[0], -fwd[0], 0,
    right[1], up[1], -fwd[1], 0,
    right[2], up[2], -fwd[2], 0,
    -dot(right, eye), -dot(up, eye), dot(fwd, eye), 1,
  ]);
}
export function perspective(fovDeg, aspect, near, far) {
  const f = 1 / Math.tan((fovDeg * Math.PI) / 360);
  const nf = 1 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) * nf, -1,
    0, 0, 2 * far * near * nf, 0,
  ]);
}

export function unionBoxes(boxes) {
  if (!boxes.length) return null;
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const b of boxes) for (let i = 0; i < 3; i++) { lo[i] = Math.min(lo[i], b[i]); hi[i] = Math.max(hi[i], b[i + 3]); }
  return [...lo, ...hi];
}

export const b64ToBytes = b64 => {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
};

export const hexToRgb = hex => {
  const n = parseInt(hex.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
};
const toSrgb = c => (c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1 / 2.4) - 0.055);
const toLinear = c => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4));
// Studio colours are linear; colour pickers are sRGB.
export const linearToHex = rgb => '#' + rgb.map(c => Math.round(clamp(toSrgb(clamp(c, 0, 1)), 0, 1) * 255).toString(16).padStart(2, '0')).join('');
export const hexToLinear = hex => hexToRgb(hex).map(toLinear);
