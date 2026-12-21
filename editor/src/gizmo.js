// Screen-space transform gizmo drawn on the 2D overlay. Hit testing and drag
// maths live here; the app turns drags into /api/edit calls.
import { add, scale, sub, dot, norm, basis } from './math.js';

export const AXES = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const COLORS = ['#ff5d63', '#74d674', '#5aa2ff'];
const HOT = '#ffd166';
const HANDLE_PX = 84;

function distToSeg(p, a, b) {
  const ab = [b[0] - a[0], b[1] - a[1]];
  const l2 = ab[0] * ab[0] + ab[1] * ab[1] || 1;
  const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / l2));
  return Math.hypot(p[0] - (a[0] + ab[0] * t), p[1] - (a[1] + ab[1] * t));
}

export class Gizmo {
  constructor() {
    this.mode = 'translate';
    this.handles = [];
    this.hover = null;
    this.active = null;
  }

  // Millimetres per CSS pixel at the pivot depth.
  static mmPerPx(cam, pivot, viewH) {
    const { fwd } = basis(cam.eye, cam.target);
    const depth = Math.max(1e-3, dot(sub(pivot, cam.eye), fwd));
    return (2 * depth * Math.tan((cam.fov * Math.PI) / 360)) / Math.max(1, viewH);
  }

  layout(project, cam, pivot, viewH) {
    this.handles = [];
    const c = project(pivot);
    if (!c) return;
    const L = HANDLE_PX * Gizmo.mmPerPx(cam, pivot, viewH);
    this.center = c;
    this.pivot = pivot;
    this.length = L;
    if (this.mode === 'rotate') {
      AXES.forEach((axis, i) => {
        const u = AXES[(i + 1) % 3], v = AXES[(i + 2) % 3];
        const pts = [];
        for (let k = 0; k <= 64; k++) {
          const a = (k / 64) * Math.PI * 2;
          const p = project(add(pivot, add(scale(u, Math.cos(a) * L * 0.9), scale(v, Math.sin(a) * L * 0.9))));
          if (p) pts.push(p);
        }
        this.handles.push({ id: 'r' + i, axis: i, kind: 'ring', pts });
      });
    } else {
      AXES.forEach((axis, i) => {
        const tip = project(add(pivot, scale(axis, L)));
        if (!tip) return;
        this.handles.push({ id: (this.mode === 'scale' ? 's' : 't') + i, axis: i, kind: 'arrow', a: c, b: tip });
      });
      if (this.mode === 'scale') this.handles.push({ id: 'su', axis: -1, kind: 'center', a: c });
    }
  }

  hit(x, y) {
    let best = null, bestD = 10;
    for (const h of this.handles) {
      let d = Infinity;
      if (h.kind === 'arrow') d = distToSeg([x, y], h.a, h.b) - (Math.hypot(x - h.b[0], y - h.b[1]) < 12 ? 4 : 0);
      else if (h.kind === 'center') d = Math.max(Math.abs(x - h.a[0]), Math.abs(y - h.a[1])) - 4;
      else for (let k = 1; k < h.pts.length; k++) d = Math.min(d, distToSeg([x, y], h.pts[k - 1], h.pts[k]));
      if (d < bestD) { bestD = d; best = h; }
    }
    return best;
  }

  draw(ctx) {
    if (!this.center) return;
    const hotId = (this.active || this.hover)?.id;
    ctx.save();
    ctx.lineCap = 'round';
    for (const h of this.handles) {
      const col = h.id === hotId ? HOT : (h.axis >= 0 ? COLORS[h.axis] : '#e8ebf0');
      ctx.strokeStyle = col;
      ctx.fillStyle = col;
      if (h.kind === 'ring') {
        ctx.lineWidth = h.id === hotId ? 3.5 : 2.25;
        ctx.beginPath();
        h.pts.forEach((p, k) => (k ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
        ctx.stroke();
      } else if (h.kind === 'arrow') {
        ctx.lineWidth = h.id === hotId ? 3.5 : 2.5;
        ctx.beginPath();
        ctx.moveTo(h.a[0], h.a[1]);
        ctx.lineTo(h.b[0], h.b[1]);
        ctx.stroke();
        const dx = h.b[0] - h.a[0], dy = h.b[1] - h.a[1];
        const l = Math.hypot(dx, dy) || 1, ux = dx / l, uy = dy / l;
        if (h.id[0] === 's') {
          ctx.fillRect(h.b[0] - 5, h.b[1] - 5, 10, 10);
        } else {
          ctx.beginPath();
          ctx.moveTo(h.b[0] + ux * 12, h.b[1] + uy * 12);
          ctx.lineTo(h.b[0] - uy * 6, h.b[1] + ux * 6);
          ctx.lineTo(h.b[0] + uy * 6, h.b[1] - ux * 6);
          ctx.closePath();
          ctx.fill();
        }
      } else if (h.kind === 'center') {
        ctx.lineWidth = 2;
        ctx.strokeRect(h.a[0] - 7, h.a[1] - 7, 14, 14);
      }
    }
    ctx.fillStyle = '#e8ebf0';
    ctx.beginPath();
    ctx.arc(this.center[0], this.center[1], 3, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  // Drag maths. Returns { worldDelta } for translate, { axis, degrees } for rotate,
  // { factors } for scale, all relative to the drag start.
  dragUpdate(project, cam, start, now) {
    const h = this.active;
    if (!h) return null;
    const c = this.center;
    if (h.kind === 'ring') {
      const a0 = Math.atan2(start[1] - c[1], start[0] - c[0]);
      const a1 = Math.atan2(now[1] - c[1], now[0] - c[0]);
      let d = a1 - a0;
      while (d > Math.PI) d -= 2 * Math.PI;
      while (d < -Math.PI) d += 2 * Math.PI;
      this.accum = (this.accum ?? 0);
      const facing = dot(AXES[h.axis], sub(cam.eye, this.pivot)) >= 0 ? 1 : -1;
      return { axis: h.axis, degrees: Math.round(-d * facing * (180 / Math.PI) * 10) / 10 };
    }
    if (h.kind === 'center') {
      const k = Math.max(0.05, 1 + ((now[0] - start[0]) - (now[1] - start[1])) / 160);
      return { factors: [k, k, k] };
    }
    const tip = project(add(this.pivot, scale(AXES[h.axis], this.length)));
    const sx = tip[0] - c[0], sy = tip[1] - c[1];
    const pxLen = Math.hypot(sx, sy) || 1;
    const along = ((now[0] - start[0]) * sx + (now[1] - start[1]) * sy) / pxLen;
    if (h.kind === 'arrow' && h.id[0] === 's') {
      const f = [1, 1, 1];
      f[h.axis] = Math.max(0.05, 1 + along / 120);
      return { factors: f };
    }
    const mm = (along / pxLen) * this.length;
    return { worldDelta: scale(AXES[h.axis], mm) };
  }
}

export function drawBox(ctx, project, box, color, width = 1.5) {
  const [x0, y0, z0, x1, y1, z1] = box;
  const c = [
    [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
    [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
  ].map(project);
  if (c.some(p => !p)) return;
  const e = [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]];
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  for (const [a, b] of e) { ctx.moveTo(c[a][0], c[a][1]); ctx.lineTo(c[b][0], c[b][1]); }
  ctx.stroke();
  ctx.restore();
}

export function drawTriad(ctx, cam, x, y) {
  const { right, up, fwd } = basis(cam.eye, cam.target);
  const items = AXES.map((a, i) => ({ i, sx: dot(a, right), sy: -dot(a, up), z: dot(a, fwd) })).sort((p, q) => q.z - p.z);
  ctx.save();
  ctx.font = '700 10px ui-monospace, Menlo, monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = 'rgba(11,13,16,.7)';
  ctx.beginPath();
  ctx.arc(x, y, 30, 0, Math.PI * 2);
  ctx.fill();
  for (const it of items) {
    const ex = x + it.sx * 22, ey = y + it.sy * 22;
    ctx.strokeStyle = COLORS[it.i];
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(ex, ey);
    ctx.stroke();
    ctx.fillStyle = COLORS[it.i];
    ctx.beginPath();
    ctx.arc(ex, ey, 6.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#0b0d10';
    ctx.fillText('XYZ'[it.i], ex, ey + 0.5);
  }
  ctx.restore();
}

export { norm };
