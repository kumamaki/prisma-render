// Prisma Studio editor controller: state sync with the live worker, viewport,
// picking, gizmos, scene tree, OpenPBR inspector and timeline.
import { api, ApiError } from './src/api.js';
import { OrbitCamera, makeProjector, unionBoxes, b64ToBytes, qconj, qrot, add, sub, len, linearToHex, hexToLinear, clamp } from './src/math.js';
import { Gizmo, drawBox, drawTriad } from './src/gizmo.js';
import { GlRenderer } from './src/gl.js';
import { probeWebGPU, GpuRenderer } from './src/gpu.js';

const $ = sel => document.querySelector(sel);
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === 'class') n.className = v;
    else if (k === 'text') n.textContent = v;
    else if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v === true ? '' : v);
  }
  for (const kid of kids.flat()) if (kid !== null && kid !== undefined && kid !== false) n.append(kid);
  return n;
};
const fmt = (x, d = 2) => (x === null || x === undefined ? '-' : Number(x).toFixed(d));

const PBR_LABELS = {
  base_color: 'Base color',
  metalness: 'Metalness',
  specular_roughness: 'Specular roughness',
  specular_ior: 'Specular IOR',
  coat_weight: 'Coat weight',
  coat_roughness: 'Coat roughness',
  sheen_weight: 'Sheen weight',
  thin_film_weight: 'Thin film weight',
  thin_film_thickness_nm: 'Thin film thickness (nm)',
  transmission_weight: 'Transmission weight',
  subsurface_weight: 'Subsurface weight',
  emission_luminance: 'Emission luminance',
};
const PBR_ORDER = Object.keys(PBR_LABELS);
const PBR_STEP = { specular_ior: 0.001, thin_film_thickness_nm: 1, emission_luminance: 0.1 };

const S = {
  state: null,
  meshes: new Map(),
  selected: null,       // part key
  selectedObject: null, // object name from the last pick
  hidden: new Set(),
  expanded: new Set(),
  mode: 'fast',
  backend: { kind: 'none', label: 'detecting' },
  cam: new OrbitCamera(),
  gizmo: new Gizmo(),
  gl: null,
  gpu: null,
  dirty: true,
  frameUrl: null,
  frameVersion: -1,
  playing: false,
  dragging: null,
  inspectorKey: null,
  previewTimer: 0,
  previewSeq: 0,
  sceneRadius: 100,
};

const ui = {
  vp: $('#viewport'),
  overlay: $('#overlay'),
  glCanvas: $('#gl-canvas'),
  gpuCanvas: $('#gpu-canvas'),
  frame: $('#frame-img'),
  tree: $('#tree'),
  inspector: $('#inspector'),
  toast: $('#toast'),
};

// ------------------------------------------------------------------ helpers
let toastTimer = 0;
function toast(msg, kind = 'error') {
  ui.toast.textContent = msg;
  ui.toast.className = 'toast is-on' + (kind === 'info' ? ' is-info' : '');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (ui.toast.className = 'toast'), kind === 'info' ? 2200 : 4200);
}
function busy(text) {
  $('#busy').hidden = !text;
  if (text) $('#busy-text').textContent = text;
}
function viewSize() {
  const r = ui.vp.getBoundingClientRect();
  return { w: Math.max(1, Math.round(r.width)), h: Math.max(1, Math.round(r.height)), dpr: Math.min(2, window.devicePixelRatio || 1) };
}
function camSnapshot() {
  const { w, h } = viewSize();
  return S.cam.snapshot(w / h);
}
function markDirty() {
  S.dirty = true;
}

// Latest-wins sender: while one request is in flight only the newest payload waits.
function latestWins(send) {
  let pending = null, inflight = false;
  const pump = async () => {
    if (inflight || !pending) return;
    inflight = true;
    const job = pending;
    pending = null;
    try { job.resolve(await send(job.payload)); } catch (err) { job.reject(err); }
    inflight = false;
    pump();
  };
  return payload => new Promise((resolve, reject) => {
    if (pending) pending.resolve(null);
    pending = { payload, resolve, reject };
    pump();
  });
}

// ------------------------------------------------------------------ state sync
async function refresh() {
  const st = await api.state();
  const active = new Set(S.gl || S.gpu ? st.objects.map(o => o.shape) : []);
  const next = new Map([...S.meshes].filter(([k]) => active.has(k)));
  const removed = next.size !== S.meshes.size;
  const missing = [...active].filter(k => !next.has(k));
  for (let i = 0; i < missing.length; i += 64) {
    const part = await api.meshes(missing.slice(i, i + 64));
    for (const [k, m] of Object.entries(part.meshes)) {
      const pos = new Float32Array(b64ToBytes(m.positions).buffer);
      const nrm = new Float32Array(b64ToBytes(m.normals).buffer);
      const idx = new Uint32Array(b64ToBytes(m.indices).buffer);
      next.set(k, { positions: pos, normals: nrm, indices: idx, unit: m.unit_mm });
    }
  }
  // A newer edit may have replaced a simulation mesh during the download.
  // Never display a partial pose or retain geometry from every visited tick.
  if (next.size !== active.size || st.version < (S.state?.version ?? 0)) return;
  const sceneChanged = !S.state || S.state.scene.id !== st.scene.id;
  S.meshes = next;
  S.state = st;
  if (sceneChanged) {
    closeCompare(); // it shows the previous scene
    S.selected = null;
    S.selectedObject = null;
    S.hidden.clear();
    S.expanded.clear();
    const b = st.stats.bounds_mm;
    S.sceneRadius = Math.max(1, Math.hypot(b[3] - b[0], b[4] - b[1], b[5] - b[2]) / 2);
    S.cam.setFromEyeTarget(st.camera.eye, st.camera.target, st.camera.fov);
    S.cam.minDist = S.sceneRadius * 0.08;
    S.cam.maxDist = S.sceneRadius * 40;
  }
  pushScene(removed || missing.length > 0 || sceneChanged);
  renderUI(sceneChanged);
  markDirty();
  hideFrame();
  if (S.playing && !S.gl && !S.gpu) await requestPreview(true);
  else schedulePreview();
  return st;
}

function visibleObject(o) {
  let key = o.part;
  const parts = S.state.parts;
  for (let guard = 0; key && guard < 80; guard++) {
    if (S.hidden.has(key)) return false;
    key = parts[key]?.parent;
  }
  return true;
}

function pushScene(meshesChanged) {
  const st = S.state;
  const matNames = Object.keys(st.materials);
  const slot = Object.fromEntries(matNames.map((k, i) => [k, i]));
  const materials = matNames.map(k => st.materials[k]);
  const objects = st.objects.map(o => ({
    id: o.id,
    shape: o.shape,
    matSlot: slot[o.material] ?? 0,
    pos: o.pos,
    quat: o.quat,
    scale: o.scale,
    unit: S.meshes.get(o.shape)?.unit ?? 1000,
    visible: visibleObject(o),
  }));
  if (S.gl) {
    if (meshesChanged) S.gl.setMeshes(S.meshes);
    S.gl.setScene(objects, materials);
  }
  if (S.gpu) {
    if (meshesChanged || !S.gpuMeshesReady) { S.gpu.setMeshes(S.meshes); S.gpuMeshesReady = true; }
    S.gpu.setScene(objects, materials, 3 / S.sceneRadius);
  }
}

// ------------------------------------------------------------------ backends
async function initBackends() {
  const cpuOnly = new URLSearchParams(location.search).get('device') === 'cpu';
  const probe = cpuOnly ? { ok: false, reason: 'CPU requested' } : await probeWebGPU();
  if (probe.ok) {
    try {
      const gpu = new GpuRenderer(ui.gpuCanvas, probe);
      await gpu.init();
      S.gpu = gpu;
      S.backend = { kind: 'webgpu', label: `WebGPU ${probe.software ? '(software) ' : ''}${probe.label}` };
    } catch (err) {
      S.gpuError = String(err && err.message || err);
    }
  } else {
    S.gpuError = probe.reason;
  }
  if (cpuOnly) {
    S.backend = { kind: 'cpu', label: 'Studio CPU framebuffer' };
  } else {
    try {
      S.gl = new GlRenderer(ui.glCanvas);
      if (!S.gpu) S.backend = { kind: 'webgl2', label: 'WebGL2 fallback + Studio CPU framebuffer' };
    } catch (err) {
      if (!S.gpu) S.backend = { kind: 'cpu', label: 'Studio CPU framebuffer' };
    }
  }
  for (const b of document.querySelectorAll('#mode-seg button')) {
    const needsGpu = b.dataset.mode !== 'fast';
    b.disabled = needsGpu && !S.gpu;
    if (b.disabled) b.title = `Needs a WebGPU adapter (${S.gpuError || 'unavailable'})`;
  }
  setMode(S.gpu ? 'pbr' : 'fast');
}

function setMode(mode) {
  S.mode = mode;
  for (const b of document.querySelectorAll('#mode-seg button')) b.setAttribute('aria-checked', String(b.dataset.mode === mode));
  const useGpu = S.gpu && (mode === 'pbr' || mode === 'pathtrace' || (mode === 'fast' && !S.gl));
  ui.gpuCanvas.hidden = !useGpu;
  ui.glCanvas.hidden = useGpu || !S.gl;
  if (mode !== 'fast') ui.frame.hidden = true;
  const names = { pbr: 'WebGPU PBR', pathtrace: 'Path Trace', fast: 'Studio Fast' };
  $('#vp-mode').textContent = names[mode];
  $('#t-backend').textContent = mode === 'fast'
    ? (S.gl ? 'WebGL2 + Studio CPU' : S.gpu ? 'WebGPU + Studio CPU' : 'Studio CPU')
    : S.backend.label;
  $('#t-backend').title = S.backend.label + (S.gpuError ? ` | WebGPU: ${S.gpuError}` : '');
  markDirty();
  schedulePreview();
}

// ------------------------------------------------------------------ viewport loop
function frame() {
  requestAnimationFrame(frame);
  if (!S.state) return;
  const { w, h, dpr } = viewSize();
  const pw = Math.round(w * dpr), ph = Math.round(h * dpr);
  const continuous = S.mode === 'pathtrace' && S.gpu && S.gpu.spp < 512;
  if (!S.dirty && !continuous) return;
  S.dirty = false;
  const cam = camSnapshot();
  const sel = selectedIds();
  let info = null;
  try {
    if (S.gpu && !ui.gpuCanvas.hidden) info = S.gpu.render(cam, pw, ph, S.mode === 'pathtrace' ? 'pathtrace' : 'pbr');
    else if (S.gl) info = S.gl.render(cam, pw, ph, sel);
  } catch (err) {
    console.warn('viewport render failed', err);
  }
  const vpInfo = $('#vp-info');
  if (S.mode === 'pathtrace' && info) vpInfo.textContent = `${info.spp} spp`;
  else if (S.mode === 'fast') vpInfo.textContent = S.frameUrl && !ui.frame.hidden ? 'worker frame' : 'interactive';
  else vpInfo.textContent = info ? `${info.ms.toFixed(1)} ms` : '';
  drawOverlay(w, h, dpr);
}

function selectedIds() {
  const ids = new Set();
  if (!S.selected || !S.state) return ids;
  const parts = S.state.parts;
  const stack = [S.selected];
  while (stack.length) {
    const k = stack.pop();
    for (const i of parts[k]?.instances || []) ids.add(S.state.objects[i].id);
    for (const [ck, cp] of Object.entries(parts)) if (cp.parent === k) stack.push(ck);
  }
  return ids;
}

function selectionBox() {
  const ids = selectedIds();
  if (!ids.size) return null;
  return unionBoxes(S.state.objects.filter(o => ids.has(o.id)).map(o => o.aabb));
}

function drawOverlay(w, h, dpr) {
  const c = ui.overlay;
  if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {
    c.width = Math.round(w * dpr);
    c.height = Math.round(h * dpr);
  }
  const ctx = c.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const cam = camSnapshot();
  const project = makeProjector(cam, w, h);
  const box = selectionBox();
  if (box) {
    drawBox(ctx, project, box, 'rgba(76,182,255,.9)');
    const pivot = [(box[0] + box[3]) / 2, (box[1] + box[4]) / 2, (box[2] + box[5]) / 2];
    if (S.dragging?.kind === 'gizmo') S.gizmo.pivot = S.dragging.pivot;
    S.gizmo.layout(project, cam, S.dragging?.kind === 'gizmo' ? S.dragging.pivot : pivot, h);
    S.gizmo.draw(ctx);
  } else {
    S.gizmo.handles = [];
    S.gizmo.center = null;
  }
  drawTriad(ctx, cam, w - 44, h - 44);
}

// ------------------------------------------------------------------ Studio Fast framebuffer
function schedulePreview(delay = 160) {
  clearTimeout(S.previewTimer);
  if (S.mode !== 'fast' || !S.state) return;
  S.previewTimer = setTimeout(requestPreview, delay);
}
async function requestPreview(moving = false) {
  if (S.mode !== 'fast' || (S.dragging && !moving)) return;
  const { w, h, dpr } = viewSize();
  const width = clamp(Math.round(Math.max(w, h) * Math.min(dpr, 1.25) / 16) * 16, 128, moving ? 256 : 1024);
  const seq = ++S.previewSeq;
  try {
    // First a 1 spp frame for responsiveness, then a 4 spp refinement while idle.
    for (const spp of moving ? [1] : [1, 4]) {
      const r = await api.preview({ width, spp, camera: camSnapshot() });
      if (seq !== S.previewSeq || S.mode !== 'fast' || (S.dragging && !moving)) return;
      S.frameUrl = 'data:image/png;base64,' + r.png_base64;
      ui.frame.src = S.frameUrl;
      ui.frame.hidden = false;
      $('#vp-info').textContent = `worker frame ${r.width}px ${r.spp} spp ${r.render_ms.toFixed(0)} ms`;
    }
  } catch (err) {
    if (seq === S.previewSeq) toast(err.message);
  }
}
let cameraPreview = false;
function hideFrame() {
  clearTimeout(S.previewTimer);
  if (S.state && S.dragging && !S.gl && !S.gpu) {
    if (!cameraPreview) {
      cameraPreview = true;
      requestPreview(true).finally(() => { cameraPreview = false; });
    }
    return;
  }
  S.previewSeq++;
  if (!ui.frame.hidden && (S.gl || S.gpu)) ui.frame.hidden = true;
}

// ------------------------------------------------------------------ pointer input
const pointers = new Map();
let pinch = null;

ui.overlay.addEventListener('pointerdown', e => {
  ui.overlay.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, [e.offsetX, e.offsetY]);
  if (pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    pinch = { d: Math.hypot(a[0] - b[0], a[1] - b[1]), mid: [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2] };
    S.dragging = { kind: 'pinch' };
    return;
  }
  const handle = e.button === 0 && !e.shiftKey ? S.gizmo.hit(e.offsetX, e.offsetY) : null;
  if (handle && S.selected) {
    S.gizmo.active = handle;
    const part = S.state.parts[S.selected];
    S.dragging = {
      kind: 'gizmo', start: [e.offsetX, e.offsetY], pivot: S.gizmo.pivot.slice(), part: S.selected,
      pos0: part.pos.slice(), rot0: part.rot.slice(), parentQ: part.parent_world_quat, moved: false,
    };
    hideFrame();
    return;
  }
  const pan = e.button === 1 || e.button === 2 || e.shiftKey;
  S.dragging = { kind: pan ? 'pan' : 'orbit', start: [e.offsetX, e.offsetY], last: [e.offsetX, e.offsetY], moved: false };
  ui.overlay.classList.add('is-dragging');
});

ui.overlay.addEventListener('pointermove', e => {
  if (pointers.has(e.pointerId)) pointers.set(e.pointerId, [e.offsetX, e.offsetY]);
  const d = S.dragging;
  if (!d) {
    const h = S.gizmo.hit(e.offsetX, e.offsetY);
    if ((h && h.id) !== (S.gizmo.hover && S.gizmo.hover.id)) { S.gizmo.hover = h; markDirty(); }
    ui.overlay.classList.toggle('is-handle', !!h);
    return;
  }
  if (d.kind === 'pinch' && pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    const dist = Math.hypot(a[0] - b[0], a[1] - b[1]);
    const mid = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    if (pinch.d > 0) S.cam.zoom(pinch.d / Math.max(1, dist));
    S.cam.pan(mid[0] - pinch.mid[0], mid[1] - pinch.mid[1], viewSize().h);
    pinch = { d: dist, mid };
    hideFrame();
    markDirty();
    return;
  }
  const dx = e.offsetX - (d.last ? d.last[0] : d.start[0]);
  const dy = e.offsetY - (d.last ? d.last[1] : d.start[1]);
  if (Math.hypot(e.offsetX - d.start[0], e.offsetY - d.start[1]) > 3) d.moved = true;
  if (d.kind === 'orbit' && d.moved) { S.cam.orbit(dx, dy); hideFrame(); markDirty(); }
  if (d.kind === 'pan' && d.moved) { S.cam.pan(dx, dy, viewSize().h); hideFrame(); markDirty(); }
  if (d.kind === 'gizmo') gizmoDrag(d, [e.offsetX, e.offsetY], true);
  d.last = [e.offsetX, e.offsetY];
});

function endPointer(e) {
  pointers.delete(e.pointerId);
  const d = S.dragging;
  ui.overlay.classList.remove('is-dragging');
  if (!d) return;
  if (d.kind === 'pinch') {
    if (pointers.size === 0) { S.dragging = null; schedulePreview(); }
    return;
  }
  S.dragging = null;
  if (d.kind === 'gizmo') {
    S.gizmo.active = null;
    if (d.moved) gizmoDrag(d, [e.offsetX, e.offsetY], false);
    markDirty();
    return;
  }
  if (!d.moved && e.type === 'pointerup' && e.button === 0) pickAt(e.offsetX, e.offsetY);
  schedulePreview();
}
ui.overlay.addEventListener('pointerup', endPointer);
ui.overlay.addEventListener('pointercancel', endPointer);
ui.overlay.addEventListener('contextmenu', e => e.preventDefault());
ui.overlay.addEventListener('wheel', e => {
  e.preventDefault();
  S.cam.zoom(Math.exp(e.deltaY * 0.0012));
  hideFrame();
  markDirty();
  schedulePreview(220);
}, { passive: false });

const sendEdit = latestWins(body => api.edit(body));

function gizmoDrag(d, now, transient) {
  const project = makeProjector(camSnapshot(), viewSize().w, viewSize().h);
  const r = S.gizmo.dragUpdate(project, camSnapshot(), d.start, now);
  if (!r) return;
  d.moved = true;
  const transform = {};
  if (r.worldDelta) {
    const local = qrot(qconj(d.parentQ), r.worldDelta);
    transform.pos = d.pos0.map((c, i) => Math.round((c + local[i]) * 1000) / 1000);
    $('#vp-pick').textContent = `move ${['X', 'Y', 'Z'][S.gizmo.active?.axis ?? 0]} ${len(r.worldDelta).toFixed(2)} mm`;
  } else if (r.degrees !== undefined) {
    const rot = d.rot0.slice();
    rot[r.axis] = Math.round((rot[r.axis] + r.degrees) * 100) / 100;
    transform.rot = rot;
    $('#vp-pick').textContent = `rotate ${'XYZ'[r.axis]} ${r.degrees.toFixed(1)} deg`;
  } else if (r.factors) {
    const part = S.state.parts[d.part];
    if (!part.scalable) { toast(`Scale is not available for ${part.shape || 'groups'}`); return; }
    transform.scale = r.factors.map(f => Math.round(f * 1000) / 1000);
    $('#vp-pick').textContent = `scale x${transform.scale.map(f => f.toFixed(2)).join(' ')}`;
  }
  const body = { target: 'part', name: d.part, transform, transient };
  const p = transient ? sendEdit(body) : api.edit(body);
  p.then(r2 => { if (r2) { updateTelemetry(r2); return refresh(); } })
    .catch(err => { toast(err.message); refresh(); });
}

async function pickAt(x, y) {
  if (!S.state) return;
  const { w, h, dpr } = viewSize();
  let hint;
  try {
    if (S.gpu && !ui.gpuCanvas.hidden && S.mode === 'pbr') hint = await S.gpu.pickAt(Math.round(x * dpr), Math.round(y * dpr));
    else if (S.gl && !ui.glCanvas.hidden) hint = S.gl.pickAt(Math.round(x * dpr), Math.round(y * dpr));
  } catch (err) {
    hint = undefined;
  }
  try {
    const r = await api.pick({ u: x / w, v: y / h, camera: camSnapshot(), ...(hint !== undefined ? { instance_id: hint } : {}) });
    if (!r.hit) {
      select(null);
      $('#vp-pick').textContent = `no hit (${r.aabb_candidates} AABB candidates)`;
      return;
    }
    S.selectedObject = r.object;
    select(r.part, true);
    const mrt = r.mrt_instance_id !== undefined ? ` | id buffer ${r.mrt_instance_id} ${r.mrt_agrees ? 'agrees' : 'differs'}` : '';
    $('#vp-pick').textContent = `pick ${r.object} | ${r.material} | ${r.distance_mm.toFixed(1)} mm | ${r.triangles_tested} tris${mrt}`;
  } catch (err) {
    toast(err.message);
  }
}

// ------------------------------------------------------------------ selection + tree
function select(part, fromViewport = false) {
  S.selected = part && S.state.parts[part] ? part : null;
  if (!part) S.selectedObject = null;
  if (S.selected) {
    let k = S.state.parts[S.selected].parent;
    while (k) { S.expanded.add(k); k = S.state.parts[k]?.parent; }
  }
  renderTree();
  renderInspector(true);
  renderKeys();
  $('#key-btn').disabled = !canKey();
  markDirty();
  if (fromViewport && S.selected) {
    const row = ui.tree.querySelector(`[data-part="${CSS.escape(S.selected)}"]`);
    row?.scrollIntoView({ block: 'nearest' });
  }
}

function canKey() {
  if (!S.selected || S.state.scene.kind !== 'studio') return false;
  const p = S.state.parts[S.selected];
  return p.repeat <= 1 && !p.mirror;
}

const eyeOpen = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M1.5 8S4 3.5 8 3.5 14.5 8 14.5 8 12 12.5 8 12.5 1.5 8 1.5 8Z" fill="none" stroke="currentColor" stroke-width="1.4"/><circle cx="8" cy="8" r="2" fill="currentColor"/></svg>';
const eyeShut = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M2 2l12 12M6.5 4A7 7 0 0 1 8 3.5C12 3.5 14.5 8 14.5 8a12 12 0 0 1-1.8 2.3M4.2 5.6A12 12 0 0 0 1.5 8S4 12.5 8 12.5c.9 0 1.7-.2 2.4-.5" fill="none" stroke="currentColor" stroke-width="1.4"/></svg>';
const caret = '<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M3 4.5 6 7.5 9 4.5" fill="none" stroke="currentColor" stroke-width="1.5"/></svg>';

function renderTree() {
  const st = S.state;
  if (!st) return;
  const q = $('#tree-search').value.trim().toLowerCase();
  const parts = st.parts;
  const children = {};
  const roots = [];
  for (const [k, p] of Object.entries(parts)) {
    if (p.parent && parts[p.parent]) (children[p.parent] ||= []).push(k);
    else roots.push(k);
  }
  const matches = new Set();
  if (q) {
    const hit = k => k.toLowerCase().includes(q) || (parts[k].material || '').toLowerCase().includes(q);
    for (const k of Object.keys(parts)) if (hit(k)) {
      let a = k;
      while (a) { matches.add(a); a = parts[a].parent; }
    }
  }
  const frag = document.createDocumentFragment();
  const isImport = st.scene.kind === 'import';
  let rootList = frag;
  let depth0 = 0;
  if (isImport) {
    const label = (st.scene.id || 'import').split('/').pop().replace(/^upload:/, '');
    const li = el('li', { role: 'treeitem', 'aria-expanded': 'true' },
      el('div', { class: 'row', tabindex: '-1' },
        el('span', { class: 'row__twisty row__twisty--leaf' }),
        el('span'),
        el('span', { class: 'row__name' }, el('span', { text: label })),
        el('span', { class: 'row__kind', text: 'file' })));
    const ul = el('ul', { role: 'group' });
    li.append(ul);
    frag.append(li);
    rootList = ul;
    depth0 = 1;
  }
  const addNode = (key, list, depth) => {
    if (q && !matches.has(key)) return;
    const p = parts[key];
    const kids = children[key] || [];
    const multi = p.instances.length > 1;
    const expandable = kids.length > 0 || multi;
    const open = q ? true : S.expanded.has(key);
    const mat = p.material && st.materials[p.material];
    const hidden = S.hidden.has(key);
    const row = el('div', {
      class: 'row' + (hidden ? ' row--hidden' : '') + (q && key.toLowerCase().includes(q) ? ' row--match' : ''),
      'data-part': key, tabindex: '0', 'aria-selected': String(S.selected === key),
      style: `padding-left:${4 + depth * 14}px`,
    });
    const tw = el('button', { class: 'row__twisty' + (expandable ? '' : ' row__twisty--leaf'), type: 'button', 'aria-label': open ? 'Collapse' : 'Expand', 'aria-expanded': String(open), tabindex: '-1' });
    tw.innerHTML = caret;
    tw.addEventListener('click', ev => { ev.stopPropagation(); open ? S.expanded.delete(key) : S.expanded.add(key); renderTree(); });
    const eye = el('button', { class: 'row__eye', type: 'button', 'aria-label': (hidden ? 'Show ' : 'Hide ') + key, 'aria-pressed': String(!hidden), tabindex: '-1' });
    eye.innerHTML = hidden ? eyeShut : eyeOpen;
    eye.addEventListener('click', ev => { ev.stopPropagation(); hidden ? S.hidden.delete(key) : S.hidden.add(key); pushScene(false); renderTree(); markDirty(); });
    const sw = mat ? el('i', { class: 'row__swatch', style: `background:${linearToHex(mat.base_color)}` }) : null;
    const kind = p.shape ? (multi ? `${p.shape} x${p.instances.length}` : p.shape) : 'group';
    row.append(tw, eye, el('span', { class: 'row__name' }, sw, el('span', { text: key })), el('span', { class: 'row__kind', text: p.animated ? kind + ' *' : kind }));
    row.addEventListener('click', () => { S.selectedObject = null; select(key); });
    row.addEventListener('keydown', ev => {
      if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); select(key); }
      if (ev.key === 'ArrowRight' && expandable) { S.expanded.add(key); renderTree(); focusRow(key); }
      if (ev.key === 'ArrowLeft' && expandable) { S.expanded.delete(key); renderTree(); focusRow(key); }
      if (ev.key === 'ArrowDown' || ev.key === 'ArrowUp') {
        ev.preventDefault();
        const rows = [...ui.tree.querySelectorAll('.row[tabindex="0"]')];
        const i = rows.indexOf(row);
        rows[clamp(i + (ev.key === 'ArrowDown' ? 1 : -1), 0, rows.length - 1)]?.focus();
      }
    });
    const li = el('li', { role: 'treeitem', 'aria-selected': String(S.selected === key), ...(expandable ? { 'aria-expanded': String(open) } : {}) }, row);
    if (expandable && open) {
      const ul = el('ul', { role: 'group' });
      for (const ck of kids) addNode(ck, ul, depth + 1);
      if (multi && !q) {
        const shown = p.instances.slice(0, 200);
        for (const i of shown) {
          const o = st.objects[i];
          const r2 = el('div', { class: 'row', style: `padding-left:${4 + (depth + 1) * 14}px`, tabindex: '-1', 'aria-selected': String(S.selectedObject === o.name) },
            el('span', { class: 'row__twisty row__twisty--leaf' }), el('span'),
            el('span', { class: 'row__name' }, el('span', { text: o.name })), el('span', { class: 'row__kind', text: 'instance' }));
          r2.addEventListener('click', () => { S.selectedObject = o.name; select(key); });
          ul.append(el('li', { role: 'treeitem' }, r2));
        }
        if (p.instances.length > shown.length) ul.append(el('li', { class: 'empty', text: `${p.instances.length - shown.length} more instances` }));
      }
      li.append(ul);
    }
    list.append(li);
  };
  for (const k of roots) addNode(k, rootList, depth0);
  ui.tree.replaceChildren(frag);
  const nParts = Object.keys(parts).length;
  $('#tree-meta').textContent = `${nParts} parts | ${st.objects.length} objects`;
}
function focusRow(key) {
  ui.tree.querySelector(`[data-part="${CSS.escape(key)}"]`)?.focus();
}

// ------------------------------------------------------------------ inspector
function numberInput(axis, value, onCommit, step = 0.1) {
  const input = el('input', { type: 'number', step: String(step), value: String(value), inputmode: 'decimal', 'aria-label': axis });
  input.addEventListener('change', () => {
    const v = parseFloat(input.value);
    if (Number.isFinite(v)) onCommit(v); else input.value = String(value);
  });
  input.addEventListener('keydown', e => { if (e.key === 'Enter') input.blur(); });
  return el('label', { class: `num num--${axis.toLowerCase()}` }, el('i', { text: axis }), input);
}

function vecRow(label, values, onCommit, step) {
  return el('div', { class: 'vec' }, el('span', { text: label }),
    ...values.map((v, i) => numberInput('XYZ'[i], Math.round(v * 1000) / 1000, nv => {
      const next = values.slice();
      next[i] = nv;
      onCommit(next);
    }, step)));
}

async function commitEdit(body) {
  try {
    const r = await api.edit(body);
    updateTelemetry(r);
    if (r.gpu_only && r.gpu_only.length) toast(`${r.gpu_only.join(', ')}: WebGPU PBR only, not read by the CPU worker`, 'info');
    await refresh();
  } catch (err) {
    toast(err.message);
    await refresh();
  }
}

function renderInspector(force = false) {
  const st = S.state;
  if (!st) return;
  if (!S.selected) {
    S.inspectorKey = null;
    $('#insp-meta').textContent = 'No selection';
    ui.inspector.replaceChildren(el('p', { class: 'empty', text: 'Click an object in the viewport or pick a part in the scene tree.' }), sceneSummary());
    return;
  }
  const key = S.selected;
  const p = st.parts[key];
  const sig = key + '|' + st.version;
  if (!force && S.inspectorKey === sig) return;
  // Keep focused controls stable while the user drags a slider.
  const active = document.activeElement;
  if (!force && active && ui.inspector.contains(active) && active.type === 'range') { syncInspectorValues(); return; }
  S.inspectorKey = sig;
  $('#insp-meta').textContent = p.shape ? p.shape : 'group';
  const head = el('section', { class: 'insp-sec' },
    el('p', { class: 'insp-title', text: key }),
    el('p', { class: 'insp-sub', text: [p.parent ? `parent ${p.parent}` : 'root', p.instances.length > 1 ? `${p.instances.length} instances` : null, S.selectedObject && S.selectedObject !== key ? `picked ${S.selectedObject}` : null].filter(Boolean).join(' | ') }));
  const motion = p.keys.length ? 'keyed' : 'simulated';
  const tsec = el('section', { class: 'insp-sec', 'aria-label': 'Transform' }, el('h3', {}, el('span', { text: 'Transform' }), el('span', { class: 'row__kind', text: p.animated ? `${motion} at ${st.time.toFixed(2)} s` : 'local, mm and deg' })));
  tsec.append(vecRow('Pos', p.pos, v => commitEdit({ target: 'part', name: key, transform: { pos: v } }), 0.5));
  tsec.append(vecRow('Rot', p.rot, v => commitEdit({ target: 'part', name: key, transform: { rot: v } }), 1));
  if (p.scalable && !p.animated) {
    if (st.scene.kind === 'import') {
      tsec.append(vecRow('Scale', p.scale, v => commitEdit({ target: 'part', name: key, transform: { scale: v.map((x, i) => x / (p.scale[i] || 1)) } }), 0.05));
    } else {
      tsec.append(vecRow('Scale x', [1, 1, 1], v => commitEdit({ target: 'part', name: key, transform: { scale: v } }), 0.05));
      tsec.append(el('p', { class: 'note', text: `Studio ${p.shape} scale is applied to its dimensions; enter a factor.` }));
    }
  }
  if (p.repeat > 1) tsec.append(el('p', { class: 'note', text: `Repeat x${p.repeat}: edits move the whole pattern.` }));
  const nodes = [head, tsec];
  if (p.material && st.materials[p.material]) nodes.push(materialSection(p.material));
  ui.inspector.replaceChildren(...nodes);
}

function sceneSummary() {
  const st = S.state;
  const b = st.stats.bounds_mm || [];
  return el('section', { class: 'insp-sec' }, el('h3', { text: 'Scene' }),
    el('p', { class: 'insp-sub', text: `${st.scene.id}` }),
    el('p', { class: 'insp-sub', text: `${st.stats.triangles} triangles | ${st.stats.shapes} shapes | ${st.stats.materials} materials` }),
    el('p', { class: 'insp-sub', text: `bounds ${b.map(x => Math.round(x)).join(' ')} mm` }),
    st.scene.import ? el('p', { class: 'note', text: `Imported at ${st.scene.import.mm_per_unit} mm per unit. Studio Fast and Photoreal show its textures.` }) : null,
    ...(st.scene.import?.notes ?? []).map(text => el('p', { class: 'note', text })));
}

function setRangeFill(input) {
  const min = +input.min, max = +input.max;
  input.style.setProperty('--p', `${((+input.value - min) / (max - min || 1)) * 100}%`);
}

const sendMaterial = latestWins(body => api.edit(body));

function materialSection(name) {
  const st = S.state;
  const m = st.materials[name];
  const fields = st.openpbr_fields;
  const sec = el('section', { class: 'insp-sec', 'aria-label': 'OpenPBR material', 'data-material': name });
  sec.append(el('h3', {}, el('span', { text: `OpenPBR | ${name}` }), el('span', { class: 'row__kind', text: m.cpu_glass ? 'CPU glass' : (m.preset ? `preset ${m.preset}` : 'custom') })));
  const presetSel = el('select', { 'aria-label': 'Material preset' }, el('option', { value: '', text: 'Apply preset' }), ...st.presets.map(p => el('option', { value: p, text: p })));
  presetSel.addEventListener('change', () => { if (presetSel.value) commitEdit({ target: 'material', name, preset: presetSel.value }); });
  sec.append(el('div', { class: 'insp insp-row', style: 'margin-bottom:12px' }, presetSel));
  for (const f of PBR_ORDER) {
    const meta = fields[f];
    let cpu = !!meta.cpu;
    if (f === 'specular_ior') cpu = m.cpu_glass;
    const tag = el('span', { class: 'tag ' + (cpu ? 'tag--cpu' : 'tag--gpu'), title: cpu ? 'Read by the Studio CPU worker and WebGPU' : 'Read by WebGPU PBR only', text: cpu ? 'CPU' : 'GPU' });
    const id = `pbr-${f}`;
    if (meta.kind === 'color') {
      const hex = linearToHex(m.base_color);
      const out = el('output', { for: id, text: hex });
      const input = el('input', { type: 'color', id, value: hex, 'data-field': f });
      input.addEventListener('input', () => {
        out.textContent = input.value;
        sendMaterial({ target: 'material', name, openpbr: { base_color: hexToLinear(input.value) }, transient: true }).then(r => r && refresh()).catch(err => toast(err.message));
      });
      input.addEventListener('change', () => commitEdit({ target: 'material', name, openpbr: { base_color: hexToLinear(input.value) } }));
      sec.append(el('div', { class: 'prm prm--color' }, el('label', { for: id }, tag, el('span', { text: PBR_LABELS[f] })), out, input));
      continue;
    }
    const [lo, hi] = meta.range;
    const step = PBR_STEP[f] ?? 0.01;
    const val = m[f];
    const range = el('input', { type: 'range', id, min: String(lo), max: String(hi), step: String(step), value: String(val), 'data-field': f });
    const num = el('input', { type: 'number', min: String(lo), max: String(hi), step: String(step), value: String(val), 'aria-label': PBR_LABELS[f] + ' value', 'data-field-num': f });
    setRangeFill(range);
    range.addEventListener('input', () => {
      num.value = range.value;
      setRangeFill(range);
      sendMaterial({ target: 'material', name, openpbr: { [f]: +range.value }, transient: true }).then(r => r && refresh()).catch(err => toast(err.message));
    });
    range.addEventListener('change', () => commitEdit({ target: 'material', name, openpbr: { [f]: +range.value } }));
    num.addEventListener('change', () => {
      const v = clamp(parseFloat(num.value), lo, hi);
      if (!Number.isFinite(v)) { num.value = String(val); return; }
      commitEdit({ target: 'material', name, openpbr: { [f]: v } });
    });
    sec.append(el('div', { class: 'prm' }, el('label', { for: id }, tag, el('span', { text: PBR_LABELS[f] })), num, range));
  }
  sec.append(el('p', { class: 'note', text: 'CPU fields drive the live Studio worker and Photoreal. GPU fields drive the WebGPU OpenPBR lobes.' }));
  return sec;
}

function syncInspectorValues() {
  const sec = ui.inspector.querySelector('[data-material]');
  if (!sec) return;
  const m = S.state.materials[sec.dataset.material];
  for (const input of sec.querySelectorAll('[data-field-num]')) {
    if (document.activeElement !== input) input.value = String(m[input.dataset.fieldNum]);
  }
}

// ------------------------------------------------------------------ timeline
function renderTicks() {
  const ticks = $('#ticks');
  const dur = S.state?.duration ?? 4;
  const frag = document.createDocumentFragment();
  for (let t = 0; t <= dur + 1e-6; t += 0.25) {
    const major = Math.abs(t - Math.round(t * 2) / 2) < 1e-6;
    frag.append(el('i', { class: major ? 'major' : '', style: `left:${(t / dur) * 100}%` }));
    if (Math.abs(t - Math.round(t)) < 1e-6) frag.append(el('b', { style: `left:${(t / dur) * 100}%`, text: `${t.toFixed(0)}s` }));
  }
  ticks.replaceChildren(frag);
}
function renderKeys() {
  const st = S.state;
  if (!st) return;
  const dur = st.duration;
  const frag = document.createDocumentFragment();
  const own = S.selected ? st.parts[S.selected]?.keys || [] : [];
  const all = new Set();
  for (const p of Object.values(st.parts)) for (const k of p.keys) all.add(k);
  for (const k of all) if (k <= dur && !own.includes(k)) frag.append(el('i', { class: 'dim', style: `left:${(k / dur) * 100}%`, title: `${k.toFixed(2)} s` }));
  for (const k of own) if (k <= dur) frag.append(el('i', { style: `left:${(k / dur) * 100}%`, title: `${k.toFixed(2)} s` }));
  $('#keys').replaceChildren(frag);
}
function setTimeUi(t) {
  const sc = $('#scrubber');
  sc.value = String(t);
  sc.style.setProperty('--p', `${(t / (S.state?.duration || 4)) * 100}%`);
  $('#timecode').textContent = `${t.toFixed(2)} s`;
}
// A tick and its mesh payload must finish together. Advancing the worker
// between /state and /mesh can otherwise drop a dress or splash mid-frame.
let timeline = 0;
const sendTime = latestWins(async ({ t, epoch }) => {
  if (epoch !== timeline) return;
  updateTelemetry(await api.time(t));
  if (epoch === timeline) await refresh();
});
async function scrubTo(t) {
  setTimeUi(t);
  try {
    await sendTime({ t: Math.round(t * 1000) / 1000, epoch: timeline });
  } catch (err) {
    toast(err.message);
  }
}
let playLast = 0;
function playLoop(ts) {
  if (!S.playing) return;
  if (playLast) {
    let t = +$('#scrubber').value + (ts - playLast) / 1000;
    if (t > S.state.duration) t = 0;
    scrubTo(t);
  }
  playLast = ts;
  requestAnimationFrame(playLoop);
}
function togglePlay(force) {
  S.playing = force ?? !S.playing;
  const b = $('#play-btn');
  b.setAttribute('aria-pressed', String(S.playing));
  b.querySelector('.sr-only').textContent = S.playing ? 'Pause' : 'Play';
  playLast = 0;
  if (S.playing) requestAnimationFrame(playLoop);
  else schedulePreview(0);
}

// ------------------------------------------------------------------ top bar + telemetry
function updateTelemetry(r) {
  if (!r) return;
  if (r.worker_pid) $('#t-pid').textContent = String(r.worker_pid);
  if (r.bvh) { const b = $('#t-bvh'); b.textContent = r.bvh; b.dataset.mode = r.bvh; }
  if (r.update_ms !== undefined) $('#t-ms').textContent = `${fmt(r.update_ms, 2)} ms`;
}

function renderUI(sceneChanged) {
  const st = S.state;
  const sel = $('#scene-select');
  if (sceneChanged || sel.options.length !== st.scenes.length + (st.scene.id.startsWith('upload:') ? 1 : 0)) {
    const opts = st.scenes.map(s => el('option', { value: s.id, text: `${s.label} (${s.kind})` }));
    if (st.scene.id.startsWith('upload:')) opts.unshift(el('option', { value: st.scene.id, text: `${st.scene.id.slice(7)} (upload)` }));
    sel.replaceChildren(...opts);
  }
  sel.value = st.scene.id;
  const canExport = st.scene.kind === 'studio';
  $('#export-select').disabled = !canExport;
  $('#export-select').title = canExport ? 'Download the edited native scene or model' : 'Export requires a native Studio scene';
  $('#t-pid').textContent = String(st.worker.pid);
  const b = $('#t-bvh');
  b.textContent = st.bvh.mode || '-';
  b.dataset.mode = st.bvh.mode || '';
  b.title = `build ${st.bvh.counts.build} | refit ${st.bvh.counts.refit} | reuse ${st.bvh.counts.reuse}`;
  $('#t-ms').textContent = st.bvh.update_ms !== null ? `${fmt(st.bvh.update_ms, 2)} ms` : '-';
  $('#t-ms').title = `native ${fmt(st.bvh.native_ms, 3)} ms`;
  $('#undo-count').textContent = String(st.undo.count);
  $('#redo-count').textContent = String(st.redo.count);
  $('#undo-btn').disabled = !st.undo.count;
  $('#redo-btn').disabled = !st.redo.count;
  $('#undo-btn').title = st.undo.label ? `Undo ${st.undo.label} (Ctrl+Z)` : 'Undo (Ctrl+Z)';
  $('#redo-btn').title = st.redo.label ? `Redo ${st.redo.label} (Ctrl+Shift+Z)` : 'Redo (Ctrl+Shift+Z)';
  if (!S.playing && !document.activeElement?.matches?.('#scrubber')) setTimeUi(st.time);
  if (S.selected && !st.parts[S.selected]) S.selected = null;
  if (sceneChanged) renderTicks();
  renderTree();
  renderInspector();
  renderKeys();
  $('#key-btn').disabled = !canKey();
}

async function history(kind) {
  try {
    const r = await (kind === 'undo' ? api.undo() : api.redo());
    updateTelemetry(r);
    toast(`${kind === 'undo' ? 'Undid' : 'Redid'} ${r.label}`, 'info');
    await refresh();
  } catch (err) {
    if (err instanceof ApiError && err.status === 409) return;
    toast(err.message);
  }
}

async function loadScene(path) {
  timeline++;
  togglePlay(false);
  busy('Loading scene');
  try {
    await api.load(path);
    S.meshes.clear();
    S.gpuMeshesReady = false;
    S.state = null;
    S.frameUrl = null;
    ui.frame.hidden = true;
    closeCompare();
    await refresh();
  } catch (err) {
    toast(err.message);
    if (S.state) $('#scene-select').value = S.state.scene.id;
  } finally {
    busy(null);
  }
}

function frameSelection() {
  const box = selectionBox() || S.state.stats.bounds_mm;
  if (!box) return;
  const c = [(box[0] + box[3]) / 2, (box[1] + box[4]) / 2, (box[2] + box[5]) / 2];
  const r = Math.max(1, Math.hypot(box[3] - box[0], box[4] - box[1], box[5] - box[2]) / 2);
  S.cam.target = c;
  S.cam.dist = clamp((r / Math.sin((S.cam.fov * Math.PI) / 360)) * 1.1, S.cam.minDist, S.cam.maxDist);
  hideFrame();
  markDirty();
  schedulePreview();
}

// ------------------------------------------------------------------ photoreal compare
async function renderPhotoreal() {
  const btn = $('#render-btn');
  btn.disabled = true;
  $('#render-spp').disabled = $('#render-device').disabled = true;
  const device = $('#render-device').value;
  const spp = Number($('#render-spp').value);
  busy(`Photoreal · ${device.toUpperCase()} · ${spp} spp`);
  const { w, h, dpr } = viewSize();
  const width = clamp(Math.round(Math.max(w, h) * Math.min(dpr, 1) / 32) * 32, 128, 512);
  try {
    const r = await api.photoreal({ width, spp, device, camera: camSnapshot() });
    const actual = r.device.toUpperCase();
    const detail = r.device_fallback || r.adapter;
    if (r.device_fallback) toast(`Auto → CPU: ${r.device_fallback}`, 'info');
    $('#compare-img').src = 'data:image/png;base64,' + r.png_base64;
    $('#compare-meta').textContent = `${actual} | ${r.width}px | ${r.spp} spp | ${Math.round(r.render_ms)} ms${detail ? ' | ' + detail : ''}`;
    $('#compare-meta').title = `PID ${r.worker_pid} | BVH ${r.bvh} | ${r.scene_rebuilt ? 'rebuilt' : 'no rebuild'}`;
    $('#compare').hidden = false;
    setSplit(55);
    updateTelemetry(r);
  } catch (err) {
    toast(err.message);
  } finally {
    btn.disabled = false;
    $('#render-spp').disabled = $('#render-device').disabled = false;
    busy(null);
  }
}
function setSplit(pct) {
  pct = clamp(pct, 0, 100);
  $('#compare').style.setProperty('--split', `${pct}%`);
  $('#compare-handle').setAttribute('aria-valuenow', String(Math.round(pct)));
}
function closeCompare() { $('#compare').hidden = true; }
{
  const handle = $('#compare-handle');
  let drag = false;
  handle.addEventListener('pointerdown', e => { drag = true; handle.setPointerCapture(e.pointerId); });
  handle.addEventListener('pointermove', e => {
    if (!drag) return;
    const r = $('#compare').getBoundingClientRect();
    setSplit(((e.clientX - r.left) / r.width) * 100);
  });
  handle.addEventListener('pointerup', () => (drag = false));
  handle.addEventListener('keydown', e => {
    const v = +handle.getAttribute('aria-valuenow');
    if (e.key === 'ArrowLeft') setSplit(v - 5);
    if (e.key === 'ArrowRight') setSplit(v + 5);
  });
  $('#compare-close').addEventListener('click', closeCompare);
}

// ------------------------------------------------------------------ wiring
$('#scene-select').addEventListener('change', e => loadScene(e.target.value));
function downloadUrl(url, filename) {
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();
}
$('#save-png').addEventListener('click', () => downloadUrl($('#compare-img').src, 'photoreal.png'));
$('#export-select').addEventListener('change', async e => {
  const format = e.target.value;
  e.target.value = '';
  if (!format || !S.state) return;
  if (S.playing) togglePlay(false);
  try {
    const request = { format, version: S.state.version };
    if (format === 'json') request.camera = camSnapshot();
    const blob = await api.download(request);
    const url = URL.createObjectURL(blob);
    downloadUrl(url, 'scene.' + format);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (err) {
    toast(err.message);
  }
});
$('#import-btn').addEventListener('click', () => $('#import-file').click());
$('#import-file').addEventListener('change', async e => {
  const file = e.target.files[0];
  e.target.value = '';
  if (!file) return;
  timeline++;
  togglePlay(false);
  busy(`Importing ${file.name}`);
  try {
    await api.upload(file);
    S.meshes.clear();
    S.gpuMeshesReady = false;
    S.state = null;
    await refresh();
  } catch (err) {
    toast(err.message);
  } finally {
    busy(null);
  }
});
for (const b of document.querySelectorAll('#mode-seg button')) b.addEventListener('click', () => !b.disabled && setMode(b.dataset.mode));
function setGizmo(mode) {
  S.gizmo.mode = mode;
  for (const b of document.querySelectorAll('#gizmo-seg button')) b.setAttribute('aria-checked', String(b.dataset.gizmo === mode));
  markDirty();
}
for (const b of document.querySelectorAll('#gizmo-seg button')) b.addEventListener('click', () => setGizmo(b.dataset.gizmo));
$('#undo-btn').addEventListener('click', () => history('undo'));
$('#redo-btn').addEventListener('click', () => history('redo'));
$('#render-btn').addEventListener('click', renderPhotoreal);
$('#frame-btn').addEventListener('click', frameSelection);
$('#reset-btn').addEventListener('click', () => {
  const c = S.state.camera;
  S.cam.setFromEyeTarget(c.eye, c.target, c.fov);
  hideFrame();
  markDirty();
  schedulePreview();
});
$('#tree-search').addEventListener('input', renderTree);
$('#scrubber').addEventListener('input', e => scrubTo(+e.target.value));
$('#play-btn').addEventListener('click', () => togglePlay());
$('#key-btn').addEventListener('click', () => commitEdit({ target: 'keyframe', name: S.selected, time: +$('#scrubber').value }));
for (const b of document.querySelectorAll('[data-tab-btn]')) {
  b.addEventListener('click', () => {
    document.body.dataset.tab = b.dataset.tabBtn;
    for (const o of document.querySelectorAll('[data-tab-btn]')) o.setAttribute('aria-pressed', String(o === b));
  });
}
window.addEventListener('keydown', e => {
  const typing = e.target.closest?.('input, select, textarea') && e.target.type !== 'range';
  const mod = e.ctrlKey || e.metaKey;
  if (mod && e.key.toLowerCase() === 'z') { e.preventDefault(); history(e.shiftKey ? 'redo' : 'undo'); return; }
  if (mod && e.key.toLowerCase() === 'y') { e.preventDefault(); history('redo'); return; }
  if (typing || mod || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === 'w') setGizmo('translate');
  else if (k === 'e') setGizmo('rotate');
  else if (k === 'r') setGizmo('scale');
  else if (k === 'f') frameSelection();
  else if (k === 'escape') { select(null); closeCompare(); }
  else if (k === ' ' && !e.target.closest('button')) { e.preventDefault(); togglePlay(); }
});
new ResizeObserver(() => { markDirty(); hideFrame(); schedulePreview(250); }).observe(ui.vp);

// ------------------------------------------------------------------ deep links
// ?select=<part>&tab=inspector&gizmo=rotate&mode=fast&render=photoreal
async function applyDeepLink() {
  const q = new URLSearchParams(location.search);
  const mode = q.get('mode');
  if (mode && ['pbr', 'pathtrace', 'fast'].includes(mode)) {
    const b = document.querySelector(`#mode-seg [data-mode="${mode}"]`);
    if (b && !b.disabled) setMode(mode);
  }
  const giz = q.get('gizmo');
  if (giz && ['translate', 'rotate', 'scale'].includes(giz)) setGizmo(giz);
  const part = q.get('select');
  if (part && S.state.parts[part]) select(part, true);
  const tab = q.get('tab');
  if (tab === 'inspector' || tab === 'scene') document.querySelector(`[data-tab-btn="${tab}"]`)?.click();
  if (q.get('render') === 'photoreal') await renderPhotoreal();
}

// ------------------------------------------------------------------ boot
(async () => {
  try {
    await initBackends();
    await refresh();
    await applyDeepLink();
  } catch (err) {
    toast(err.message || String(err));
  }
  requestAnimationFrame(frame);
})();
