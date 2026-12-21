// WebGPU viewport. Uses the runtime's own shaders and ABI v1 packers, served by
// editor/server.py from /runtime/webgpu/. Device, pipelines and buffers stay alive
// across edits; only dirty instance/material ranges are rewritten.
import {
  STRUCT_SIZES,
  packInstance,
  packMaterial,
  packLight,
  packCamera,
  packFilmHeader,
  packBvhNodes,
  packBvhHeaders,
  packTriangles,
  buildSceneBvh,
} from '/runtime/webgpu/scene_pack.mjs';
import { trs, norm } from './math.js';

const BLIT_WGSL = `
@group(0) @binding(0) var<storage, read> px: array<u32>;
@group(0) @binding(1) var<uniform> dims: vec4u;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(p[i], 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let x = min(u32(pos.x), dims.x - 1u);
  let y = min(u32(pos.y), dims.y - 1u);
  let v = px[y * dims.x + x];
  return vec4f(f32(v & 255u), f32((v >> 8u) & 255u), f32((v >> 16u) & 255u), 255.0) / 255.0;
}`;

const USAGE_STORAGE = () => GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;

export async function probeWebGPU() {
  if (!('gpu' in navigator) || !navigator.gpu) return { ok: false, reason: 'navigator.gpu is not available' };
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return { ok: false, reason: 'no WebGPU adapter' };
    const info = adapter.info || {};
    const label = [info.vendor, info.architecture || info.device, info.description].filter(Boolean).join(' ') || 'adapter';
    const software = /swiftshader|llvmpipe|software|lavapipe/i.test(label) || adapter.isFallbackAdapter === true;
    return { ok: true, adapter, label, software };
  } catch (err) {
    return { ok: false, reason: String(err && err.message || err) };
  }
}

export class GpuRenderer {
  constructor(canvas, probe) {
    this.canvas = canvas;
    this.adapter = probe.adapter;
    this.label = probe.label;
    this.software = probe.software;
    this.buffers = {};
    this.caps = {};
    this.meshes = new Map(); // key -> { geomId, firstIndex, indexCount, baseVertex, verts }
    this.mode = 'pbr';
    this.spp = 0;
    this.frameMs = 0;
    this.bvhDirty = true;
    this.width = 0;
    this.height = 0;
    this.stats = { device_inits: 0, pipeline_compiles: 0, uploads: 0 };
  }

  async init() {
    this.device = await this.adapter.requestDevice();
    this.stats.device_inits++;
    this.device.lost.then(info => { this.lost = info?.message || 'device lost'; });
    this.ctx = this.canvas.getContext('webgpu');
    this.ctx.configure({ device: this.device, format: 'rgba8unorm', alphaMode: 'opaque' });
    const [rasterSrc, traceSrc] = await Promise.all([
      fetch('/runtime/webgpu/pbr_raster.wgsl').then(r => r.text()),
      fetch('/runtime/webgpu/pathtrace.wgsl').then(r => r.text()),
    ]);
    const d = this.device;
    const raster = d.createShaderModule({ label: 'prisma_pbr_raster', code: rasterSrc });
    const trace = d.createShaderModule({ label: 'prisma_pathtrace', code: traceSrc });
    const blit = d.createShaderModule({ label: 'editor_blit', code: BLIT_WGSL });
    this.rasterPipeline = await d.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {
        module: raster,
        entryPoint: 'vs_main',
        buffers: [
          { arrayStride: 24, stepMode: 'vertex', attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' }] },
          { arrayStride: 4, stepMode: 'instance', attributes: [{ shaderLocation: 2, offset: 0, format: 'uint32' }] },
        ],
      },
      fragment: { module: raster, entryPoint: 'fs_main', targets: [{ format: 'rgba8unorm' }, { format: 'r32uint' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });
    this.tracePipeline = await d.createComputePipelineAsync({ layout: 'auto', compute: { module: trace, entryPoint: 'trace_main' } });
    this.tonemapPipeline = await d.createComputePipelineAsync({ layout: 'auto', compute: { module: trace, entryPoint: 'tonemap_main' } });
    this.blitPipeline = await d.createRenderPipelineAsync({
      layout: 'auto',
      vertex: { module: blit, entryPoint: 'vs' },
      fragment: { module: blit, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list' },
    });
    this.stats.pipeline_compiles++;
    this.buffers.camera = d.createBuffer({ size: STRUCT_SIZES.camera, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.buffers.film = d.createBuffer({ size: STRUCT_SIZES.filmHeader, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.buffers.counts = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.buffers.dims = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.#writeLights();
  }

  #ensure(name, bytes, usage) {
    const size = Math.max(256, Math.ceil(bytes / 256) * 256);
    if (this.buffers[name] && this.caps[name] >= size) return false;
    this.buffers[name]?.destroy();
    const grown = Math.max(size, Math.ceil((this.caps[name] || 0) * 1.5 / 256) * 256);
    this.buffers[name] = this.device.createBuffer({ size: grown, usage });
    this.caps[name] = grown;
    this.groupsDirty = true;
    return true;
  }

  #writeLights() {
    const toLight = [
      { d: norm([-0.55, 0.78, 0.42]), rad: [2.7, 2.6, 2.45] },
      { d: norm([0.7, 0.35, -0.3]), rad: [0.75, 0.85, 1.0] },
      { d: norm([0.1, 0.5, -0.9]), rad: [1.1, 1.1, 1.2] },
    ];
    const bytes = new Uint8Array(STRUCT_SIZES.light * toLight.length);
    toLight.forEach((l, i) => packLight({ id: i + 1, type: 'directional', direction: l.d.map(c => -c), radiance: l.rad, gain: 1 }, bytes, i * STRUCT_SIZES.light));
    this.#ensure('lights', bytes.byteLength, USAGE_STORAGE());
    this.device.queue.writeBuffer(this.buffers.lights, 0, bytes);
    this.lightCount = toLight.length;
  }

  // meshes: Map key -> { positions: Float32Array, normals: Float32Array, indices: Uint32Array }
  setMeshes(meshes) {
    const keys = [...meshes.keys()];
    let vcount = 0, icount = 0;
    for (const k of keys) { vcount += meshes.get(k).positions.length / 3; icount += meshes.get(k).indices.length; }
    const verts = new Float32Array(vcount * 6);
    const idx = new Uint32Array(icount);
    let vo = 0, io = 0, gid = 1;
    this.meshes.clear();
    this.geometries = [];
    for (const k of keys) {
      const m = meshes.get(k);
      const n = m.positions.length / 3;
      const local = new Float32Array(n * 6);
      for (let i = 0; i < n; i++) {
        local[i * 6] = m.positions[i * 3]; local[i * 6 + 1] = m.positions[i * 3 + 1]; local[i * 6 + 2] = m.positions[i * 3 + 2];
        local[i * 6 + 3] = m.normals[i * 3]; local[i * 6 + 4] = m.normals[i * 3 + 1]; local[i * 6 + 5] = m.normals[i * 3 + 2];
      }
      verts.set(local, vo * 6);
      idx.set(m.indices, io);
      this.meshes.set(k, { geomId: gid, firstIndex: io, indexCount: m.indices.length, baseVertex: vo });
      this.geometries.push({ id: gid, vertices: local, indices: m.indices });
      vo += n; io += m.indices.length; gid++;
    }
    this.#ensure('vertices', verts.byteLength, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    this.#ensure('indices', idx.byteLength, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST);
    this.device.queue.writeBuffer(this.buffers.vertices, 0, verts);
    this.device.queue.writeBuffer(this.buffers.indices, 0, idx);
    this.stats.uploads++;
    this.bvhDirty = true;
    this.spp = 0;
  }

  // objects: [{ id, shape, matSlot, pos, quat, scale, unit, visible }], materials: [openpbr record]
  setScene(objects, materials, viewScale) {
    this.viewScale = viewScale;
    const vs = viewScale;
    const order = [...objects].filter(o => this.meshes.has(o.shape)).sort((a, b) => this.meshes.get(a.shape).geomId - this.meshes.get(b.shape).geomId);
    this.instances = order.map(o => ({
      id: o.id,
      geometry_id: this.meshes.get(o.shape).geomId,
      material_id: o.matSlot,
      visible: o.visible,
      transform: Array.from(trs(o.pos.map(c => c * vs), o.quat, o.scale.map(c => c * o.unit * vs))),
    }));
    const inst = new Uint8Array(STRUCT_SIZES.instance * Math.max(1, this.instances.length));
    this.instances.forEach((it, i) => packInstance(it, inst, i * STRUCT_SIZES.instance));
    const slots = new Uint32Array(Math.max(1, this.instances.length));
    this.batches = [];
    let cur = null;
    this.instances.forEach((it, i) => {
      slots[i] = i;
      if (!cur || cur.geomId !== it.geometry_id) {
        const m = [...this.meshes.values()].find(v => v.geomId === it.geometry_id);
        cur = { geomId: it.geometry_id, firstIndex: m.firstIndex, indexCount: m.indexCount, baseVertex: m.baseVertex, firstInstance: i, instanceCount: 0 };
        this.batches.push(cur);
      }
      cur.instanceCount++;
    });
    const mats = new Uint8Array(STRUCT_SIZES.material * Math.max(1, materials.length));
    materials.forEach((m, i) => packMaterial(m, mats, i * STRUCT_SIZES.material));
    this.#ensure('instances', inst.byteLength, USAGE_STORAGE());
    this.#ensure('instSlots', slots.byteLength, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    this.#ensure('materials', mats.byteLength, USAGE_STORAGE());
    this.device.queue.writeBuffer(this.buffers.instances, 0, inst);
    this.device.queue.writeBuffer(this.buffers.instSlots, 0, slots);
    this.device.queue.writeBuffer(this.buffers.materials, 0, mats);
    this.instCount = this.instances.length;
    this.matCount = materials.length;
    this.bvhDirty = true;
    this.spp = 0;
  }

  #buildBvh() {
    const scene = { geometries: this.geometries, instances: this.instances.map(i => ({ ...i })) };
    const bvh = buildSceneBvh(scene);
    const inst = new Uint8Array(STRUCT_SIZES.instance * Math.max(1, scene.instances.length));
    scene.instances.forEach((it, i) => packInstance(it, inst, i * STRUCT_SIZES.instance));
    this.device.queue.writeBuffer(this.buffers.instances, 0, inst);
    const nodes = packBvhNodes(bvh.bvhNodes);
    const headers = packBvhHeaders(bvh.blasHeaders);
    const tris = packTriangles(bvh.triangles);
    this.#ensure('bvhNodes', nodes.byteLength, USAGE_STORAGE());
    this.#ensure('blasHeaders', headers.byteLength, USAGE_STORAGE());
    this.#ensure('triangles', tris.byteLength, USAGE_STORAGE());
    this.device.queue.writeBuffer(this.buffers.bvhNodes, 0, nodes);
    this.device.queue.writeBuffer(this.buffers.blasHeaders, 0, headers);
    this.device.queue.writeBuffer(this.buffers.triangles, 0, tris);
    this.bvhDirty = false;
  }

  #targets(w, h) {
    if (this.width === w && this.height === h && this.pickTex) return;
    this.width = w; this.height = h;
    this.canvas.width = w; this.canvas.height = h;
    this.pickTex?.destroy(); this.depthTex?.destroy();
    this.pickTex = this.device.createTexture({ size: [w, h], format: 'r32uint', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    this.depthTex = this.device.createTexture({ size: [w, h], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT });
    this.#ensure('accum', w * h * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.#ensure('pickIds', w * h * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.#ensure('display', w * h * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.device.queue.writeBuffer(this.buffers.dims, 0, new Uint32Array([w, h, 0, 0]));
    this.groupsDirty = true;
    this.spp = 0;
  }

  #groups() {
    if (!this.groupsDirty) return;
    const d = this.device, b = this.buffers;
    const common = [
      { binding: 0, resource: { buffer: b.camera } },
      { binding: 1, resource: { buffer: b.film } },
      { binding: 2, resource: { buffer: b.counts } },
      { binding: 3, resource: { buffer: b.instances } },
      { binding: 4, resource: { buffer: b.materials } },
      { binding: 5, resource: { buffer: b.lights } },
    ];
    this.rasterGroup = d.createBindGroup({ layout: this.rasterPipeline.getBindGroupLayout(0), entries: common });
    if (b.bvhNodes) {
      this.traceGroup = d.createBindGroup({
        layout: this.tracePipeline.getBindGroupLayout(0),
        entries: [
          ...common,
          { binding: 6, resource: { buffer: b.bvhNodes } },
          { binding: 7, resource: { buffer: b.blasHeaders } },
          { binding: 8, resource: { buffer: b.triangles } },
          { binding: 9, resource: { buffer: b.accum } },
          { binding: 10, resource: { buffer: b.pickIds } },
        ],
      });
      this.tonemapGroup = d.createBindGroup({
        layout: this.tonemapPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 1, resource: { buffer: b.film } },
          { binding: 9, resource: { buffer: b.accum } },
          { binding: 11, resource: { buffer: b.display } },
        ],
      });
    }
    this.blitGroup = d.createBindGroup({
      layout: this.blitPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: b.display } }, { binding: 1, resource: { buffer: b.dims } }],
    });
    this.groupsDirty = false;
  }

  resetAccumulation() { this.spp = 0; }

  // cam: { eye, target, fov } in scene mm. Returns frame info.
  render(cam, w, h, mode) {
    if (!this.instCount) return null;
    const t0 = performance.now();
    this.#targets(w, h);
    const vs = this.viewScale;
    if (mode === 'pathtrace' && this.bvhDirty) this.#buildBvh();
    this.#groups();
    const camKey = cam.eye.join() + cam.target.join() + cam.fov + mode;
    if (camKey !== this.camKey) { this.camKey = camKey; this.spp = 0; }
    this.device.queue.writeBuffer(this.buffers.camera, 0, packCamera({ eye: cam.eye.map(c => c * vs), target: cam.target.map(c => c * vs), fov_deg: cam.fov }, w, h, this.spp));
    const enc = this.device.createCommandEncoder();
    if (mode === 'pathtrace') {
      const start = this.spp, end = start + 1;
      this.device.queue.writeBuffer(this.buffers.film, 0, packFilmHeader({ width: w, height: h, exposure_ev: 0 }, start, end, 7, start));
      this.device.queue.writeBuffer(this.buffers.counts, 0, new Uint32Array([this.instCount, this.matCount, this.lightCount, 4]));
      let pass = enc.beginComputePass();
      pass.setPipeline(this.tracePipeline);
      pass.setBindGroup(0, this.traceGroup);
      pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
      pass.setPipeline(this.tonemapPipeline);
      pass.setBindGroup(0, this.tonemapGroup);
      pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
      pass.end();
      const rp = enc.beginRenderPass({ colorAttachments: [{ view: this.ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
      rp.setPipeline(this.blitPipeline);
      rp.setBindGroup(0, this.blitGroup);
      rp.draw(3);
      rp.end();
      this.spp = end;
    } else {
      this.device.queue.writeBuffer(this.buffers.film, 0, packFilmHeader({ width: w, height: h, exposure_ev: 0 }, 0, 1));
      this.device.queue.writeBuffer(this.buffers.counts, 0, new Uint32Array([this.instCount, this.matCount, this.lightCount, 3]));
      const rp = enc.beginRenderPass({
        colorAttachments: [
          { view: this.ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0.07, g: 0.08, b: 0.095, a: 1 } },
          { view: this.pickTex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 0 } },
        ],
        depthStencilAttachment: { view: this.depthTex.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
      });
      rp.setPipeline(this.rasterPipeline);
      rp.setBindGroup(0, this.rasterGroup);
      rp.setVertexBuffer(0, this.buffers.vertices);
      rp.setVertexBuffer(1, this.buffers.instSlots);
      rp.setIndexBuffer(this.buffers.indices, 'uint32');
      for (const b of this.batches) rp.drawIndexed(b.indexCount, b.instanceCount, b.firstIndex, b.baseVertex, b.firstInstance);
      rp.end();
    }
    this.device.queue.submit([enc.finish()]);
    this.frameMs = performance.now() - t0;
    return { mode, spp: this.spp, ms: this.frameMs };
  }

  // MRT InstanceId readback at device pixel (x, y). Raster mode only.
  async pickAt(x, y) {
    if (!this.pickTex) return 0;
    const buf = this.device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: this.pickTex, origin: { x: Math.max(0, Math.min(this.width - 1, x)), y: Math.max(0, Math.min(this.height - 1, y)) } }, { buffer: buf, bytesPerRow: 256 }, { width: 1, height: 1 });
    this.device.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const id = new Uint32Array(buf.getMappedRange())[0];
    buf.unmap();
    buf.destroy();
    return id;
  }
}
