#!/usr/bin/env node
// Prisma Engine v2 persistent WebGPU runtime daemon (JSONL stdin/stdout).
// Keeps GPUAdapter, GPUDevice, compiled WGSL modules, render/compute pipelines,
// and persistent scene/accumulation buffers alive across edits.
// Supports Node `webgpu` (Dawn) or headless Chromium WebGPU (--browser-webgpu).
// Software adapters are rejected unless --allow-software is explicitly passed.

import { createHash } from 'node:crypto';
import { existsSync, readFileSync, writeFileSync, mkdtempSync, rmSync } from 'node:fs';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import {
  AOV,
  STRUCT_SIZES,
  SceneMirror,
  buildSyntheticScene,
  encodePng,
  packCamera,
  packFilmHeader,
} from './scene_pack.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(HERE, '../..');
const PBR_WGSL = readFileSync(join(HERE, 'pbr_raster.wgsl'), 'utf8');
const PATHTRACE_WGSL = readFileSync(join(HERE, 'pathtrace.wgsl'), 'utf8');

const roundMs = t0 => Math.round((performance.now() - t0) * 1000) / 1000;
const align256 = n => (n + 255) & ~255;

export function isSoftwareAdapter(info = {}) {
  return Boolean(info.isFallbackAdapter) || /swiftshader|llvmpipe|lavapipe|software/i.test(
    [info.description, info.vendor, info.architecture, info.device].filter(Boolean).join(' '),
  );
}

function normalizeAdapterInfo(info = {}) {
  return {
    vendor: String(info.vendor ?? ''),
    architecture: String(info.architecture ?? ''),
    device: String(info.device ?? ''),
    description: String(info.description ?? ''),
    isFallbackAdapter: Boolean(info.isFallbackAdapter),
  };
}

function summarizeRgba(rgba) {
  const hash = createHash('sha256').update(rgba).digest('hex');
  const pxCount = Math.max(1, rgba.byteLength >> 2);
  let sr = 0, sg = 0, sb = 0, peak = 0;
  for (let i = 0; i < rgba.byteLength; i += 4) {
    const r = rgba[i], g = rgba[i + 1], b = rgba[i + 2];
    sr += r; sg += g; sb += b;
    const m = Math.max(r, g, b);
    if (m > peak) peak = m;
  }
  return {
    sha256: hash,
    mean_rgb: [
      Math.round((sr / pxCount) * 100) / 100,
      Math.round((sg / pxCount) * 100) / 100,
      Math.round((sb / pxCount) * 100) / 100,
    ],
    peak_u8: peak,
  };
}

// ---------- In-process WebGPU runtime (works with Dawn `webgpu` or any WebGPU impl) ----------

export class PersistentWebGpuRuntime {
  constructor({ allowSoftware = false, backend = 'auto', gpuProvider = null, bufferUsage = null, mapMode = null } = {}) {
    this.allowSoftware = Boolean(allowSoftware);
    this.backend = backend;
    this.gpuProvider = gpuProvider;
    this.usage = bufferUsage;
    this.mapMode = mapMode;
    this.runtimeKind = 'node-webgpu';

    this.adapter = null;
    this.device = null;
    this.adapterInfo = null;
    this.isSoftware = false;
    this.pbrModule = null;
    this.ptModule = null;
    this.renderPipeline = null;
    this.tracePipeline = null;
    this.tonemapPipeline = null;

    this.scene = new SceneMirror();
    this.buffers = {};
    this.textures = {};
    this.capacities = {};
    this.geoBatches = [];
    this.bindGroups = { raster: null, trace: null, tonemap: null };

    this.width = 0;
    this.height = 0;
    this.accumSpp = 0;
    this.accumDirty = true;
    this.lastMode = 'raster';
    this.lastRgba = null;
    this.lastPick = null;

    this.deviceInitCount = 0;
    this.pipelineCompileCount = 0;
    this.coldInitMs = 0;
    this.pipelineCompileMs = 0;
    this.uploadMs = 0;
    this.lastUploadBytes = 0;
    this.totalUploadBytes = 0;
    this.dirtyPatchCount = 0;
    this.rasterFrameMs = null;
    this.pathtraceFrameMs = null;
    this.lastFrameMs = null;
    this.reusedDevice = false;
    this.reusedPipelines = false;
  }

  async init() {
    if (this.device) {
      this.reusedDevice = true;
      this.reusedPipelines = true;
      return this.#initPayload();
    }
    const t0 = performance.now();
    const { gpu, usage, mapMode } = this.gpuProvider
      ? { gpu: this.gpuProvider, usage: this.usage, mapMode: this.mapMode }
      : await this.#loadNodeWebGpu();

    // Dawn's instance must outlive its adapter, queues and pending native callbacks.
    this.instance = gpu;
    this.usage = usage;
    this.mapMode = mapMode;
    this.adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!this.adapter) {
      throw new Error('No WebGPU adapter available');
    }
    this.adapterInfo = normalizeAdapterInfo(this.adapter.info);
    this.isSoftware = isSoftwareAdapter(this.adapterInfo);
    if (this.isSoftware && !this.allowSoftware) {
      throw new Error(
        `Software adapter rejected (${this.adapterInfo.description || this.adapterInfo.architecture || 'fallback'}): pass --allow-software for validation only`,
      );
    }

    this.device = await this.adapter.requestDevice();
    this.deviceInitCount += 1;
    this.coldInitMs = roundMs(t0);

    const tc = performance.now();
    this.pbrModule = this.device.createShaderModule({ label: 'prisma_pbr_raster', code: PBR_WGSL });
    this.ptModule = this.device.createShaderModule({ label: 'prisma_pathtrace', code: PATHTRACE_WGSL });

    this.renderPipeline = await this.device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {
        module: this.pbrModule,
        entryPoint: 'vs_main',
        buffers: [
          {
            arrayStride: 24,
            stepMode: 'vertex',
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' },
              { shaderLocation: 1, offset: 12, format: 'float32x3' },
            ],
          },
          {
            arrayStride: 4,
            stepMode: 'instance',
            attributes: [{ shaderLocation: 2, offset: 0, format: 'uint32' }],
          },
        ],
      },
      fragment: {
        module: this.pbrModule,
        entryPoint: 'fs_main',
        targets: [{ format: 'rgba8unorm' }, { format: 'r32uint' }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });

    this.tracePipeline = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: this.ptModule, entryPoint: 'trace_main' },
    });
    this.tonemapPipeline = await this.device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module: this.ptModule, entryPoint: 'tonemap_main' },
    });

    this.pipelineCompileCount += 1;
    this.pipelineCompileMs = roundMs(tc);
    this.#ensureUniformBuffers();
    return this.#initPayload();
  }

  async #loadNodeWebGpu() {
    const candidates = [
      join(REPO_ROOT, 'examples/compute/package.json'),
      import.meta.url,
    ];
    let mod = null;
    for (const anchor of candidates) {
      if (anchor !== import.meta.url && !existsSync(anchor)) continue;
      try {
        const req = createRequire(anchor);
        mod = req('webgpu');
        break;
      } catch {
        // try next candidate
      }
    }
    if (!mod) {
      throw new Error('Node webgpu (Dawn) package is not installed locally; install examples/compute dependencies or pass --browser-webgpu');
    }
    const chosen = this.backend === 'auto'
      ? (process.platform === 'darwin' ? 'metal' : (process.platform === 'win32' ? 'd3d12' : 'vulkan'))
      : this.backend;
    this.backend = chosen;
    const gpu = mod.create([`backend=${chosen}`]);
    return {
      gpu,
      usage: mod.globals.GPUBufferUsage,
      mapMode: mod.globals.GPUMapMode,
    };
  }

  #initPayload() {
    return {
      ok: true,
      runtime: this.runtimeKind,
      backend: this.backend,
      adapter_info: this.adapterInfo,
      is_software_adapter: this.isSoftware,
      timing_valid_for_hardware: !this.isSoftware,
      cold_init_ms: this.coldInitMs,
      pipeline_compile_ms: this.pipelineCompileMs,
      device_init_count: this.deviceInitCount,
      pipeline_compile_count: this.pipelineCompileCount,
      reused_device: this.reusedDevice,
      reused_pipelines: this.reusedPipelines,
    };
  }

  #ensureUniformBuffers() {
    const U = this.usage;
    if (!this.buffers.camera) {
      this.buffers.camera = this.device.createBuffer({ size: STRUCT_SIZES.camera, usage: U.UNIFORM | U.COPY_DST });
      this.buffers.film = this.device.createBuffer({ size: STRUCT_SIZES.filmHeader, usage: U.UNIFORM | U.COPY_DST });
      this.buffers.counts = this.device.createBuffer({ size: 16, usage: U.UNIFORM | U.COPY_DST });
    }
  }

  #ensureStorageBuffer(name, byteLength, extraUsage = 0) {
    const minBytes = Math.max(16, align256(byteLength));
    const current = this.capacities[name] ?? 0;
    if (this.buffers[name] && current >= minBytes) {
      return false;
    }
    if (this.buffers[name]) this.buffers[name].destroy?.();
    const grown = Math.max(minBytes, Math.ceil(current * 1.5));
    this.buffers[name] = this.device.createBuffer({
      size: grown,
      usage: this.usage.STORAGE | this.usage.COPY_DST | extraUsage,
    });
    this.capacities[name] = grown;
    return true;
  }

  #ensureVertexBuffer(name, byteLength) {
    const minBytes = Math.max(16, byteLength);
    if (this.buffers[name] && (this.capacities[name] ?? 0) >= minBytes) {
      return false;
    }
    if (this.buffers[name]) this.buffers[name].destroy?.();
    this.buffers[name] = this.device.createBuffer({
      size: minBytes,
      usage: this.usage.VERTEX | this.usage.COPY_DST,
    });
    this.capacities[name] = minBytes;
    return true;
  }

  #ensureIndexBuffer(name, byteLength) {
    const minBytes = Math.max(16, byteLength);
    if (this.buffers[name] && (this.capacities[name] ?? 0) >= minBytes) {
      return false;
    }
    if (this.buffers[name]) this.buffers[name].destroy?.();
    this.buffers[name] = this.device.createBuffer({
      size: minBytes,
      usage: this.usage.INDEX | this.usage.COPY_DST,
    });
    this.capacities[name] = minBytes;
    return true;
  }

  #ensureTargets(width, height) {
    if (this.width === width && this.height === height && this.textures.color) return false;
    this.textures.color?.destroy?.();
    this.textures.pick?.destroy?.();
    this.textures.depth?.destroy?.();
    this.width = width;
    this.height = height;
    const texUsage = (globalThis.GPUTextureUsage?.RENDER_ATTACHMENT ?? 16) | (globalThis.GPUTextureUsage?.COPY_SRC ?? 1);
    this.textures.color = this.device.createTexture({
      size: { width, height },
      format: 'rgba8unorm',
      usage: texUsage,
    });
    this.textures.pick = this.device.createTexture({
      size: { width, height },
      format: 'r32uint',
      usage: texUsage,
    });
    this.textures.depth = this.device.createTexture({
      size: { width, height },
      format: 'depth24plus',
      usage: globalThis.GPUTextureUsage?.RENDER_ATTACHMENT ?? 16,
    });
    const pixels = width * height;
    const changed =
      this.#ensureStorageBuffer('accum', pixels * 16, this.usage.COPY_SRC) |
      this.#ensureStorageBuffer('pickIds', pixels * 4, this.usage.COPY_SRC) |
      this.#ensureStorageBuffer('displayRgba', pixels * 4, this.usage.COPY_SRC);
    if (changed) this.#rebuildBindGroups();
    this.accumSpp = 0;
    this.accumDirty = true;
    return true;
  }

  #rebuildBindGroups() {
    if (!this.buffers.instances || !this.buffers.accum) return;
    this.bindGroups.raster = this.device.createBindGroup({
      layout: this.renderPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.buffers.camera } },
        { binding: 1, resource: { buffer: this.buffers.film } },
        { binding: 2, resource: { buffer: this.buffers.counts } },
        { binding: 3, resource: { buffer: this.buffers.instances } },
        { binding: 4, resource: { buffer: this.buffers.materials } },
        { binding: 5, resource: { buffer: this.buffers.lights } },
      ],
    });
    this.bindGroups.trace = this.device.createBindGroup({
      layout: this.tracePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.buffers.camera } },
        { binding: 1, resource: { buffer: this.buffers.film } },
        { binding: 2, resource: { buffer: this.buffers.counts } },
        { binding: 3, resource: { buffer: this.buffers.instances } },
        { binding: 4, resource: { buffer: this.buffers.materials } },
        { binding: 5, resource: { buffer: this.buffers.lights } },
        { binding: 6, resource: { buffer: this.buffers.bvhNodes } },
        { binding: 7, resource: { buffer: this.buffers.blasHeaders } },
        { binding: 8, resource: { buffer: this.buffers.triangles } },
        { binding: 9, resource: { buffer: this.buffers.accum } },
        { binding: 10, resource: { buffer: this.buffers.pickIds } },
      ],
    });
    this.bindGroups.tonemap = this.device.createBindGroup({
      layout: this.tonemapPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 1, resource: { buffer: this.buffers.film } },
        { binding: 9, resource: { buffer: this.buffers.accum } },
        { binding: 11, resource: { buffer: this.buffers.displayRgba } },
      ],
    });
  }

  #uploadBytes(buffer, offset, data) {
    this.device.queue.writeBuffer(buffer, offset, data);
    this.lastUploadBytes += data.byteLength;
    this.totalUploadBytes += data.byteLength;
  }

  async loadScene(params = {}) {
    await this.init();
    const t0 = performance.now();
    this.lastUploadBytes = 0;

    let sceneObj = params.scene;
    if (!sceneObj && params.preset === 'synthetic') {
      sceneObj = buildSyntheticScene(params.options ?? {});
    }
    if (params.wire_path) {
      const wireBytes = readFileSync(params.wire_path);
      if (!sceneObj) sceneObj = buildSyntheticScene(params.options ?? {});
      this.scene.load(sceneObj);
      this.scene.ingestWireStream(wireBytes);
    } else if (params.wire_base64) {
      const wireBytes = Buffer.from(params.wire_base64, 'base64');
      if (!sceneObj) sceneObj = buildSyntheticScene(params.options ?? {});
      this.scene.load(sceneObj);
      this.scene.ingestWireStream(wireBytes);
    } else {
      if (!sceneObj) throw new Error('load_scene requires scene, preset:"synthetic", wire_path, or wire_base64');
      this.scene.load(sceneObj);
    }

    const w = params.width ?? this.scene.film.width ?? 512;
    const h = params.height ?? this.scene.film.height ?? 512;
    this.scene.film.width = w;
    this.scene.film.height = h;

    // Pack shared vertex/index buffers and per-geometry instance slot batches.
    const allVerts = [];
    const allIndices = [];
    const geoMap = new Map();
    for (const g of this.scene.geometries) {
      const baseVertex = allVerts.length / 6;
      const firstIndex = allIndices.length;
      for (let i = 0; i < g.vertices.length; i++) allVerts.push(g.vertices[i]);
      for (let i = 0; i < g.indices.length; i++) allIndices.push(g.indices[i]);
      geoMap.set(g.id, { baseVertex, firstIndex, indexCount: g.indices.length, slots: [] });
    }
    this.scene.instances.forEach((inst, slot) => {
      const batch = geoMap.get(inst.geometry_id);
      if (batch) batch.slots.push(slot);
    });
    const instSlots = [];
    this.geoBatches = [];
    for (const [id, batch] of geoMap.entries()) {
      const firstInstance = instSlots.length;
      for (const slot of batch.slots) instSlots.push(slot);
      this.geoBatches.push({
        geometryId: id,
        baseVertex: batch.baseVertex,
        firstIndex: batch.firstIndex,
        indexCount: batch.indexCount,
        firstInstance,
        instanceCount: batch.slots.length,
      });
    }

    const vData = new Float32Array(Math.max(6, allVerts.length));
    vData.set(allVerts);
    const iData = new Uint32Array(Math.max(3, allIndices.length));
    iData.set(allIndices);
    const sData = new Uint32Array(Math.max(1, instSlots.length));
    sData.set(instSlots);

    this.#ensureVertexBuffer('vertices', vData.byteLength);
    this.#ensureIndexBuffer('indices', iData.byteLength);
    this.#ensureVertexBuffer('instSlots', sData.byteLength);

    this.#ensureStorageBuffer('instances', this.scene.instanceBytes.byteLength);
    this.#ensureStorageBuffer('materials', this.scene.materialBytes.byteLength);
    this.#ensureStorageBuffer('lights', this.scene.lightBytes.byteLength);
    this.#ensureStorageBuffer('bvhNodes', this.scene.bvhNodeBytes.byteLength);
    this.#ensureStorageBuffer('blasHeaders', this.scene.blasHeaderBytes.byteLength);
    this.#ensureStorageBuffer('triangles', this.scene.triangleBytes.byteLength);
    this.#ensureTargets(w, h);
    this.#rebuildBindGroups();

    this.#uploadBytes(this.buffers.vertices, 0, new Uint8Array(vData.buffer));
    this.#uploadBytes(this.buffers.indices, 0, new Uint8Array(iData.buffer));
    this.#uploadBytes(this.buffers.instSlots, 0, new Uint8Array(sData.buffer));
    this.#uploadBytes(this.buffers.instances, 0, this.scene.instanceBytes);
    this.#uploadBytes(this.buffers.materials, 0, this.scene.materialBytes);
    this.#uploadBytes(this.buffers.lights, 0, this.scene.lightBytes);
    this.#uploadBytes(this.buffers.bvhNodes, 0, this.scene.bvhNodeBytes);
    this.#uploadBytes(this.buffers.blasHeaders, 0, this.scene.blasHeaderBytes);
    this.#uploadBytes(this.buffers.triangles, 0, this.scene.triangleBytes);

    this.device.queue.writeBuffer(this.buffers.camera, 0, packCamera(this.scene.camera, w, h, 0));
    this.accumSpp = 0;
    this.accumDirty = true;
    this.uploadMs = roundMs(t0);
    return {
      ok: true,
      reused_device: this.reusedDevice,
      reused_pipelines: this.reusedPipelines,
      upload_ms: this.uploadMs,
      last_upload_bytes: this.lastUploadBytes,
      scene_stats: this.scene.stats(),
    };
  }

  async patchInstance(params = {}) {
    await this.init();
    const t0 = performance.now();
    this.lastUploadBytes = 0;
    const patches = Array.isArray(params.instances) ? params.instances : [params];
    let needTlas = false;
    for (const p of patches) {
      const { dirtyBvh } = this.scene.patchInstance(p);
      if (dirtyBvh) needTlas = true;
    }
    const ranges = this.scene.instanceDirty.flush(this.scene.instanceBytes);
    for (const r of ranges) {
      this.#uploadBytes(this.buffers.instances, r.offsetBytes, r.data);
      this.dirtyPatchCount += 1;
    }
    const instanceUploadBytes = this.lastUploadBytes;
    let tlasBytes = 0;
    if (needTlas) {
      const tlasPatch = this.scene.refitTlasOnly();
      if (tlasPatch.data.byteLength > 0) {
        this.#uploadBytes(this.buffers.bvhNodes, tlasPatch.offsetBytes, tlasPatch.data);
        tlasBytes = tlasPatch.data.byteLength;
      }
    }
    this.accumSpp = 0;
    this.accumDirty = true;
    this.uploadMs = roundMs(t0);
    return {
      ok: true,
      patched_count: patches.length,
      dirty_ranges: ranges.length,
      last_upload_bytes: instanceUploadBytes,
      tlas_refit_bytes: tlasBytes,
      total_patch_bytes: instanceUploadBytes + tlasBytes,
      full_instance_buffer_bytes: this.scene.instanceBytes.byteLength,
      upload_ms: this.uploadMs,
      accum_reset: true,
    };
  }

  async patchMaterial(params = {}) {
    await this.init();
    const t0 = performance.now();
    this.lastUploadBytes = 0;
    const patches = Array.isArray(params.materials) ? params.materials : [params];
    for (const p of patches) this.scene.patchMaterial(p);
    const ranges = this.scene.materialDirty.flush(this.scene.materialBytes);
    for (const r of ranges) {
      this.#uploadBytes(this.buffers.materials, r.offsetBytes, r.data);
      this.dirtyPatchCount += 1;
    }
    this.accumSpp = 0;
    this.accumDirty = true;
    this.uploadMs = roundMs(t0);
    return {
      ok: true,
      patched_count: patches.length,
      dirty_ranges: ranges.length,
      last_upload_bytes: this.lastUploadBytes,
      full_material_buffer_bytes: this.scene.materialBytes.byteLength,
      upload_ms: this.uploadMs,
      accum_reset: true,
    };
  }

  async setCamera(params = {}) {
    await this.init();
    const t0 = performance.now();
    this.scene.setCamera(params.camera ?? params);
    const camBytes = packCamera(this.scene.camera, this.width || 512, this.height || 512, 0);
    this.lastUploadBytes = 0;
    this.#uploadBytes(this.buffers.camera, 0, camBytes);
    this.accumSpp = 0;
    this.accumDirty = true;
    this.uploadMs = roundMs(t0);
    return {
      ok: true,
      last_upload_bytes: this.lastUploadBytes,
      upload_ms: this.uploadMs,
      accum_reset: true,
    };
  }

  async renderRaster(params = {}) {
    await this.init();
    const w = params.width ?? this.width;
    const h = params.height ?? this.height;
    this.#ensureTargets(w, h);
    const t0 = performance.now();
    const tonemap = params.tonemap !== false;
    const pick = Boolean(params.pick);

    const counts = new Uint32Array([
      this.scene.instances.length,
      this.scene.materials.length,
      this.scene.lights.length,
      (pick ? 1 : 0) | (tonemap ? 2 : 0),
    ]);
    this.device.queue.writeBuffer(this.buffers.counts, 0, counts);
    this.device.queue.writeBuffer(this.buffers.camera, 0, packCamera(this.scene.camera, w, h, 0));
    this.device.queue.writeBuffer(
      this.buffers.film,
      0,
      packFilmHeader({ ...this.scene.film, width: w, height: h, exposure_ev: params.exposure_ev ?? this.scene.film.exposure_ev ?? 0 }, 0, 1, 0, 0, 0, 0n),
    );

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.textures.color.createView(),
          clearValue: { r: 0.03, g: 0.036, b: 0.052, a: 1.0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
        {
          view: this.textures.pick.createView(),
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
      depthStencilAttachment: {
        view: this.textures.depth.createView(),
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    pass.setPipeline(this.renderPipeline);
    pass.setBindGroup(0, this.bindGroups.raster);
    pass.setVertexBuffer(0, this.buffers.vertices);
    pass.setVertexBuffer(1, this.buffers.instSlots);
    pass.setIndexBuffer(this.buffers.indices, 'uint32');
    for (const batch of this.geoBatches) {
      if (batch.instanceCount > 0) {
        pass.drawIndexed(batch.indexCount, batch.instanceCount, batch.firstIndex, batch.baseVertex, batch.firstInstance);
      }
    }
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    await this.device.queue.onSubmittedWorkDone();

    this.lastMode = 'raster';
    this.rasterFrameMs = roundMs(t0);
    this.lastFrameMs = this.rasterFrameMs;

    let pickSample = null;
    if (pick) {
      const pickArr = await this.#readPickTexture();
      this.lastPick = pickArr;
      const px = Math.min(w - 1, Math.max(0, params.pick_x ?? (w >> 1)));
      const py = Math.min(h - 1, Math.max(0, params.pick_y ?? (h >> 1)));
      let nonZero = 0;
      for (let i = 0; i < pickArr.length; i++) if (pickArr[i] !== 0) nonZero++;
      pickSample = {
        x: px,
        y: py,
        instance_id: pickArr[py * w + px],
        non_zero_pixels: nonZero,
      };
    }

    return {
      ok: true,
      mode: 'raster',
      width: w,
      height: h,
      frame_ms: this.rasterFrameMs,
      is_software_adapter: this.isSoftware,
      timing_valid_for_hardware: !this.isSoftware,
      reused_device: this.deviceInitCount === 1,
      reused_pipelines: this.pipelineCompileCount === 1,
      pick: pickSample,
    };
  }

  async renderPathtrace(params = {}) {
    await this.init();
    const w = params.width ?? this.width;
    const h = params.height ?? this.height;
    this.#ensureTargets(w, h);
    const deltaSpp = Math.max(1, params.delta_spp ?? 1);
    const autoReset = Boolean(params.reset || this.accumDirty);
    const startSpp = autoReset ? 0 : this.accumSpp;
    const endSpp = startSpp + deltaSpp;
    const seed = params.seed ?? 0;
    const maxBounces = Math.max(1, params.max_bounces ?? 4);
    const maxLum = params.max_sample_luminance ?? this.scene.film.max_sample_luminance ?? 0;
    const exposureEv = params.exposure_ev ?? this.scene.film.exposure_ev ?? 0;

    const t0 = performance.now();
    const counts = new Uint32Array([
      this.scene.instances.length,
      this.scene.materials.length,
      this.scene.lights.length,
      maxBounces,
    ]);
    this.device.queue.writeBuffer(this.buffers.counts, 0, counts);
    this.device.queue.writeBuffer(this.buffers.camera, 0, packCamera(this.scene.camera, w, h, 0));
    this.device.queue.writeBuffer(
      this.buffers.film,
      0,
      packFilmHeader(
        { ...this.scene.film, width: w, height: h, target_spp: endSpp, exposure_ev: exposureEv, max_sample_luminance: maxLum, aovs: AOV.BEAUTY | AOV.INSTANCE_ID },
        startSpp,
        endSpp,
        seed,
        0,
        0,
        BigInt(endSpp) * BigInt(w * h),
      ),
    );

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.tracePipeline);
    pass.setBindGroup(0, this.bindGroups.trace);
    pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    await this.device.queue.onSubmittedWorkDone();

    this.accumSpp = endSpp;
    this.accumDirty = false;
    this.lastMode = 'pathtrace';
    this.pathtraceFrameMs = roundMs(t0);
    this.lastFrameMs = this.pathtraceFrameMs;
    return {
      ok: true,
      mode: 'pathtrace',
      width: w,
      height: h,
      start_spp: startSpp,
      end_spp: endSpp,
      delta_spp: deltaSpp,
      accum_spp: this.accumSpp,
      auto_reset: autoReset,
      frame_ms: this.pathtraceFrameMs,
      is_software_adapter: this.isSoftware,
      timing_valid_for_hardware: !this.isSoftware,
      reused_device: this.deviceInitCount === 1,
      reused_pipelines: this.pipelineCompileCount === 1,
    };
  }

  async #readPickTexture() {
    const rowBytes = align256(this.width * 4);
    const totalBytes = rowBytes * this.height;
    const staging = this.device.createBuffer({
      size: totalBytes,
      usage: this.usage.COPY_DST | this.usage.MAP_READ,
    });
    const encoder = this.device.createCommandEncoder();
    encoder.copyTextureToBuffer(
      { texture: this.textures.pick },
      { buffer: staging, bytesPerRow: rowBytes, rowsPerImage: this.height },
      { width: this.width, height: this.height, depthOrArrayLayers: 1 },
    );
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(this.mapMode.READ);
    const src = new Uint8Array(staging.getMappedRange());
    const out = new Uint32Array(this.width * this.height);
    for (let y = 0; y < this.height; y++) {
      const slice = new Uint32Array(src.buffer, src.byteOffset + y * rowBytes, this.width);
      out.set(slice, y * this.width);
    }
    staging.unmap();
    staging.destroy?.();
    return out;
  }

  async readbackRgba(params = {}) {
    await this.init();
    const mode = params.mode ?? this.lastMode;
    const w = this.width;
    const h = this.height;
    if (!w || !h) throw new Error('No rendered frame available');
    let rgba;

    if (mode === 'pathtrace') {
      const encoder = this.device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.tonemapPipeline);
      pass.setBindGroup(0, this.bindGroups.tonemap);
      pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
      pass.end();
      const byteLen = w * h * 4;
      const staging = this.device.createBuffer({
        size: byteLen,
        usage: this.usage.COPY_DST | this.usage.MAP_READ,
      });
      encoder.copyBufferToBuffer(this.buffers.displayRgba, 0, staging, 0, byteLen);
      this.device.queue.submit([encoder.finish()]);
      await staging.mapAsync(this.mapMode.READ);
      rgba = new Uint8Array(staging.getMappedRange()).slice();
      staging.unmap();
      staging.destroy?.();
    } else {
      const rowBytes = align256(w * 4);
      const totalBytes = rowBytes * h;
      const staging = this.device.createBuffer({
        size: totalBytes,
        usage: this.usage.COPY_DST | this.usage.MAP_READ,
      });
      const encoder = this.device.createCommandEncoder();
      encoder.copyTextureToBuffer(
        { texture: this.textures.color },
        { buffer: staging, bytesPerRow: rowBytes, rowsPerImage: h },
        { width: w, height: h, depthOrArrayLayers: 1 },
      );
      this.device.queue.submit([encoder.finish()]);
      await staging.mapAsync(this.mapMode.READ);
      const src = new Uint8Array(staging.getMappedRange());
      rgba = new Uint8Array(w * h * 4);
      for (let y = 0; y < h; y++) {
        rgba.set(src.subarray(y * rowBytes, y * rowBytes + w * 4), y * w * 4);
      }
      staging.unmap();
      staging.destroy?.();
    }

    this.lastRgba = rgba;
    const summary = summarizeRgba(rgba);
    if (params.out_path) {
      writeFileSync(params.out_path, rgba);
    }
    return {
      ok: true,
      mode,
      width: w,
      height: h,
      accum_spp: mode === 'pathtrace' ? this.accumSpp : 1,
      ...summary,
      ...(params.include_base64 ? { rgba_base64: Buffer.from(rgba).toString('base64') } : {}),
    };
  }

  async readbackPng(params = {}) {
    const rb = await this.readbackRgba({ ...params, include_base64: false });
    const png = encodePng(this.width, this.height, this.lastRgba);
    if (params.out_path) {
      writeFileSync(params.out_path, png);
    }
    return {
      ok: true,
      mode: rb.mode,
      width: this.width,
      height: this.height,
      accum_spp: rb.accum_spp,
      bytes: png.byteLength,
      sha256: rb.sha256,
      mean_rgb: rb.mean_rgb,
      peak_u8: rb.peak_u8,
      ...(params.out_path ? { out_path: params.out_path } : {}),
      ...(params.include_base64 ? { png_base64: png.toString('base64') } : {}),
    };
  }

  stats() {
    return {
      ok: true,
      runtime: this.runtimeKind,
      backend: this.backend,
      cold_init_ms: this.coldInitMs,
      pipeline_compile_ms: this.pipelineCompileMs,
      upload_ms: this.uploadMs,
      last_upload_bytes: this.lastUploadBytes,
      total_upload_bytes: this.totalUploadBytes,
      dirty_patch_count: this.dirtyPatchCount,
      frame_ms: this.lastFrameMs,
      raster_frame_ms: this.rasterFrameMs,
      pathtrace_frame_ms: this.pathtraceFrameMs,
      accum_spp: this.accumSpp,
      reused_device: this.deviceInitCount === 1,
      reused_pipelines: this.pipelineCompileCount === 1,
      device_init_count: this.deviceInitCount,
      pipeline_compile_count: this.pipelineCompileCount,
      adapter_info: this.adapterInfo,
      is_software_adapter: this.isSoftware,
      timing_valid_for_hardware: !this.isSoftware,
      rss_mib: Math.round((process.memoryUsage().rss / (1024 * 1024)) * 100) / 100,
      scene_stats: this.scene.stats(),
    };
  }

  destroy() {
    for (const buf of Object.values(this.buffers)) buf?.destroy?.();
    for (const tex of Object.values(this.textures)) tex?.destroy?.();
    this.buffers = {};
    this.textures = {};
    this.bindGroups = { raster: null, trace: null, tonemap: null };
    this.renderPipeline = this.tracePipeline = this.tonemapPipeline = null;
    this.pbrModule = this.ptModule = null;
    this.device?.destroy?.();
    this.device = this.adapter = this.instance = null;
  }
}

// ---------- Headless Chromium WebGPU bridge (zero npm dependencies, real Dawn/Tint) ----------

export function findChromeBinary() {
  const candidates = [
    process.env.PRISMA_CHROME,
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
  ].filter(Boolean);
  for (const c of candidates) {
    if (existsSync(c)) return c;
  }
  return null;
}

function buildBrowserBootstrapHtml(pbrCode, ptCode) {
  return `<!doctype html><html><body><script type="module">
const PBR_WGSL = ${JSON.stringify(pbrCode)};
const PT_WGSL = ${JSON.stringify(ptCode)};
const align256 = n => (n + 255) & ~255;
const roundMs = t0 => Math.round((performance.now() - t0) * 1000) / 1000;
const isSw = info => Boolean(info?.isFallbackAdapter) || /swiftshader|llvmpipe|lavapipe|software/i.test([info?.description, info?.vendor, info?.architecture, info?.device].filter(Boolean).join(' '));
const b64ToBytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
const bytesToB64 = u8 => {
  let out = '';
  const chunk = 0x8000;
  for (let i = 0; i < u8.length; i += chunk) out += String.fromCharCode(...u8.subarray(i, i + chunk));
  return btoa(out);
};

window.__prisma = {
  device: null, adapterInfo: null, isSoftware: false,
  deviceInitCount: 0, pipelineCompileCount: 0,
  coldInitMs: 0, pipelineCompileMs: 0, uploadMs: 0,
  lastUploadBytes: 0, totalUploadBytes: 0, dirtyPatchCount: 0,
  rasterFrameMs: null, pathtraceFrameMs: null, lastFrameMs: null,
  buffers: {}, textures: {}, capacities: {}, geoBatches: [],
  bindGroups: {}, width: 0, height: 0, accumSpp: 0, accumDirty: true,
  lastMode: 'raster', instCount: 0, matCount: 0, lightCount: 0,

  async init(allowSoftware) {
    if (this.device) {
      return { ok: true, runtime: 'chromium-webgpu', backend: 'browser-dawn', adapter_info: this.adapterInfo, is_software_adapter: this.isSoftware, timing_valid_for_hardware: !this.isSoftware, cold_init_ms: this.coldInitMs, pipeline_compile_ms: this.pipelineCompileMs, device_init_count: this.deviceInitCount, pipeline_compile_count: this.pipelineCompileCount, reused_device: true, reused_pipelines: true };
    }
    const t0 = performance.now();
    if (!navigator.gpu) throw new Error('navigator.gpu unavailable');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter available');
    const ai = adapter.info || {};
    this.adapterInfo = { vendor: ai.vendor || '', architecture: ai.architecture || '', device: ai.device || '', description: ai.description || '', isFallbackAdapter: Boolean(ai.isFallbackAdapter) };
    this.isSoftware = isSw(this.adapterInfo);
    if (this.isSoftware && !allowSoftware) {
      throw new Error('Software adapter rejected (' + (this.adapterInfo.architecture || 'fallback') + '): pass --allow-software for validation only');
    }
    this.device = await adapter.requestDevice();
    this.deviceInitCount += 1;
    this.coldInitMs = roundMs(t0);

    const tc = performance.now();
    const pbrMod = this.device.createShaderModule({ label: 'prisma_pbr_raster', code: PBR_WGSL });
    const ptMod = this.device.createShaderModule({ label: 'prisma_pathtrace', code: PT_WGSL });
    this.renderPipeline = await this.device.createRenderPipelineAsync({
      layout: 'auto',
      vertex: {
        module: pbrMod, entryPoint: 'vs_main',
        buffers: [
          { arrayStride: 24, stepMode: 'vertex', attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' }] },
          { arrayStride: 4, stepMode: 'instance', attributes: [{ shaderLocation: 2, offset: 0, format: 'uint32' }] },
        ],
      },
      fragment: { module: pbrMod, entryPoint: 'fs_main', targets: [{ format: 'rgba8unorm' }, { format: 'r32uint' }] },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    });
    this.tracePipeline = await this.device.createComputePipelineAsync({ layout: 'auto', compute: { module: ptMod, entryPoint: 'trace_main' } });
    this.tonemapPipeline = await this.device.createComputePipelineAsync({ layout: 'auto', compute: { module: ptMod, entryPoint: 'tonemap_main' } });
    this.pipelineCompileCount += 1;
    this.pipelineCompileMs = roundMs(tc);

    this.buffers.camera = this.device.createBuffer({ size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.buffers.film = this.device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.buffers.counts = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    return { ok: true, runtime: 'chromium-webgpu', backend: 'browser-dawn', adapter_info: this.adapterInfo, is_software_adapter: this.isSoftware, timing_valid_for_hardware: !this.isSoftware, cold_init_ms: this.coldInitMs, pipeline_compile_ms: this.pipelineCompileMs, device_init_count: this.deviceInitCount, pipeline_compile_count: this.pipelineCompileCount, reused_device: false, reused_pipelines: false };
  },

  ensureBuf(name, bytes, usage) {
    const size = Math.max(16, align256(bytes));
    if (this.buffers[name] && (this.capacities[name] || 0) >= size) return false;
    this.buffers[name]?.destroy();
    const grown = Math.max(size, Math.ceil((this.capacities[name] || 0) * 1.5));
    this.buffers[name] = this.device.createBuffer({ size: grown, usage });
    this.capacities[name] = grown;
    return true;
  },

  ensureTargets(w, h) {
    if (this.width === w && this.height === h && this.textures.color) return;
    this.textures.color?.destroy(); this.textures.pick?.destroy(); this.textures.depth?.destroy();
    this.width = w; this.height = h;
    this.textures.color = this.device.createTexture({ size: { width: w, height: h }, format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    this.textures.pick = this.device.createTexture({ size: { width: w, height: h }, format: 'r32uint', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    this.textures.depth = this.device.createTexture({ size: { width: w, height: h }, format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT });
    const px = w * h;
    this.ensureBuf('accum', px * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
    this.ensureBuf('pickIds', px * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
    this.ensureBuf('displayRgba', px * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
    this.rebuildBindGroups();
    this.accumSpp = 0; this.accumDirty = true;
  },

  rebuildBindGroups() {
    if (!this.buffers.instances || !this.buffers.accum) return;
    this.bindGroups.raster = this.device.createBindGroup({ layout: this.renderPipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: this.buffers.camera } }, { binding: 1, resource: { buffer: this.buffers.film } }, { binding: 2, resource: { buffer: this.buffers.counts } },
      { binding: 3, resource: { buffer: this.buffers.instances } }, { binding: 4, resource: { buffer: this.buffers.materials } }, { binding: 5, resource: { buffer: this.buffers.lights } },
    ]});
    this.bindGroups.trace = this.device.createBindGroup({ layout: this.tracePipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: this.buffers.camera } }, { binding: 1, resource: { buffer: this.buffers.film } }, { binding: 2, resource: { buffer: this.buffers.counts } },
      { binding: 3, resource: { buffer: this.buffers.instances } }, { binding: 4, resource: { buffer: this.buffers.materials } }, { binding: 5, resource: { buffer: this.buffers.lights } },
      { binding: 6, resource: { buffer: this.buffers.bvhNodes } }, { binding: 7, resource: { buffer: this.buffers.blasHeaders } }, { binding: 8, resource: { buffer: this.buffers.triangles } },
      { binding: 9, resource: { buffer: this.buffers.accum } }, { binding: 10, resource: { buffer: this.buffers.pickIds } },
    ]});
    this.bindGroups.tonemap = this.device.createBindGroup({ layout: this.tonemapPipeline.getBindGroupLayout(0), entries: [
      { binding: 1, resource: { buffer: this.buffers.film } }, { binding: 9, resource: { buffer: this.buffers.accum } }, { binding: 11, resource: { buffer: this.buffers.displayRgba } },
    ]});
  },

  upload(p) {
    const t0 = performance.now();
    this.lastUploadBytes = 0;
    const put = (name, b64, usage) => {
      const bytes = b64ToBytes(b64);
      this.ensureBuf(name, bytes.byteLength, usage);
      this.device.queue.writeBuffer(this.buffers[name], 0, bytes);
      this.lastUploadBytes += bytes.byteLength;
      this.totalUploadBytes += bytes.byteLength;
    };
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    put('vertices', p.vertices, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    put('indices', p.indices, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST);
    put('instSlots', p.instSlots, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    put('instances', p.instances, S);
    put('materials', p.materials, S);
    put('lights', p.lights, S);
    put('bvhNodes', p.bvhNodes, S);
    put('blasHeaders', p.blasHeaders, S);
    put('triangles', p.triangles, S);
    this.geoBatches = p.geoBatches;
    this.instCount = p.instCount; this.matCount = p.matCount; this.lightCount = p.lightCount;
    this.ensureTargets(p.width, p.height);
    this.rebuildBindGroups();
    this.device.queue.writeBuffer(this.buffers.camera, 0, b64ToBytes(p.camera));
    this.accumSpp = 0; this.accumDirty = true;
    this.uploadMs = roundMs(t0);
    return { ok: true, upload_ms: this.uploadMs, last_upload_bytes: this.lastUploadBytes };
  },

  patchRange(bufName, patches) {
    const t0 = performance.now();
    this.lastUploadBytes = 0;
    for (const p of patches) {
      const bytes = b64ToBytes(p.b64);
      this.device.queue.writeBuffer(this.buffers[bufName], p.offset, bytes);
      this.lastUploadBytes += bytes.byteLength;
      this.totalUploadBytes += bytes.byteLength;
      this.dirtyPatchCount += 1;
    }
    this.accumSpp = 0; this.accumDirty = true;
    this.uploadMs = roundMs(t0);
    return { ok: true, upload_ms: this.uploadMs, last_upload_bytes: this.lastUploadBytes };
  },

  writeCamera(b64) {
    const t0 = performance.now();
    const bytes = b64ToBytes(b64);
    this.device.queue.writeBuffer(this.buffers.camera, 0, bytes);
    this.lastUploadBytes = bytes.byteLength;
    this.totalUploadBytes += bytes.byteLength;
    this.accumSpp = 0; this.accumDirty = true;
    this.uploadMs = roundMs(t0);
    return { ok: true, upload_ms: this.uploadMs, last_upload_bytes: this.lastUploadBytes };
  },

  async renderRaster(p) {
    this.ensureTargets(p.width, p.height);
    const t0 = performance.now();
    const counts = new Uint32Array([this.instCount, this.matCount, this.lightCount, (p.pick ? 1 : 0) | (p.tonemap ? 2 : 0)]);
    this.device.queue.writeBuffer(this.buffers.counts, 0, counts);
    this.device.queue.writeBuffer(this.buffers.camera, 0, b64ToBytes(p.camera));
    this.device.queue.writeBuffer(this.buffers.film, 0, b64ToBytes(p.film));
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [
        { view: this.textures.color.createView(), clearValue: { r: 0.03, g: 0.036, b: 0.052, a: 1 }, loadOp: 'clear', storeOp: 'store' },
        { view: this.textures.pick.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' },
      ],
      depthStencilAttachment: { view: this.textures.depth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
    });
    pass.setPipeline(this.renderPipeline);
    pass.setBindGroup(0, this.bindGroups.raster);
    pass.setVertexBuffer(0, this.buffers.vertices);
    pass.setVertexBuffer(1, this.buffers.instSlots);
    pass.setIndexBuffer(this.buffers.indices, 'uint32');
    for (const b of this.geoBatches) {
      if (b.instanceCount > 0) pass.drawIndexed(b.indexCount, b.instanceCount, b.firstIndex, b.baseVertex, b.firstInstance);
    }
    pass.end();
    this.device.queue.submit([enc.finish()]);
    await this.device.queue.onSubmittedWorkDone();
    this.lastMode = 'raster';
    this.rasterFrameMs = roundMs(t0); this.lastFrameMs = this.rasterFrameMs;

    let pick = null;
    if (p.pick) {
      const rowBytes = align256(p.width * 4);
      const st = this.device.createBuffer({ size: rowBytes * p.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const ce = this.device.createCommandEncoder();
      ce.copyTextureToBuffer({ texture: this.textures.pick }, { buffer: st, bytesPerRow: rowBytes, rowsPerImage: p.height }, { width: p.width, height: p.height, depthOrArrayLayers: 1 });
      this.device.queue.submit([ce.finish()]);
      await st.mapAsync(GPUMapMode.READ);
      const src = new Uint8Array(st.getMappedRange());
      let nonZero = 0; let idAt = 0;
      const px = Math.min(p.width - 1, Math.max(0, p.pickX));
      const py = Math.min(p.height - 1, Math.max(0, p.pickY));
      for (let y = 0; y < p.height; y++) {
        const row = new Uint32Array(src.buffer, src.byteOffset + y * rowBytes, p.width);
        for (let x = 0; x < p.width; x++) {
          if (row[x] !== 0) nonZero++;
          if (x === px && y === py) idAt = row[x];
        }
      }
      st.unmap(); st.destroy();
      pick = { x: px, y: py, instance_id: idAt, non_zero_pixels: nonZero };
    }
    return { ok: true, mode: 'raster', width: p.width, height: p.height, frame_ms: this.rasterFrameMs, is_software_adapter: this.isSoftware, timing_valid_for_hardware: !this.isSoftware, reused_device: this.deviceInitCount === 1, reused_pipelines: this.pipelineCompileCount === 1, pick };
  },

  async renderPathtrace(p) {
    this.ensureTargets(p.width, p.height);
    const autoReset = Boolean(p.reset || this.accumDirty);
    const startSpp = autoReset ? 0 : this.accumSpp;
    const endSpp = startSpp + p.deltaSpp;
    const t0 = performance.now();
    this.device.queue.writeBuffer(this.buffers.counts, 0, new Uint32Array([this.instCount, this.matCount, this.lightCount, p.maxBounces]));
    this.device.queue.writeBuffer(this.buffers.camera, 0, b64ToBytes(p.camera));
    const filmBytes = b64ToBytes(p.film);
    const fv = new DataView(filmBytes.buffer, filmBytes.byteOffset, filmBytes.byteLength);
    fv.setUint32(8, startSpp, true);
    fv.setUint32(12, endSpp, true);
    fv.setUint32(16, endSpp, true);
    this.device.queue.writeBuffer(this.buffers.film, 0, filmBytes);
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.tracePipeline);
    pass.setBindGroup(0, this.bindGroups.trace);
    pass.dispatchWorkgroups(Math.ceil(p.width / 8), Math.ceil(p.height / 8));
    pass.end();
    this.device.queue.submit([enc.finish()]);
    await this.device.queue.onSubmittedWorkDone();
    this.accumSpp = endSpp; this.accumDirty = false;
    this.lastMode = 'pathtrace';
    this.pathtraceFrameMs = roundMs(t0); this.lastFrameMs = this.pathtraceFrameMs;
    return { ok: true, mode: 'pathtrace', width: p.width, height: p.height, start_spp: startSpp, end_spp: endSpp, delta_spp: p.deltaSpp, accum_spp: this.accumSpp, auto_reset: autoReset, frame_ms: this.pathtraceFrameMs, is_software_adapter: this.isSoftware, timing_valid_for_hardware: !this.isSoftware, reused_device: this.deviceInitCount === 1, reused_pipelines: this.pipelineCompileCount === 1 };
  },

  async readback(modeReq) {
    const mode = modeReq || this.lastMode;
    const w = this.width, h = this.height;
    let out;
    if (mode === 'pathtrace') {
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(this.tonemapPipeline);
      pass.setBindGroup(0, this.bindGroups.tonemap);
      pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
      pass.end();
      const byteLen = w * h * 4;
      const st = this.device.createBuffer({ size: byteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      enc.copyBufferToBuffer(this.buffers.displayRgba, 0, st, 0, byteLen);
      this.device.queue.submit([enc.finish()]);
      await st.mapAsync(GPUMapMode.READ);
      out = new Uint8Array(st.getMappedRange()).slice();
      st.unmap(); st.destroy();
    } else {
      const rowBytes = align256(w * 4);
      const st = this.device.createBuffer({ size: rowBytes * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = this.device.createCommandEncoder();
      enc.copyTextureToBuffer({ texture: this.textures.color }, { buffer: st, bytesPerRow: rowBytes, rowsPerImage: h }, { width: w, height: h, depthOrArrayLayers: 1 });
      this.device.queue.submit([enc.finish()]);
      await st.mapAsync(GPUMapMode.READ);
      const src = new Uint8Array(st.getMappedRange());
      out = new Uint8Array(w * h * 4);
      for (let y = 0; y < h; y++) out.set(src.subarray(y * rowBytes, y * rowBytes + w * 4), y * w * 4);
      st.unmap(); st.destroy();
    }
    return { mode, width: w, height: h, accum_spp: mode === 'pathtrace' ? this.accumSpp : 1, rgba_base64: bytesToB64(out) };
  },

  destroy() {
    Object.values(this.buffers).forEach(b => b?.destroy());
    Object.values(this.textures).forEach(t => t?.destroy());
    this.device?.destroy();
    this.device = null;
  }
};
</script></body></html>`;
}

export class ChromiumWebGpuRuntime {
  constructor({ allowSoftware = false, chromePath = null } = {}) {
    this.allowSoftware = Boolean(allowSoftware);
    this.chromePath = chromePath ?? findChromeBinary();
    this.scene = new SceneMirror();
    this.server = null;
    this.chrome = null;
    this.profileDir = null;
    this.ws = null;
    this.msgId = 0;
    this.initMeta = null;
    this.lastRgba = null;
    this.width = 0;
    this.height = 0;
  }

  async #cdp(method, params = {}) {
    const id = ++this.msgId;
    return new Promise((res, rej) => {
      const onMsg = ev => {
        const data = JSON.parse(ev.data);
        if (data.id === id) {
          this.ws.removeEventListener('message', onMsg);
          if (data.error) rej(new Error(data.error.message || JSON.stringify(data.error)));
          else res(data.result);
        }
      };
      this.ws.addEventListener('message', onMsg);
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async #eval(expression) {
    const r = await this.#cdp('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
    if (r.exceptionDetails) {
      const msg = r.exceptionDetails.exception?.description || r.exceptionDetails.text || 'Browser WebGPU error';
      throw new Error(msg);
    }
    return r.result.value;
  }

  async init() {
    if (this.ws) {
      const info = await this.#eval(`window.__prisma.init(${JSON.stringify(this.allowSoftware)})`);
      this.initMeta = info;
      return info;
    }
    if (!this.chromePath) throw new Error('No Chromium binary found for --browser-webgpu');
    const html = buildBrowserBootstrapHtml(PBR_WGSL, PATHTRACE_WGSL);
    this.server = createServer((req, res) => {
      res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' });
      res.end(html);
    });
    await new Promise(r => this.server.listen(0, '127.0.0.1', r));
    const url = `http://127.0.0.1:${this.server.address().port}/`;
    this.profileDir = mkdtempSync(join(tmpdir(), 'prisma-wgpu-'));
    const debugPort = 20000 + Math.floor(Math.random() * 10000);
    const args = [
      '--headless=new',
      '--no-sandbox',
      '--disable-dev-shm-usage',
      `--remote-debugging-port=${debugPort}`,
      `--user-data-dir=${this.profileDir}`,
      '--enable-unsafe-webgpu',
      ...(this.allowSoftware ? ['--enable-unsafe-swiftshader', '--use-angle=swiftshader', '--use-vulkan=swiftshader', '--enable-features=Vulkan'] : []),
      'about:blank',
    ];
    this.chrome = spawn(this.chromePath, args, { stdio: 'ignore' });
    let wsUrl = null;
    for (let i = 0; i < 60; i++) {
      try {
        const res = await fetch(`http://127.0.0.1:${debugPort}/json/list`);
        const list = await res.json();
        const page = list.find(t => t.type === 'page');
        if (page?.webSocketDebuggerUrl) { wsUrl = page.webSocketDebuggerUrl; break; }
      } catch { /* wait */ }
      await new Promise(r => setTimeout(r, 150));
    }
    if (!wsUrl) throw new Error('Timed out waiting for Chromium CDP endpoint');
    this.ws = new WebSocket(wsUrl);
    await new Promise((res, rej) => { this.ws.onopen = res; this.ws.onerror = rej; });
    await this.#cdp('Page.navigate', { url });
    for (let i = 0; i < 40; i++) {
      const ready = await this.#eval('Boolean(window.__prisma)');
      if (ready) break;
      await new Promise(r => setTimeout(r, 100));
    }
    const info = await this.#eval(`window.__prisma.init(${JSON.stringify(this.allowSoftware)})`);
    this.initMeta = info;
    return info;
  }

  async loadScene(params = {}) {
    await this.init();
    let sceneObj = params.scene;
    if (!sceneObj && params.preset === 'synthetic') sceneObj = buildSyntheticScene(params.options ?? {});
    if (!sceneObj) throw new Error('load_scene requires scene or preset:"synthetic"');
    this.scene.load(sceneObj);
    if (params.wire_path) this.scene.ingestWireStream(readFileSync(params.wire_path));
    if (params.wire_base64) this.scene.ingestWireStream(Buffer.from(params.wire_base64, 'base64'));
    const w = params.width ?? this.scene.film.width ?? 512;
    const h = params.height ?? this.scene.film.height ?? 512;
    this.width = w; this.height = h;
    this.scene.film.width = w; this.scene.film.height = h;

    const allVerts = [];
    const allIndices = [];
    const geoMap = new Map();
    for (const g of this.scene.geometries) {
      const baseVertex = allVerts.length / 6;
      const firstIndex = allIndices.length;
      for (let i = 0; i < g.vertices.length; i++) allVerts.push(g.vertices[i]);
      for (let i = 0; i < g.indices.length; i++) allIndices.push(g.indices[i]);
      geoMap.set(g.id, { baseVertex, firstIndex, indexCount: g.indices.length, slots: [] });
    }
    this.scene.instances.forEach((inst, slot) => geoMap.get(inst.geometry_id)?.slots.push(slot));
    const instSlots = [];
    const geoBatches = [];
    for (const [id, b] of geoMap.entries()) {
      const firstInstance = instSlots.length;
      for (const s of b.slots) instSlots.push(s);
      geoBatches.push({ geometryId: id, baseVertex: b.baseVertex, firstIndex: b.firstIndex, indexCount: b.indexCount, firstInstance, instanceCount: b.slots.length });
    }
    const vData = new Float32Array(Math.max(6, allVerts.length)); vData.set(allVerts);
    const iData = new Uint32Array(Math.max(3, allIndices.length)); iData.set(allIndices);
    const sData = new Uint32Array(Math.max(1, instSlots.length)); sData.set(instSlots);
    const payload = {
      width: w, height: h,
      instCount: this.scene.instances.length,
      matCount: this.scene.materials.length,
      lightCount: this.scene.lights.length,
      geoBatches,
      vertices: Buffer.from(vData.buffer).toString('base64'),
      indices: Buffer.from(iData.buffer).toString('base64'),
      instSlots: Buffer.from(sData.buffer).toString('base64'),
      instances: Buffer.from(this.scene.instanceBytes).toString('base64'),
      materials: Buffer.from(this.scene.materialBytes).toString('base64'),
      lights: Buffer.from(this.scene.lightBytes).toString('base64'),
      bvhNodes: Buffer.from(this.scene.bvhNodeBytes).toString('base64'),
      blasHeaders: Buffer.from(this.scene.blasHeaderBytes).toString('base64'),
      triangles: Buffer.from(this.scene.triangleBytes).toString('base64'),
      camera: Buffer.from(packCamera(this.scene.camera, w, h, 0)).toString('base64'),
    };
    const r = await this.#eval(`window.__prisma.upload(${JSON.stringify(payload)})`);
    return { ...r, scene_stats: this.scene.stats(), reused_device: true, reused_pipelines: true };
  }

  async patchInstance(params = {}) {
    await this.init();
    const patches = Array.isArray(params.instances) ? params.instances : [params];
    let needTlas = false;
    for (const p of patches) { if (this.scene.patchInstance(p).dirtyBvh) needTlas = true; }
    const ranges = this.scene.instanceDirty.flush(this.scene.instanceBytes).map(r => ({
      offset: r.offsetBytes, b64: Buffer.from(r.data).toString('base64'), bytes: r.lengthBytes,
    }));
    const r = await this.#eval(`window.__prisma.patchRange('instances', ${JSON.stringify(ranges.map(x => ({ offset: x.offset, b64: x.b64 })))})`);
    let tlasBytes = 0;
    if (needTlas) {
      const tp = this.scene.refitTlasOnly();
      if (tp.data.byteLength > 0) {
        await this.#eval(`window.__prisma.patchRange('bvhNodes', ${JSON.stringify([{ offset: tp.offsetBytes, b64: Buffer.from(tp.data).toString('base64') }])})`);
        tlasBytes = tp.data.byteLength;
      }
    }
    return { ...r, patched_count: patches.length, dirty_ranges: ranges.length, tlas_refit_bytes: tlasBytes, total_patch_bytes: r.last_upload_bytes + tlasBytes, full_instance_buffer_bytes: this.scene.instanceBytes.byteLength, accum_reset: true };
  }

  async patchMaterial(params = {}) {
    await this.init();
    const patches = Array.isArray(params.materials) ? params.materials : [params];
    for (const p of patches) this.scene.patchMaterial(p);
    const ranges = this.scene.materialDirty.flush(this.scene.materialBytes).map(r => ({
      offset: r.offsetBytes, b64: Buffer.from(r.data).toString('base64'),
    }));
    const r = await this.#eval(`window.__prisma.patchRange('materials', ${JSON.stringify(ranges)})`);
    return { ...r, patched_count: patches.length, dirty_ranges: ranges.length, full_material_buffer_bytes: this.scene.materialBytes.byteLength, accum_reset: true };
  }

  async setCamera(params = {}) {
    await this.init();
    this.scene.setCamera(params.camera ?? params);
    const b64 = Buffer.from(packCamera(this.scene.camera, this.width || 512, this.height || 512, 0)).toString('base64');
    const r = await this.#eval(`window.__prisma.writeCamera(${JSON.stringify(b64)})`);
    return { ...r, accum_reset: true };
  }

  async renderRaster(params = {}) {
    await this.init();
    const w = params.width ?? this.width;
    const h = params.height ?? this.height;
    this.width = w; this.height = h;
    const payload = {
      width: w, height: h,
      tonemap: params.tonemap !== false,
      pick: Boolean(params.pick),
      pickX: params.pick_x ?? (w >> 1),
      pickY: params.pick_y ?? (h >> 1),
      camera: Buffer.from(packCamera(this.scene.camera, w, h, 0)).toString('base64'),
      film: Buffer.from(packFilmHeader({ ...this.scene.film, width: w, height: h, exposure_ev: params.exposure_ev ?? this.scene.film.exposure_ev ?? 0 }, 0, 1, 0, 0, 0, 0n)).toString('base64'),
    };
    return this.#eval(`window.__prisma.renderRaster(${JSON.stringify(payload)})`);
  }

  async renderPathtrace(params = {}) {
    await this.init();
    const w = params.width ?? this.width;
    const h = params.height ?? this.height;
    this.width = w; this.height = h;
    const deltaSpp = Math.max(1, params.delta_spp ?? 1);
    const payload = {
      width: w, height: h,
      deltaSpp,
      reset: Boolean(params.reset),
      maxBounces: Math.max(1, params.max_bounces ?? 4),
      camera: Buffer.from(packCamera(this.scene.camera, w, h, 0)).toString('base64'),
      film: Buffer.from(packFilmHeader({
        ...this.scene.film, width: w, height: h,
        exposure_ev: params.exposure_ev ?? this.scene.film.exposure_ev ?? 0,
        max_sample_luminance: params.max_sample_luminance ?? this.scene.film.max_sample_luminance ?? 0,
        aovs: AOV.BEAUTY | AOV.INSTANCE_ID,
      }, 0, deltaSpp, params.seed ?? 0, 0, 0, 0n)).toString('base64'),
    };
    return this.#eval(`window.__prisma.renderPathtrace(${JSON.stringify(payload)})`);
  }

  async readbackRgba(params = {}) {
    const r = await this.#eval(`window.__prisma.readback(${JSON.stringify(params.mode ?? '')})`);
    const rgba = Buffer.from(r.rgba_base64, 'base64');
    this.lastRgba = new Uint8Array(rgba);
    if (params.out_path) writeFileSync(params.out_path, rgba);
    return {
      ok: true, mode: r.mode, width: r.width, height: r.height, accum_spp: r.accum_spp,
      ...summarizeRgba(rgba),
      ...(params.include_base64 ? { rgba_base64: r.rgba_base64 } : {}),
    };
  }

  async readbackPng(params = {}) {
    const rb = await this.readbackRgba({ ...params, include_base64: false });
    const png = encodePng(rb.width, rb.height, this.lastRgba);
    if (params.out_path) writeFileSync(params.out_path, png);
    return {
      ok: true, mode: rb.mode, width: rb.width, height: rb.height, accum_spp: rb.accum_spp,
      bytes: png.byteLength, sha256: rb.sha256, mean_rgb: rb.mean_rgb, peak_u8: rb.peak_u8,
      ...(params.out_path ? { out_path: params.out_path } : {}),
      ...(params.include_base64 ? { png_base64: png.toString('base64') } : {}),
    };
  }

  async stats() {
    if (!this.ws) {
      return { ok: true, runtime: 'chromium-webgpu', backend: 'browser-dawn', device_init_count: 0, pipeline_compile_count: 0, reused_device: false, reused_pipelines: false, rss_mib: Math.round((process.memoryUsage().rss / (1024 * 1024)) * 100) / 100 };
    }
    const s = await this.#eval(`(() => { const p = window.__prisma; return {
      cold_init_ms: p.coldInitMs, pipeline_compile_ms: p.pipelineCompileMs, upload_ms: p.uploadMs,
      last_upload_bytes: p.lastUploadBytes, total_upload_bytes: p.totalUploadBytes, dirty_patch_count: p.dirtyPatchCount,
      frame_ms: p.lastFrameMs, raster_frame_ms: p.rasterFrameMs, pathtrace_frame_ms: p.pathtraceFrameMs,
      accum_spp: p.accumSpp, reused_device: p.deviceInitCount === 1, reused_pipelines: p.pipelineCompileCount === 1,
      device_init_count: p.deviceInitCount, pipeline_compile_count: p.pipelineCompileCount,
      adapter_info: p.adapterInfo, is_software_adapter: p.isSoftware, timing_valid_for_hardware: !p.isSoftware,
    }; })()`);
    return {
      ok: true,
      runtime: 'chromium-webgpu',
      backend: 'browser-dawn',
      ...s,
      rss_mib: Math.round((process.memoryUsage().rss / (1024 * 1024)) * 100) / 100,
      scene_stats: this.scene.stats(),
    };
  }

  destroy() {
    try { this.ws?.close(); } catch { /* ignore */ }
    this.ws = null;
    try { this.chrome?.kill('SIGKILL'); } catch { /* ignore */ }
    this.chrome = null;
    try { this.server?.close(); } catch { /* ignore */ }
    this.server = null;
    if (this.profileDir) {
      try { rmSync(this.profileDir, { recursive: true, force: true }); } catch { /* ignore */ }
      this.profileDir = null;
    }
  }
}

// ---------- CLI JSONL daemon ----------

async function runCli() {
  const args = process.argv.slice(2);
  const allowSoftware = args.includes('--allow-software');
  const forceBrowser = args.includes('--browser-webgpu');
  const backendIdx = args.indexOf('--backend');
  const backend = backendIdx >= 0 ? args[backendIdx + 1] : 'auto';

  let useBrowser = forceBrowser;
  if (!useBrowser) {
    // Prefer Node Dawn `webgpu` if installed locally; otherwise fall back to Chromium WebGPU if present.
    let hasNodeDawn = false;
    try {
      const req = createRequire(join(REPO_ROOT, 'examples/compute/package.json'));
      req.resolve('webgpu');
      hasNodeDawn = true;
    } catch { /* absent */ }
    if (!hasNodeDawn && findChromeBinary()) useBrowser = true;
  }

  const runtime = useBrowser
    ? new ChromiumWebGpuRuntime({ allowSoftware })
    : new PersistentWebGpuRuntime({ allowSoftware, backend });

  const reply = obj => process.stdout.write(JSON.stringify(obj) + '\n');
  const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });

  const cleanup = () => runtime.destroy();
  process.on('SIGINT', () => { cleanup(); process.exit(0); });
  process.on('SIGTERM', () => { cleanup(); process.exit(0); });

  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    let msg;
    try {
      msg = JSON.parse(trimmed);
    } catch (err) {
      reply({ ok: false, error: `Invalid JSON: ${err.message}` });
      continue;
    }
    const cmd = msg.cmd || msg.action;
    try {
      if (cmd === 'init') reply(await runtime.init());
      else if (cmd === 'load_scene') reply(await runtime.loadScene(msg));
      else if (cmd === 'patch_instance') reply(await runtime.patchInstance(msg));
      else if (cmd === 'patch_material') reply(await runtime.patchMaterial(msg));
      else if (cmd === 'set_camera') reply(await runtime.setCamera(msg));
      else if (cmd === 'render_raster') reply(await runtime.renderRaster(msg));
      else if (cmd === 'render_pathtrace') reply(await runtime.renderPathtrace(msg));
      else if (cmd === 'readback_rgba') reply(await runtime.readbackRgba(msg));
      else if (cmd === 'readback_png') reply(await runtime.readbackPng(msg));
      else if (cmd === 'stats') reply(await runtime.stats());
      else if (cmd === 'shutdown' || cmd === 'quit') {
        reply({ ok: true, shutdown: true });
        break;
      } else {
        reply({ ok: false, error: `Unknown command: ${cmd}` });
      }
    } catch (err) {
      reply({ ok: false, cmd, error: err.message || String(err) });
    }
  }
  cleanup();
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  runCli().catch(err => {
    process.stdout.write(JSON.stringify({ ok: false, error: err.message || String(err) }) + '\n');
    process.exitCode = 1;
  });
}
