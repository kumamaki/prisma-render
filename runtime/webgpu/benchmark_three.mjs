#!/usr/bin/env node
// Reproducible Prisma WebGPU (Phase A PBR raster + Phase B progressive path tracer)
// vs Three.js benchmark harness on the same synthetic instanced scene, resolution, and adapter.
// Never fabricates GPU or Three.js timings: labels software adapters and missing packages honestly.

import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { ChromiumWebGpuRuntime, PersistentWebGpuRuntime, findChromeBinary } from './daemon.mjs';
import { SceneMirror, buildSyntheticScene } from './scene_pack.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(HERE, '../..');

function parseArgs(argv) {
  const out = {
    out: null,
    width: 256,
    height: 256,
    gridX: 6,
    gridZ: 6,
    warmup: 2,
    frames: 8,
    deltaSpp: 1,
    allowSoftware: false,
    browserWebgpu: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--out') out.out = argv[++i];
    else if (a === '--width') out.width = Number(argv[++i]);
    else if (a === '--height') out.height = Number(argv[++i]);
    else if (a === '--grid') {
      const g = Number(argv[++i]);
      out.gridX = g; out.gridZ = g;
    } else if (a === '--warmup') out.warmup = Number(argv[++i]);
    else if (a === '--frames') out.frames = Number(argv[++i]);
    else if (a === '--spp') out.deltaSpp = Number(argv[++i]);
    else if (a === '--allow-software') out.allowSoftware = true;
    else if (a === '--browser-webgpu') out.browserWebgpu = true;
  }
  return out;
}

function statsOf(samples) {
  if (!samples || samples.length === 0) return { median_ms: null, p95_ms: null, min_ms: null, max_ms: null };
  const sorted = [...samples].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  const median = sorted.length % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
  const p95Idx = Math.min(sorted.length - 1, Math.ceil(sorted.length * 0.95) - 1);
  return {
    median_ms: Math.round(median * 1000) / 1000,
    p95_ms: Math.round(sorted[p95Idx] * 1000) / 1000,
    min_ms: Math.round(sorted[0] * 1000) / 1000,
    max_ms: Math.round(sorted[sorted.length - 1] * 1000) / 1000,
  };
}

function probeLocalModule(anchorPath, name) {
  if (!existsSync(anchorPath)) return { available: false, reason: 'anchor missing' };
  try {
    const req = createRequire(anchorPath);
    const resolved = req.resolve(name);
    return { available: true, path: resolved };
  } catch {
    return { available: false, reason: `${name} not installed` };
  }
}

async function runPrismaBench(cfg, scene, hasNodeDawn, chromeBin) {
  if (!hasNodeDawn && !chromeBin) {
    return {
      status: 'skipped_no_adapter',
      reason: 'Neither Node webgpu (Dawn) nor Chromium WebGPU binary found',
      load_ms: null,
      compile_ms: null,
      raster: { median_frame_ms: null, p95_frame_ms: null, samples_ms: [] },
      pathtrace: { median_frame_ms: null, p95_frame_ms: null, samples_ms: [], delta_spp: cfg.deltaSpp },
      adapter_name: null,
      is_software_adapter: null,
      timing_valid_for_hardware: false,
      rss_mib: Math.round((process.memoryUsage().rss / (1024 * 1024)) * 100) / 100,
    };
  }

  const useBrowser = cfg.browserWebgpu || !hasNodeDawn;
  const runtime = useBrowser
    ? new ChromiumWebGpuRuntime({ allowSoftware: cfg.allowSoftware })
    : new PersistentWebGpuRuntime({ allowSoftware: cfg.allowSoftware });

  try {
    const init = await runtime.init();
    const loadRes = await runtime.loadScene({ scene, width: cfg.width, height: cfg.height });

    // Phase A: interactive PBR raster benchmark (with camera orbit per frame)
    for (let i = 0; i < cfg.warmup; i++) {
      const a = (i / Math.max(1, cfg.warmup)) * 0.4;
      await runtime.setCamera({ eye: [Math.cos(a) * 10, 5.2, Math.sin(a) * 10], target: [0, 0.45, 0], up: [0, 1, 0], fov_deg: 42 });
      await runtime.renderRaster({ width: cfg.width, height: cfg.height, pick: false });
    }
    const rasterSamples = [];
    for (let i = 0; i < cfg.frames; i++) {
      const a = 0.6 + (i / Math.max(1, cfg.frames)) * 1.2;
      await runtime.setCamera({ eye: [Math.cos(a) * 10, 5.2, Math.sin(a) * 10], target: [0, 0.45, 0], up: [0, 1, 0], fov_deg: 42 });
      const r = await runtime.renderRaster({ width: cfg.width, height: cfg.height, pick: false });
      rasterSamples.push(r.frame_ms);
    }
    const rasterRb = await runtime.readbackRgba({ mode: 'raster' });

    // Phase B: progressive path tracer benchmark (accumulating delta_spp without reset)
    await runtime.setCamera({ eye: scene.camera.eye, target: scene.camera.target, up: scene.camera.up, fov_deg: scene.camera.fov_deg });
    for (let i = 0; i < Math.min(1, cfg.warmup); i++) {
      await runtime.renderPathtrace({ width: cfg.width, height: cfg.height, delta_spp: cfg.deltaSpp, reset: true, max_bounces: 3 });
    }
    const ptSamples = [];
    const ptFrames = Math.max(2, Math.min(cfg.frames, 4));
    for (let i = 0; i < ptFrames; i++) {
      const r = await runtime.renderPathtrace({ width: cfg.width, height: cfg.height, delta_spp: cfg.deltaSpp, reset: i === 0, max_bounces: 3 });
      ptSamples.push(r.frame_ms);
    }
    const ptRb = await runtime.readbackRgba({ mode: 'pathtrace' });
    const st = await runtime.stats();
    const rs = statsOf(rasterSamples);
    const ps = statsOf(ptSamples);
    const adapterName = [init.adapter_info?.vendor, init.adapter_info?.architecture, init.adapter_info?.description]
      .filter(Boolean).join(' / ') || 'unknown';

    return {
      status: init.is_software_adapter ? 'software_validation' : 'hardware_measured',
      runtime: init.runtime,
      adapter_name: adapterName,
      adapter_info: init.adapter_info,
      is_software_adapter: init.is_software_adapter,
      timing_valid_for_hardware: !init.is_software_adapter,
      load_ms: loadRes.upload_ms,
      compile_ms: init.pipeline_compile_ms,
      cold_init_ms: init.cold_init_ms,
      reused_device: st.reused_device,
      reused_pipelines: st.reused_pipelines,
      raster: {
        median_frame_ms: rs.median_ms,
        p95_frame_ms: rs.p95_ms,
        min_frame_ms: rs.min_ms,
        max_frame_ms: rs.max_ms,
        samples_ms: rasterSamples,
        readback_sha256: rasterRb.sha256,
        mean_rgb: rasterRb.mean_rgb,
      },
      pathtrace: {
        delta_spp: cfg.deltaSpp,
        accum_spp: ptRb.accum_spp,
        median_frame_ms: ps.median_ms,
        p95_frame_ms: ps.p95_ms,
        min_frame_ms: ps.min_ms,
        max_frame_ms: ps.max_ms,
        samples_ms: ptSamples,
        readback_sha256: ptRb.sha256,
        mean_rgb: ptRb.mean_rgb,
      },
      rss_mib: st.rss_mib,
    };
  } finally {
    runtime.destroy();
  }
}

async function runThreeBench(cfg, threeProbe) {
  if (!threeProbe.available) {
    return {
      status: 'skipped_missing_three',
      reason: 'three package not installed in benchmarks/espresso/node_modules (no network install performed)',
      load_ms: null,
      compile_ms: null,
      median_frame_ms: null,
      p95_frame_ms: null,
      rss_mib: null,
      adapter_name: null,
      is_software_adapter: null,
      timing_valid_for_hardware: false,
      note: 'Install three (benchmarks/espresso/package.json) and run with a hardware WebGPU adapter to produce paired Three.js timings.',
    };
  }
  return {
    status: 'three_detected_browser_required',
    three_path: threeProbe.path,
    load_ms: null,
    compile_ms: null,
    median_frame_ms: null,
    p95_frame_ms: null,
    rss_mib: null,
    adapter_name: null,
    is_software_adapter: null,
    timing_valid_for_hardware: false,
    note: 'Run in Playwright Chromium with the same WebGPU/WebGL2 adapter to time Three.js InstancedMesh PBR against Prisma.',
  };
}

async function main() {
  const cfg = parseArgs(process.argv.slice(2));
  const tPack = performance.now();
  const scene = buildSyntheticScene({ gridX: cfg.gridX, gridZ: cfg.gridZ, width: cfg.width, height: cfg.height });
  const mirror = new SceneMirror().load(scene);
  const packMs = Math.round((performance.now() - tPack) * 1000) / 1000;

  const dawnProbe = probeLocalModule(join(REPO_ROOT, 'examples/compute/package.json'), 'webgpu');
  const threeProbe = probeLocalModule(join(REPO_ROOT, 'benchmarks/espresso/package.json'), 'three');
  const playwrightProbe = probeLocalModule(join(REPO_ROOT, 'package.json'), 'playwright');
  const chromeBin = findChromeBinary();

  let prismaResult;
  try {
    prismaResult = await runPrismaBench(cfg, scene, dawnProbe.available, chromeBin);
  } catch (err) {
    prismaResult = {
      status: 'error',
      error: err.message || String(err),
      load_ms: null,
      compile_ms: null,
      raster: { median_frame_ms: null, p95_frame_ms: null, samples_ms: [] },
      pathtrace: { median_frame_ms: null, p95_frame_ms: null, samples_ms: [], delta_spp: cfg.deltaSpp },
      adapter_name: null,
      is_software_adapter: null,
      timing_valid_for_hardware: false,
      rss_mib: Math.round((process.memoryUsage().rss / (1024 * 1024)) * 100) / 100,
    };
  }

  const threeResult = await runThreeBench(cfg, threeProbe);

  let mode = 'harness_validation_no_adapter';
  if (prismaResult.status === 'hardware_measured' && threeResult.status === 'hardware_measured') {
    mode = 'hardware_webgpu_paired';
  } else if (prismaResult.status === 'software_validation') {
    mode = 'software_validation';
  } else if (prismaResult.status === 'hardware_measured') {
    mode = 'hardware_webgpu_prisma_only';
  }

  const report = {
    schema: 'prisma.webgpu.benchmark.v1',
    timestamp: new Date().toISOString(),
    mode,
    config: {
      width: cfg.width,
      height: cfg.height,
      grid: [cfg.gridX, cfg.gridZ],
      warmup_frames: cfg.warmup,
      measured_frames: cfg.frames,
      pathtrace_delta_spp: cfg.deltaSpp,
      allow_software: cfg.allowSoftware,
    },
    environment: {
      node: process.version,
      platform: process.platform,
      arch: process.arch,
      dawn_webgpu: dawnProbe,
      three: threeProbe,
      playwright: playwrightProbe,
      chrome_binary: chromeBin,
    },
    scene: {
      ...mirror.stats(),
      pack_and_bvh_ms: packMs,
    },
    adapter_name: prismaResult.adapter_name,
    is_software_adapter: prismaResult.is_software_adapter,
    timing_valid_for_hardware: Boolean(prismaResult.timing_valid_for_hardware && threeResult.timing_valid_for_hardware),
    prisma_webgpu: prismaResult,
    three_js: threeResult,
  };

  const json = JSON.stringify(report, null, 2) + '\n';
  if (cfg.out) {
    mkdirSync(dirname(resolve(cfg.out)), { recursive: true });
    writeFileSync(resolve(cfg.out), json, 'utf8');
  }
  process.stdout.write(json);
}

main().catch(err => {
  process.stderr.write((err.stack || err.message || String(err)) + '\n');
  process.exitCode = 1;
});
