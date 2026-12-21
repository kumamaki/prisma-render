# Prisma WebGPU Runtime

Persistent WebGPU runtime for Prisma Engine v2 (`engine/webgpu-runtime`), sharing ABI v1 binary layouts with the C++20 core (`include/prisma/gpu_abi.hpp`).

## Files
- `scene_pack.mjs` — ABI v1 packers (`GpuInstance` 288 B, `GpuMaterial` 208 B, `GpuLight` 80 B, `GpuCamera` 112 B, `GpuFilmHeader` 64 B, `GpuBvhHeader` 64 B, `GpuBvhNode` 32 B), `PRMW` v1 wire codec with IEEE CRC-32, flat stackless TLAS/BLAS BVH builder, `DirtyRangeTracker`, synthetic instanced PBR scene builder, and pure-Node PNG encoder.
- `pbr_raster.wgsl` — Phase A instanced PBR rasterizer with OpenPBR base/metal/rough/clearcoat/sheen/emission lobes and MRT `r32uint` `InstanceId` picking target.
- `pathtrace.wgsl` — Phase B progressive TLAS/BLAS compute path tracer with deterministic `(pixel, sample_index, seed)` sampling, NEE + MIS (power heuristic), linear persistent accumulation, and separate `tonemap_main` ACES/sRGB pass.
- `daemon.mjs` — JSONL persistent runtime keeping `GPUAdapter`, `GPUDevice`, shader modules, pipelines, and buffers alive across edits. Supports Node `webgpu` (Dawn) and headless Chromium WebGPU (`--browser-webgpu`). Rejects software adapters unless `--allow-software` is explicitly passed.
- `benchmark_three.mjs` — Reproducible benchmark harness comparing Prisma WebGPU (Phase A and Phase B) against Three.js on the same synthetic instanced scene and adapter.

## Quick start
```sh
make check-webgpu-runtime
node runtime/webgpu/daemon.mjs --allow-software
node runtime/webgpu/benchmark_three.mjs --allow-software --out benchmark_report.json
```

See [docs/webgpu-runtime.md](../../docs/webgpu-runtime.md) for protocol commands, ABI notes, and hardware benchmark instructions.
