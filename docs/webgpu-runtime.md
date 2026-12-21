# WebGPU Persistent Runtime (`webgpu-runtime`)

This document describes Wave 1 pillar `engine/webgpu-runtime` for Prisma Engine v2.

## Architecture

1. **Shared Binary ABI v1 (`runtime/webgpu/scene_pack.mjs`)**
   - Exact little-endian packing matching `include/prisma/gpu_abi.hpp`:
     `GpuInstance` (288 B), `GpuMaterial` (208 B including `surface_scales.normal_scale` and signed `int32` `transmission_priority` bitcast at offset 188), `GpuLight` (80 B), `GpuCamera` (112 B), `GpuFilmHeader` (64 B including 64-bit `sample_count_total`), `GpuBvhHeader` (64 B), and `GpuBvhNode` (32 B).
   - `PRMW` v1 binary wire framing with IEEE 802.3 CRC-32 matching `studio/wire.py` and `include/prisma/wire.hpp`.
   - `DirtyRangeTracker` coalesces dirty element slots into minimal contiguous `{ offsetBytes, data }` patches for partial `queue.writeBuffer` uploads.
   - Flat stackless TLAS/BLAS BVH builder using preorder subtree skip links matching `examples/compute/common.wgsl`. `refitTlasOnly()` rebuilds only TLAS bytes at offset 0 without touching BLAS nodes.

2. **Interactive PBR Rasterizer (`runtime/webgpu/pbr_raster.wgsl`)**
   - Instanced rendering via per-instance `@location(2) inst_slot: u32` attribute so instance buffer slots stay stable for partial edits.
   - Evaluates OpenPBR base albedo, metalness, GGX specular, clearcoat, Charlie sheen, emission, scene lights, and procedural studio IBL.
   - Multiple render targets (MRT): `@location(0)` color (`rgba8unorm`) and `@location(1)` `pick_id` (`r32uint` `InstanceId` for Wave 2 editor picking).

3. **Progressive TLAS/BLAS Path Tracer (`runtime/webgpu/pathtrace.wgsl`)**
   - Stays strictly within WebGPU core limits (`<= 8` storage buffers per shader stage): `trace_main` binds 3 uniform + 8 storage buffers; `tonemap_main` binds 1 uniform + 2 storage buffers.
   - Combines TLAS and BLAS nodes in one `bvh_nodes` buffer (TLAS at `[0..tlas_end)`, BLAS nodes starting at `blas_headers[i].counts.x`).
   - Deterministic RNG keyed by `(pixel_index, sample_index, seed)` so incremental dispatches (`1 + 3 spp`) match fresh renders (`4 spp`) bit-for-bit without recomputing previous samples.
   - Unclamped linear HDR when `film.params.y <= 0.0`, preserving Wave 0 invariants.
   - Display tone mapping (exposure -> ACES -> sRGB) runs in a separate `tonemap_main` compute entry point.

4. **Persistent JSONL Daemon (`runtime/webgpu/daemon.mjs`)**
   - Commands: `init`, `load_scene`, `patch_instance`, `patch_material`, `set_camera`, `render_raster`, `render_pathtrace`, `readback_rgba`, `readback_png`, `stats`, `shutdown`.
   - Dual backend support: Node `webgpu` (Dawn) when installed locally, or zero-dependency headless Chromium WebGPU bridge (`--browser-webgpu`) via CDP.
   - Software adapter guard rejects fallback/SwiftShader/llvmpipe/lavapipe adapters unless `--allow-software` is explicitly passed. Software runs always report `is_software_adapter: true` and `timing_valid_for_hardware: false`.

5. **Known Frozen Contract Note (ABI v1 WGSL Keyword)**
   - Real Dawn/Tint compilation in Chrome 159 flagged `'meta' is a reserved keyword` in the frozen `examples/compute/scene_abi.wgsl` (`GpuLight`, `GpuCamera`, `GpuBvhHeader`).
   - Without modifying frozen Wave 0 files, `pbr_raster.wgsl` and `pathtrace.wgsl` alias the field name to `meta_info` at the exact same byte offsets (64, 96, 48). Recommend bumping `scene_abi.wgsl` + `gpu_abi.hpp` together in a coordinated contract update.

## Verification

```sh
make check-webgpu-runtime check-contracts
```

## Hardware Benchmark Usage

```sh
node runtime/webgpu/benchmark_three.mjs --width 512 --height 512 --grid 6 --warmup 3 --frames 16 --out benchmark_report.json
```

When run on a host without a physical GPU adapter (or without `three` installed in `benchmarks/espresso/node_modules`), the harness writes an explicitly labeled validation report with `null` hardware timings instead of fabricating results.
