# Prisma Engine v2 Scene Contracts (Wave 0)

This document freezes the scene IR, GPU ABI, and incremental binary wire framing
introduced in Wave 0 (`engine/scene-contracts`) for the seven parallel branches in
Wave 1 and Wave 2.

## Design Invariants

- `include/prisma/` remains strictly standalone C++20 header-only: zero Python,
  Node, GPU, or third-party dependencies. Every header compiles cleanly with
  `-std=c++20 -O3 -ffp-contract=off -Wall -Wextra -Wpedantic -pthread`.
- `prisma::Mesh` (`include/prisma/mesh.hpp`), Fast, Photoreal, and the existing
  Studio JSONL protocol remain untouched in behavior and historical hashes.
- New contracts live under isolated namespaces to avoid collisions with
  `workbench::Scene` and `workbench::Instance` in `studio/scene.hpp`:
  - `prisma::aov` (`include/prisma/aov.hpp`)
  - `prisma::scene` (`include/prisma/scene_ir.hpp`, re-exports `prisma::aov::*`)
  - `prisma::abi` (`include/prisma/gpu_abi.hpp`)
  - `prisma::wire` (`include/prisma/wire.hpp` and Python `studio/wire.py`)

## Headers and Files

- `include/prisma/aov.hpp`: `Aov`, `AovMask`, `FilmConfig`, `AovSample`, `Film`.
- `include/prisma/scene_ir.hpp`: `ResourceId`, `Version`, `DirtyFlag`/`DirtyMask`,
  `Mat4`, `Quat`, `CurveSet`, `Geometry`, `Instance`, `Material` (OpenPBR Surface
  plus lossless `LegacyInk` bridge), `Texture`, `Camera`, `Light`,
  `TransformTrack`, `MorphTrack`, `Skeleton`, `AnimationClip`, `ResourcePool`,
  and `Scene`.
- `include/prisma/gpu_abi.hpp`: 16-byte aligned `std430` structs with compile-time
  `sizeof`, `alignof`, and `offsetof` checks plus `pack_*` helpers.
- `examples/compute/scene_abi.wgsl`: exact WGSL mirror of `gpu_abi.hpp`.
- `include/prisma/wire.hpp` + `studio/wire.py`: little-endian 24-byte binary
  framing with IEEE CRC-32 for streaming heavy buffers alongside JSONL.

## Branch Ownership Map (Avoid Merge Conflicts)

Wave 1 (branch from merged `feat/prisma-engine-v2` after Wave 0):
- `scene-accel`: includes `scene_ir.hpp`, `mesh.hpp`, `gpu_abi.hpp`. Owns new
  BLAS/TLAS headers (e.g. `include/prisma/accel.hpp`) and instancing benchmarks.
- `assets-gltf`: includes `scene_ir.hpp`, `mesh.hpp`. Owns glTF 2.0/GLB/OBJ
  importers and exporters (outside `include/prisma/` or dedicated loader module).
- `physical-transport`: includes `scene_ir.hpp`, `optics.hpp`, `photoreal.hpp`,
  `aov.hpp`. Owns OpenPBR BSDF layering, nested dielectrics, SSS, and wiring
  `FilmConfig::max_sample_luminance` into Photoreal (`<= 0.f` disables clamp,
  replacing the hardcoded `vmin(c, 10)` in `include/prisma/render.hpp`).
- `film-reconstruction`: includes `aov.hpp`, `render.hpp`, `studio/develop.hpp`.
  Owns adaptive sampling, AOV writers (EXR), denoiser improvements, and optional
  OIDN hook.
- `webgpu-runtime`: includes `gpu_abi.hpp`, `wire.hpp`, `scene_abi.wgsl`. Owns
  persistent WebGPU device, pipelines, buffers, and progressive WGSL transport.

Wave 2 (branch after Wave 1 merges):
- `geometry-animation`: includes `scene_ir.hpp`, `mesh.hpp`, `accel.hpp`. Owns
  `CurveSet` intersection/hair BSDF, skeletal skinning, morph targets, and
  adaptive subdivision.
- `studio-interactive`: includes `gpu_abi.hpp`, `scene_abi.wgsl`, `studio/wire.py`.
  Owns interactive viewport, picking (`InstanceId` AOV), gizmos, scene tree,
  OpenPBR material inspector, timeline, and undo/redo.

Do not modify the frozen Wave 0 files (`aov.hpp`, `scene_ir.hpp`, `gpu_abi.hpp`,
`wire.hpp`, `scene_abi.wgsl`, `studio/wire.py`) in parallel Wave 1 branches
without coordinating a contract bump (`kAbiVersion` / `kWireVersion`).

## Usage Quick Reference

### Instancing without geometry duplication

```cpp
prisma::scene::Scene scene;
prisma::scene::Geometry geo;
geo.mesh = shared_mesh; // std::shared_ptr<prisma::Mesh>
geo.compute_local_bounds();
auto gid = scene.upsert_geometry(std::move(geo)).id;

scene.reserve_instances(10000);
for (int i = 0; i < 10000; ++i) {
  prisma::scene::Instance inst;
  inst.geometry_id = gid;
  inst.set_transform(prisma::scene::Mat4::from_trs({float(i), 0.f, 0.f}, {}, {1.f}), false);
  scene.upsert_instance(std::move(inst));
}
// scene.total_unique_triangles() == shared_mesh->faces.size()
// scene.total_instanced_triangles() == 10000 * shared_mesh->faces.size()
```

### OpenPBR to legacy Studio bridge

```cpp
prisma::scene::LegacyInk ink{{0.9f, 0.9f, 0.9f}, 0.f, 0.05f, 1.52f, 0.f, 0.f, 0.f};
auto mat = prisma::scene::Material::from_legacy(ink);
auto roundtrip = mat.to_legacy(); // preserves color, metal, rough, ior, grain, coat, anisotropy
```

Note: opaque OpenPBR materials (`transmission_weight == 0.f`) map back to
`LegacyInk::ior == 1.f` so Studio treats them as opaque rather than transmissive.

### Film and unclamped HDR mode

```cpp
prisma::aov::FilmConfig cfg;
cfg.width = 1280;
cfg.height = 720;
cfg.max_sample_luminance = 0.f; // <= 0.f keeps true linear HDR (no clamp at 10)
cfg.aovs = prisma::aov::kDenoiseAovMask;
prisma::aov::Film film(cfg);
```

## Shared GPU ABI Layout (ABI Version 1)

Every struct is `alignas(16)`, standard-layout, trivially copyable, and uses
strictly 16-byte `vec4`/`mat4x4` rows in `examples/compute/scene_abi.wgsl`:

- `GpuInstance`: 288 bytes (`transform`, `inv_transform`, `normal_matrix`,
  `prev_transform` at 0/64/128/192; `ids` at 256; `flags` at 272).
- `GpuMaterial`: 208 bytes (10 `vec4f` OpenPBR/emission/grain/displacement rows
  at 0..144; `tex_ids_0` at 160; `tex_ids_1` at 176 with `transmission_priority`
  bitcast into `.w`; `surface_scales` at 192 with `normal_scale` in `.x`).
- `GpuLight`: 80 bytes (`position_gain` 0, `direction_rot` 16, `up_size_x` 32,
  `radiance_size_y` 48, `meta` 64).
- `GpuCamera`: 112 bytes (`eye_fov` 0, `target_focal` 16, `up_fstop` 32,
  `prev_eye_focus` 48, `prev_target_open` 64, `prev_up_close` 80, `meta` 96).
- `GpuFilmHeader`: 64 bytes (`dims` 0, `config` 16, `params` 32, `runtime` 48).
- `GpuBvhHeader`: 64 bytes (`bounds_min_pad` 0, `bounds_max_pad` 16, `counts` 32,
  `meta` 48 where `meta.x` is `0` for BLAS and `1` for TLAS).
- `GpuBvhNode`: 32 bytes (matches `Node` in `examples/compute/common.wgsl`).

## Binary Wire Protocol (Wire Version 1)

Little-endian 24-byte header (`struct.Struct("<IHHIIII")`):

1. `magic` (`u32`): `0x574D5250` (`"PRMW"`)
2. `version` (`u16`): `1`
3. `opcode` (`u16`): `0x0001..0x0080` (`Hello`, `Ack`, `Error`, `Geometry*`,
   `Instance*`, `TextureData`, `MaterialBatch`, `LightBatch`, `CameraState`,
   `FilmHeader`, `SceneSync`)
4. `resource_id` (`u32`): target `ResourceId` or `0`
5. `flags` (`u32`): `kFlagIncremental` (`1 << 0`), `kFlagEndOfBatch` (`1 << 1`)
6. `payload_length` (`u32`): capped at 256 MiB
7. `crc32` (`u32`): IEEE 802.3 CRC-32 of the payload (matches Python `zlib.crc32`)

## Verification

```sh
make check-contracts
```

Runs `build/test-contracts`, checks standalone compilation of all four headers,
performs C++ <-> Python binary wire round-trips (including corruption checks),
and verifies structural parity with `examples/compute/scene_abi.wgsl`.
