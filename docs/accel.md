# Prisma BLAS/TLAS Acceleration (`include/prisma/accel.hpp`)

Header-only C++20 two-level acceleration structure (`prisma::accel`) supporting
true geometry instancing with zero triangle duplication, selective refit,
automatic SAH degradation rebuilds, and Wave 0 GPU ABI export.

## Design

- **Standalone header-only:** compiles with
  `-std=c++20 -O3 -ffp-contract=off -Wall -Wextra -Wpedantic -pthread` and zero
  external dependencies.
- **`Blas`:** wraps `std::shared_ptr<const prisma::Mesh>` (and preserves an
  optional mutable handle when constructed from `std::shared_ptr<prisma::Mesh>`
  so `build()` / `refit()` run in-place without copying triangles). Exposes
  local bounds, unique triangle count, `trace<any>()`, and `pack_header()`
  (`GpuBvhHeader` with `meta[0] == 0`).
- **`Tlas`:** 12-bucket SAH BVH over world-space AABBs produced by transforming
  all 8 corners of each instance's local BLAS bounds. Uses cache-line-aligned
  64-byte `Branch` nodes, SIMD SSE2/NEON slab tests, fixed-stack near-first
  traversal, and per-subtree `ray_mask` / visibility pruning.
- **Object-space ray tracing:** `trace()` and `trace_any()` transform `ray.o`
  and `ray.d` by `instance.inverse_transform` without normalizing `ray.d`, so
  hit distance `t` remains exact in world space. On the winning closest hit,
  both shading and geometric normals are transformed with
  `instance.normal_matrix`.
- **Negative / mirror scale:** `upper3x3_det(transform) < 0` sets
  `InstanceHit::mirrored = true`. Transforming normals via `normal_matrix`
  (`(M^-1)^T`) keeps outward normals aligned without flipping them inward.
- **Selective refit and SAH monitoring:** `sync(const prisma::scene::Scene &)`
  compares geometry/instance versions, visibility, and masks (mutating scenes
  through `Scene` APIs such as `set_instance_transform` or `upsert_instance`
  advances `version`). When topology is unchanged, only affected leaves and
  their ancestors are updated. The normalized SAH metric is tracked
  incrementally; if `current_sah_cost / baseline_sah_cost` exceeds
  `sah_rebuild_threshold` (default `1.35x`), `sync()` automatically rebuilds the
  TLAS and resets the baseline.
- **GPU ABI export:** `pack_tlas_nodes()` emits stackless depth-first
  `prisma::abi::GpuBvhNode` entries matching `examples/compute/common.wgsl`
  (`count == 0` with skip offset `first` for internal nodes, `count > 0` for
  leaves). `pack_tlas_header()` sets `meta[0] == 1`. `pack_instances()` emits
  `prisma::abi::GpuInstance` entries in leaf order.

## Verification

```sh
make check-accel
```

Runs `build/test-accel` covering:
- Zero-copy `Blas` wrapping (const and mutable in-place `refit()`).
- Ray-hit parity (`t`, world position, shading normal, geometric normal,
  `trace_any`, truncated `tmax`, non-unit ray direction) vs a flattened world
  `prisma::Mesh` (`< 1e-4`).
- 10,000 instances sharing 1 `Mesh` (`unique_triangles == mesh.faces.size()`,
  `instanced_triangles == 10000 * mesh.faces.size()`).
- `Reuse` -> selective `Refit` -> forced SAH degradation triggering `Rebuild`.
- `ray_mask`, `visible = false`, mirror scale normals, geometry refit
  propagation, empty scenes, and stackless GPU ABI node traversal.

## 10,000-Instance Benchmark

```sh
make build/bench-instancing
python3 benchmarks/accel/run_instancing.py --output bench_10k.json
```

Builds 10,000 rotated/scaled instances of a 384-triangle torus (3,840,000
instanced triangles, 384 unique triangles) and records warm-up + median/p95
metrics for peak RSS (`VmHWM`), `build_ms`, `reuse_ms`,
`selective_refit_1pct_ms`, `selective_refit_10pct_ms`, `rebuild_ms` (after
forced SAH degradation), and multithreaded primary + shadow ray throughput.
