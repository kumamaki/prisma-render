# Geometry & Animation (`geometry-animation`)

Wave 2 pillar of Prisma Engine v2 providing two standalone header-only C++20 modules under `include/prisma/` with zero external dependencies:

- `include/prisma/curves.hpp` (`namespace prisma::curves`): native curve/fiber rendering and hair BCSDF directly over `prisma::scene::CurveSet`.
- `include/prisma/deform.hpp` (`namespace prisma::deform`): animation evaluation, morph targets + linear blend skinning (LBS) with in-place `prisma::accel::Blas::refit()`, TRS/SLERP transform motion blur (`MotionTlas`), and adaptive crack-free Catmull-Clark subdivision.

## Native Curves & Hair BCSDF (`include/prisma/curves.hpp`)

- Supports `degree == 1` (linear variable-radius tapered segments) and `degree == 3` (uniform cubic B-spline or connected cubic Bezier spans) directly from `prisma::scene::CurveSet` without converting strands to triangle meshes.
- Linear intersection solves the analytic tapered-cylinder quadratic with optional spherical endcaps. Cubic spans are converted to Bezier form on the fly, pruned with a conservative ray-space convex-hull slab check, and subdivided adaptively via de Casteljau down to leaf tapered segments.
- `CurveBlas` builds a compact 12-bucket SAH BVH over exact control-hull AABBs expanded by local radius and supports in-place `refit()`.
- `CurveInstance` transforms rays into object space without normalizing `ray.d`, preserving exact world-space `t` and transforming normals via `normal_matrix`.
- `HairBsdf` implements the Chiang et al. (2016) / Marschner BCSDF with `R`, `TT`, `TRT`, and residual `TRRT+` lobes, melanin-based RGB absorption (`eumelanin`, `pheomelanin`), cuticle tilt `alpha`, longitudinal roughness `beta_m`, azimuthal roughness `beta_n`, and IOR (default `1.55`). It operates in solid-angle BCSDF measure (no extra `|cos(theta_n)|` factor) and passes the white furnace energy-conservation test (`< 0.03`).

## Deformation, Motion Blur & Subdivision (`include/prisma/deform.hpp`)

- `evaluate_clip()` samples `TransformTrack` and `MorphTrack` across `Step`, `Linear`, and `CubicSpline` interpolation, resolves joint globals in topological order (cycle-guarded), and produces `skin_palette[j] = joint_global[j] * inverse_bind[j]`.
- `DeformWorkspace` stores the immutable rest pose, builds `prisma::accel::Blas` once, blends morph targets and 4-joint normalized LBS weights into a reused `prisma::Mesh`, recomputes consistent vertex normals, and runs `Blas::refit()` with zero per-frame topology rebuilds or buffer reallocations.
- `MotionTlas` decomposes `prev_transform` and `transform` into TRS (handling reflected matrices cleanly), interpolates with linear T/S and shortest-arc SLERP R, builds a conservative swept AABB with angular-sagitta padding for rotations, and executes deterministic thread-safe ray queries at normalized `ray_time` in `[0, 1]`.
- `subdivide_catmull_clark()` and `adaptive_subdivide()` refine arbitrary polygonal meshes (triangles, quads, n-gons) using exact Catmull-Clark face/edge/vertex stencils, preserving boundary creases and UVs, and stitching unrefined neighbor edges to avoid T-junctions. `PolyMesh::to_prisma_mesh()` triangulates with consistent outward winding and smooth normals.

## Verification

- `make check-geoanim` runs standalone `-Werror -fsyntax-only` compiles for both headers, the C++ unit suite (`tests/geoanim.cpp`), and end-to-end glTF PRMW integration via `studio/gltf_import.py` on `RiggedSimple.glb` and `SimpleMorph.gltf`.
- `benchmarks/geoanim/run_geoanim.py --output <path.json>` measures 16,384 native cubic fibers (RSS/footprint vs hexagonal prism estimate, build time, MRays/s), skinning+refit ms, morph+refit ms, motion blur coverage/cost, and Catmull-Clark convergence.
