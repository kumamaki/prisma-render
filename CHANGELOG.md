# Changelog

## Unreleased

- 2026-12-21 · C++ library and examples: add [Prisma Portrait](docs/portrait.md): optional C++20 profiles, reference projection, skin finish, guided ribbon hair and coverage diagnostics. The synthetic Mira example includes CPU checks and a matched benchmark.

- Add opt-in Studio CPU path tracing via `--photo` and JSONL: sampled area lights and HDR panoramas, indirect illumination, GGX shading, local texture maps, vertex displacement, thin-lens focus and optional guided filtering. Keep Fast as the default.
- Add three Espresso V2 takes, an unchanged-geometry control with Cycles, and `make check-photo`.

- Add Prisma Studio: C++ procedural solids, named JSON parts and transforms, transactional live edits, bounds inspection and warm preview timings. Optional Manifold booleans are isolated from the core.
- Export animated GLB with recoverable Studio source, grouped OBJ, PNG and linear float OpenEXR. Add nine material presets, directional highlights and a thin clearcoat.
- Add Lab 03 Espresso with two finishes, verified through-bores, a mechanical sequence, an offline 3D viewer, CPU measurements and progressive WebGPU checks.

- Pack sibling BVH bounds for SSE2/NEON or scalar traversal, reuse reflection hits, refit animated geometry and buffer OBJ/PPM output. CPU examples select workers automatically; explicit overrides remain available.
- Add optional WebGPU rendering for Knot and Atelier, a self-contained browser demo, a hardware benchmark and paired CPU timings with output checksums.
- Add a perspective lens, RGB absorption, dielectric interfaces, bounded reflections and optional adaptive sampling. The original orthographic API is unchanged.
- Fix vertical softboxes, detect unbuilt meshes and invalid framebuffers, and propagate shader failures across worker threads.
- Add Atelier: a perfume bottle, metal finishes, a refraction grid, CLI edits, paired timing runs and a 96-frame motion study.

### 2026-12-20

- Added a standalone OBJ writer for triangle meshes and a procedural trefoil example with studio lighting and turntable output.
- Added checks for OBJ validity, mesh seams and frame sequences. Updated the quick start for anonymous cloning and separated library examples from research features.
- Documented a proposed multi-view modeling, material and animation benchmark.

### Earlier changes

- Document setup, scene authoring and test coverage in English. Add a standalone triangle and English viewer controls.
- Archive the isolated Néctar renderer, measured frames, timing data and reproduction harness.

- Add a reusable damped camera and an interactive Berry POP preview with switchable procedural HDR studio lighting. Share both fruit meshes with the CPU exporter.

- Extract the Prisma CPU renderer as a C++20 library with mesh traversal, softboxes, gel shading, orthographic sampling and PPM output.
- Add the Berry POP example and deterministic CPU tests.
