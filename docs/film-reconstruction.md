# Film Reconstruction Pipeline (Wave 1)

This document covers the standalone C++20 header-only film export, variance-driven adaptive
sampling, edge-stopping spatial denoising, temporal reprojection, and optional OpenImageDenoise
(OIDN) bridge introduced in `engine/film-reconstruction`.

## Headers

- `include/prisma/exr.hpp` (`namespace prisma::exr`): zero-dependency OpenEXR 2.0 uncompressed
  scanline float32 writer and reader supporting arbitrary channels sorted alphabetically per the
  OpenEXR specification.
- `include/prisma/reconstruct.hpp` (`namespace prisma::reconstruct`): `AdaptiveController`,
  `denoise_atrous`, `TemporalAccumulator`, PFM helpers, and `OidnBridge`.

Both headers compile standalone with:
`-std=c++20 -O3 -ffp-contract=off -Wall -Wextra -Wpedantic -pthread`.

Frozen Wave 0 contracts (`aov.hpp`, `scene_ir.hpp`, `gpu_abi.hpp`, `wire.hpp`) and legacy files
(`include/prisma/render.hpp`, `studio/develop.hpp`) remain untouched.

## Multi-AOV OpenEXR Export

`prisma::exr::pack_film(film, mask, apply_exposure)` exports enabled channels from
`prisma::aov::Film` in alphabetical ASCII order:

- `B`, `G`, `R`: linear beauty without tone mapping or clamping (preserves HDR values above `10.0`).
- `albedo.B`, `albedo.G`, `albedo.R`
- `depth.Z`
- `geo_normal.X`, `geo_normal.Y`, `geo_normal.Z`
- `instance_id.I` (float32 exact integer range up to `2^24`)
- `motion.X`, `motion.Y`
- `normal.X`, `normal.Y`, `normal.Z`
- `samples.N`
- `variance.V`

`write_film_exr` writes the file; `read_exr` and `decode_exr` validate magic, version, flags,
compression, channel layout, data window, and scanline bounds before returning bit-exact float32
channel planes.

## Adaptive Sampling

`AdaptiveController` reads Welford luminance variance directly from `prisma::aov::Film` and computes:

`relative_std_error = sqrt(variance / n) / max(luma, luma_floor)`

Pixels begin with `min_adaptive_spp` pilot samples. Active pixels (those exceeding
`adaptive_threshold` and below `target_spp`, optionally expanded to tiles or 4-connected neighbors)
receive `batch_spp` samples per round until convergence or `target_spp`. Sample sequences are keyed
deterministically by `(x, y, sample_index)`, keeping outputs bit-identical across thread counts.
Passing a `Film` without `Aov::Variance` when `adaptive_threshold > 0` throws explicitly.

## Spatial A-Trous Denoiser

`denoise_atrous` executes 1 to 6 iterations (default 4, steps 1, 2, 4, 8) using a separable 5x5
B3-spline kernel with edge-stopping weights on:

- `instance_id` (strict zero weight across distinct instances or foreground/background),
- shading normal (`pow(max(0, dot(n0, n1)), sigma_normal)`),
- depth (slope-tolerant relative depth delta),
- albedo,
- variance-scaled luminance (with optional 3x3 Gaussian variance prefilter and variance
  propagation across iterations).

Optional `demodulate_albedo` performs filtering in the irradiance domain with zero-albedo guards.

## Temporal Reprojection (SVGF-style)

Motion vector convention: forward pixel displacement `curr_xy - prev_xy`, so previous-frame lookup
samples `(x - motion.x, y - motion.y)`.

`TemporalAccumulator` performs:

1. Optional albedo demodulation (`demodulate_albedo = true` when `albedo` is present) so bilinear
   reprojection operates in the smooth irradiance domain without smearing sharp surface textures.
2. Disocclusion-aware bilinear reprojection rejecting taps that fail `instance_id` equality,
   relative depth delta (`depth_rel_threshold`), or normal angle (`normal_cos_threshold`).
3. Statistical luminance outlier rejection (`reject_luminance_outlier`, `outlier_sigma = 3.5`)
   using the Welford variance AOV to reset history on moving shadows and lighting transitions.
4. 3x3 same-instance neighborhood clamping (`mean +/- clamp_sigma * sigma`) to bound ghosting on
   sudden lighting or shadow transitions.
5. Adaptive exponential blending (`alpha = max(alpha_min, 1 / history_len)`) with spatial variance
   blending for newly disoccluded pixels (`history_len < 4`).

## Optional OpenImageDenoise (OIDN) Hook

`OidnBridge` never links OIDN obligatorily into the header-only core:

- At compile time, defining `PRISMA_ENABLE_OIDN` when `<OpenImageDenoise/oidn.h>` is present
  enables the C API path.
- At runtime, `OidnBridge::probe()` checks for `oidnDenoise` in `PATH` (or explicit `cli_path`) and
  invokes it via POSIX `fork`/`execv` (no shell) using temporary little-endian PFM buffers.
- When unavailable or failing (with `fallback_to_atrous = true`), it falls back cleanly to
  `denoise_atrous` and reports `fell_back = true` with a diagnostic `status_message`.

## Verification

```sh
make check-film
python3 benchmarks/film/run_temporal.py --out temporal_report.json
```
