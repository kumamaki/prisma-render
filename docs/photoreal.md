# Photoreal · Studio rendering

[Studio](studio.md) · [Espresso V2 and the Cycles control](../benchmarks/espresso/photo/README.md)

**Fast** is the default Studio renderer. Use it to frame a shot and try edits.
**Photoreal** is a path tracer with CPU default and [optional WebGPU](compute.md#studio-photoreal-on-webgpu). Pass a second JSON file to
`--photo`; there is no need to convert the scene or recompile between takes.
It also works with your own Studio models.
For motion blur and PNG sequences, see [Animation](animation.md).

From the repository root, with the same C++20 and Python toolchain as Studio:

```sh
make build/studio
s=benchmarks/espresso/espresso.json
p=benchmarks/espresso/photo
./prisma preview "$s" --width 512 --out out/fast.png
./prisma render "$s" --photo "$p/studio.json" --width 512 --spp 64 --out out/studio.png
./prisma render "$s" --photo "$p/control.json" --width 384 --spp 64 --out out/linear.exr
```

Use fresh output paths. The first command after compilation uses Fast. The
second and third use the same **original** scene; for the remodeled cup and
the three final takes use [takes.py](../benchmarks/espresso/photo/takes.py).

For a **different model**, try the [brass dial example](../README.md#build-your-own-scene).
Its `--photo examples/studio/tabletop.json` settings use two lights, the
bundled HDR panorama and a marble floor without assuming any material names.
For a neutral comparison, use `--photo benchmarks/espresso/photo/control.json`
or point `--photo` at a file containing `{}`. For the panorama alone, save:

```json
{
  "hdri": "benchmarks/espresso/photo/studio.hdr",
  "rotation": 43,
  "denoise": true
}
```

Only add a `textures` entry for a slot that exists in your model. The
Espresso-specific `studio.json` names six such slots; it isn't a universal preset.

## Live sessions

The `photo` key in a render/preview request is an object, not a filename.
An empty object chooses a neutral environment, one area light and a grey
floor. The camera still comes from the scene. Photoreal replaces the Fast
backdrop and lighting; it does not reuse the Fast contact-shadow heuristic.

```sh
./prisma live benchmarks/espresso/espresso.json <<'JSONL'
{"render":{"width":256,"spp":32,"photo":{"f_stop":8,"focus_mm":854,"ev":-0.3,"denoise":true},"out":"out/focus.png"}}
{"preview":{"width":256,"out":"out/edit.png"}}
JSONL
```

The second request returns to Fast. Photo settings are per render, not
stored in the model, GLB or OBJ. A material name always addresses a palette
slot, not a mesh index. Asset paths are relative to the **process working
directory**, including in settings files. Use local, trusted files. The
model and embedded GLB recipe cannot implicitly request asset reads.

## Settings

All distances below are in millimetres, angles in degrees, colors in linear RGB.

| Key | Meaning |
| --- | --- |
| `hdri` | Local latitude-longitude Radiance RGBE image, standard RLE, -Y +X, width 8–4096, height 1–2048. Not OpenEXR input. |
| `rotation`, `gain` | Panorama yaw about +Y and linear intensity multiplier. Defaults 0 and 1. Without an HDRI the world is 0.16 times gain. |
| `sky`, `haze` | A physical clear sky with its sun, and dust in the air. See [Sun, sky and haze](import.md#sun-sky-and-haze). |
| `lights` | Any number of one-sided rectangles. Each has `pos`, `target`, `size` [width, height] and `radiance` [r, g, b]. With an HDRI an empty list means panorama only. |
| `floor`, `floor_radius`, `floor_rough` | Albedo, radius (0 disables the floor), roughness. Defaults [0.4,0.4,0.4], 10000, 0.55. The floor is at y = 0. |
| `marble`, `sweep` | Optional procedural stone or a continuous studio sweep. The latter takes `angle` (front direction from +Z), `start` (distance behind the origin) and `radius` (bend). With a sweep, floor_radius is half-width and front reach. |
| `focal_mm` | Overrides scene FOV using a 36 mm square film gate. Otherwise the focal length is inferred from the FOV. |
| `f_stop`, `focus_mm` | Thin lens with circular entrance pupil of diameter focal length / f-number. Default pinhole. Focus plane perpendicular to the optical axis, at the target unless overridden. |
| `ev` | Display exposure compensation in stops, −12 to 12. Independent of aperture. |
| `bounces` | 1–32 scattering events, default 7. Not Fast's `--depth`. |
| `denoise` | Optional three-scale variance filter guided by pinhole depth, normals and instance ID. Disabled by default. Display outputs only, above one sample. |
| `textures` | Object keyed by existing material name. Omit unused slots. |

For example, one local texture set:

```json
{
  "textures": {
    "walnut": {"pattern": "wood"},
    "brush": {
      "plane": "xz", "scale_mm": 90,
      "color": "maps/tint.ppm", "roughness": "maps/finish.ppm",
      "normal": "maps/detail.ppm", "height": "maps/height.ppm",
      "displacement_mm": 0.15
    }
  }
}
```

Maps are tiled bilinear binary P6 RGB8 files (255, LF after max value, no
comments), up to 4096 on either axis, 16 Mi texels combined. Color maps are
decoded from sRGB and multiplied by the base color. Roughness uses linear red.
Normal RGB encodes tangent-space XYZ in [0,1] (+green points up the image).
Local `xy`, `xz` (default) or `yz` coordinates project onto a square centered
at the local origin. Vertex displacement uses (linear red − 0.5) times
`displacement_mm` along the remaining positive local axis. It rebuilds a
private BVH, not the live model. There is no automatic subdivision: use a
dense mesh and a modest height to avoid folding it. The procedural patterns
are `plain`, `wood` (growth rings and pores along local Y; `scale_mm` 50 is life
size, 25 halves the figure), `brushed`, `glaze`, `foam`, `liquid`,
`weave` (crossed threads) and `peel` (pitted fruit skin).
The last two are surface models, not fluid simulation. For glass, Studio's
IOR and absorption apply instead of opaque shading maps.

## Sampling, denoising and display options

These keys also go in the `--photo` file. All default to off, and a file
without them renders byte for byte as before.

| Key | Effect |
| --- | --- |
| `blue_noise` | `true` replaces per-pixel random shifts with one image-wide Sobol sequence in Morton order. Neighbouring pixels then cover the integrand together. |
| `seed` | 0 to 65535. A different, repeatable noise pattern. |
| `oidn` | `true` denoises display output with Intel Open Image Denoise and albedo and normal guides. Prisma does not ship or link it. Install version 2 and, if it is not on the library path, set `PRISMA_OIDN` to the full path of `libOpenImageDenoise`. Rendering stops with an error when it is missing. |
| `detail` | With `denoise`, filters light apart from surface colour, so the built-in filter keeps marble veins and wood grain. |
| `noise` | 0 to 1, for example `0.05`. Stops sampling a pixel when its estimated visible error is below this value; `spp` becomes the ceiling. Use it to stop at a quality; at equal time it added 0 to 0.6 dB over uniform sampling in our shots. Not available with several shutter slices. |
| `tonemap` | `aces` (default), `agx`, `agx-punchy` or `neutral`. AgX desaturates highlights like film. Neutral is the Khronos operator that keeps product colours below the highlight shoulder. |
| `glare` | 0 to 0.5. Share of light scattered around bright areas, as inside a lens. |

For most stills, start with:

```json
{"blue_noise": true, "oidn": true}
```

at 32 to 64 samples. Without OIDN, use `{"denoise": true, "detail": true}`
at 128. See the [measured quality and times](../benchmarks/v3/README.md).
EXR output is always linear and undenoised.

On Linux with GCC, `make tuned` builds the worker with a profile of three
small frames. It renders the same pixels faster.

## Physical material options

Put these optional keys in the `--photo` settings file, not the model.
They default to off. `energy` accepts `true`/`false` or `1`/`0`; the other
three accept numbers from 0 to 1, with 0 disabling the effect.

- **`energy`** reduces the darkening of rough metals. It multiplies the
  opaque GGX specular value by `1 + F0 * (1 - E) / E` per RGB channel.
  `E` is the directional single-scatter reflectance of white GGX at the
  view cosine and lobe width, taken from a lookup table. Anisotropic
  lobes use the geometric mean of their two widths as an approximation.
  This is Turquin's 2019 practical multiple-scattering approximation
  (related to Kulla and Conty's 2017 model), not a separate, reciprocal
  multiple-scattering lobe. It does not change the diffuse layer.
- **`metal_edge`** tints the bright glancing reflection of metals. At 82°
  from the microfacet normal, it interpolates the metallic part of Schlick
  reflectance toward the base color. Specifically, with `c = cos(angle)`
  and `q = cos(82°)`, subtract `metal_edge * metal * (1 - baseColor) *
  c * (1 - c)^6 / (q * (1 - q))` from Schlick and clamp to [0, 1].
  Normal incidence and the exact grazing limit stay the same. This is
  the F82-tint curve shape from Hoffman's F82 model and the F82-tint
  formulation described by Kutz et al. (OpenPBR Surface).
- **`glass_rough`** blurs both the reflection and transmission of glass
  (`ior > 1`). It supplies a render-wide roughness, with GGX width
  `max(0.001, glass_rough^2)`. It uses Heitz's 2018 visible GGX sampling
  and the microfacet refraction model of Walter et al. (2007). Fresnel
  selects reflection or transmission; the surviving ray is weighted by
  the outgoing Smith masking term (`G2 / G1` for separable Smith).
  Rays that leave through the wrong side of the mesh are discarded.
  Rough glass still has no direct-light sampling at the interface.
- **`dispersion`** separates colors through glass. The Cauchy-inspired IOR
  is `ior + (ior - 1) * 0.06 * dispersion * k`, with `k` equal to −1,
  0 and +1 for red, green and blue. At the first refraction, choose one
  band uniformly, keep that band for the rest of the path and multiply
  its weight by three. The first reflection/transmission choice uses
  average Fresnel with a per-band probability correction, so neutral
  light stays neutral on average in a white environment without tint or
  truncation. Colored fringes are noisier at low sample counts. This is
  a three-band approximation, not continuous spectral rendering.

## What is integrated

At opaque hits the worker samples a diffuse and anisotropic GGX mixture,
as well as a uniform choice of area light and a luminance-weighted panorama
direction. A coarse index narrows the panorama CDF search without replacing
its probabilities. Blocked light samples skip the texture lookup. Multiple
importance sampling gives the light and BSDF estimators
complementary power weights. For the diffuse layer, a precomputed 33 × 33
table of GGX directional reflectance accounts for transmission through the
interface in both directions. The floor and paper sweep receive and occlude
the same paths as the geometry.
Specular interfaces use dielectric Fresnel splitting by random selection,
with RGB absorption along the transmitted segment. Indirect transport uses
a finite path budget and Russian roulette at opaque hits from the fourth
scattering step onward. Scrambled Sobol coordinates stratify the ten path dimensions
per bounce. Per-pixel sample order is independent of worker scheduling.

This is a bounded product renderer, not an unbiased reference integrator.
The shared integrator caps each sample at 10 per channel; high-energy paths
can lose intensity. The coating narrows the reflection lobe rather than
tracing a separate film. Glass tracks a single current medium, not a nested
stack. Small caustics and dial details behind glass can be noisy; the
filter can soften fine features and is not temporally stabilized. Vapor is
the existing primary-ray effect. PNG/PPM apply exposure, a fitted filmic
shoulder and sRGB. EXR skips exposure, filtering and tone mapping, but not
the sample cap. Use `--device gpu` for supported WebGPU stills. Combining `--photo` with
`--webgpu` or `--depth` is rejected instead of silently reverting to Fast.
