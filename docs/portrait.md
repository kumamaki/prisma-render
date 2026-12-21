# Prisma Portrait · Mira

[Prisma](../README.md) / [Header](../include/prisma/portrait.hpp) / [Example](../examples/portrait/)

Mira is a **photo-assisted bust**, not a 3D scan. An original, synthetic
portrait supplies color, facial detail and local hair direction. A fitted
mesh and thousands of tapered ribbons supply geometry. Compare the same
camera with and without the projected pigment:

| Frontal render | Neutral surface and fibers |
| :---: | :---: |
| ![Mira under a soft key](portrait/front.png) | ![Gray bust with chestnut strands](portrait/fibers.png) |
| **9° camera turn** | **First-hit hair mask** |
| ![View from the side](portrait/turn.png) | ![White where camera rays hit strands first](portrait/mask.png) |

## Reproduce offline

From the repository root, with a C++20 compiler, GNU Make and Python 3.9+
(standard library). Choose a new output directory.

```sh
make build/portrait
python3 examples/portrait/render.py --out build/mira --width 768 --spp 24
make check-portrait
make benchmark-portrait
```

The wrapper expands [mira.ppm.gz](../examples/portrait/mira.ppm.gz) in a
temporary directory, reads linear color through the existing Studio P6
loader and writes PNGs from Prisma's RGB output. The chart is a fictional
adult generated with OpenAI image generation for this example, stored as
lossless 1254 × 1254 RGB8. No third-party photograph, likeness fit, model
download, inference service or GPU is required at runtime.

- `--width` sets the square frame size (32–4096); `--spp` sets fixed
  samples per pixel (1–256). Defaults: 512 and 12.
- `--workers` selects CPU threads (1–128, default 3).
- `--bundles` sets attempted guides (0–16000, default 9000). Some start
  outside the hairline or end early. Each accepted guide produces up to
  seven strands. Try `--bundles 0`: hair color remains in the beauty view
  but the mask goes black. The mask counts geometry, not dark pixels.
- The four files are `front.png`, `turn.png`, `fibers.png` and `mask.png`.
  Fibers mode uses the same guide field but no sampled color. The mask
  PNG has a display curve; use the reported linear fractions for analysis.

## Use the header with another subject

Include only `<prisma/portrait.hpp>` for the helpers. Chart X points right,
Y down, and Z toward the frontal camera. Depth uses the same scale as X.
Here is a small, deliberately generic section model:

```cpp
#include <prisma/portrait.hpp>

int main() {
  using namespace prisma;
  using namespace prisma::portrait;
  Section rows[] = {{0, 43, 57, 0, 8}, {50, 10, 90, 0, 40}, {100, 40, 60, 0, 12}};
  Profile bust(rows);
  auto relief = [](float x, float y) {
    return 8 * bell((x - 50) / 6) * bell((y - 58) / 12);
  };
  Mesh mesh;
  bust.append(mesh, 96, 80, relief);
  Root strand[] = {bust.attach(50, 25, relief), bust.attach(53, 21, relief),
                   bust.attach(57, 17, relief)};
  strand[1].p += strand[1].n * 2;
  strand[2].p += strand[2].n;
  ribbon(mesh, strand, .35f);
  mesh.build();
}
```

1. **Shape.** Supply strictly increasing sections
   `{y, left, right, centerZ, depthRadius}`. The profile owns its rows.
   Interpolated elliptical rings and a front-only relief callback define
   the surface. `attach` clamps to its extent and estimates the normal by
   finite differences. It uses the same continuous surface as `append`;
   very coarse tessellation can visibly separate roots from triangles.
2. **Reference.** `Reference(rgb, width, height)` borrows a row-major
   span of linear RGB vectors. Keep them alive and immutable while rendering.
   Sampling is bilinear with edge clamping, in pixel-center coordinates.
   `Projection{origin, right, down}` uses dot products in object space;
   the axes map displacement to pixels. Supply a fallback color for
   back-facing regions rather than mirroring the face through the head.
3. **Groom.** `Reference::direction` uses a local structure tensor. A signed
   guide resolves the two possible directions and wins where image detail
   is weak. `comb` takes a writable path, root, step length, signed flow
   and boundary predicate and returns the valid prefix length. Lift offsets
   onto the profile, then call `ribbon` with a radius and optional attributes.
   Strands use `Accent`, store the tangent in `Vertex::local`, and preserve
   `attr` for the shader. They are thin ribbons, not cylindrical hairs.
4. **Shade and measure.** `skin` returns a Prisma `Finish` with a procedural
   bump, roughness, gloss and a wrap parameter. The example samples a soft
   key with shadow rays and a tangent-based highlight. `coverage` averages
   the red channel in a half-open pixel rectangle of a linear mask frame.

The [fitted sections, landmarks and sweep](../examples/portrait/mira.hpp)
are example data. A different portrait needs its own fit; replacing the
texture alone does not reconstruct a head. The reference retains highlights
and shadows, eyes and lips are relief rather than separate anatomy, and
hidden surfaces are approximations. Use for near-frontal shots, not a full
orbit, a rigged character or physically independent relighting. This is an
opt-in C++ example, not a Studio JSON node or a new default renderer.

## CPU measurements

At 768 × 768 and 24 samples/pixel the mask above measured **98.00%**
first-hit fibers in the crown and **87.73%** in a smaller patch at the
part. The rectangles are defined in [main.cpp](../examples/portrait/main.cpp):
X 37.5–62.5%, Y 12.5–20% and X 36–38%, Y 16–23%, respectively, with
boundaries rounded down. Neither value measures resemblance or whole-head
density.

Example run: AMD EPYC-Milan, GCC 15.2, default Makefile flags, **three
worker threads**, 512 × 512, 12 samples/pixel, fixed frontal camera.

| Attempted bundles | Strands | Triangles | Geometry | BVH build | Sampling |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 308,976 | 58 ms | 231 ms | 519 ms |
| 9,000 | 34,685 | 959,374 | 367 ms | 689 ms | 774 ms |

Each row is a separate warm-up followed by three new runs. The script
checks RGB bytes against the warm-up and reports the median of each
phase. Every frame traces 3,145,728 primary samples. Timings exclude
chart decoding, process startup and output encoding; they are not latency
guarantees or a comparison with another renderer. Floating-point and
sampling differences across compilers may affect counts and pixels.
