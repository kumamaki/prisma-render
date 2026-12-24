# Create with Prisma

For an agent with local command execution, or a human writing a scene. Prisma builds
the model and renders the pixels. **You** interpret the brief, choose dimensions and
inspect the result. No Blender, Three.js, Node, hosted service, API key or GPU is
needed here. Use a C++20 compiler, GNU Make and Python 3.9+ on a little-endian
machine. Run from the repository root. Choose a fresh output path every time.

## From a brief to a deliverable

1. Identify the subject, scale, parts, repeated features, viewpoint, material
   references and motion. Separate known dimensions from estimates. With a
   reference, save the original unchanged. Decide how to judge the result **before**
   tuning it. Use the same settings for all candidates.
2. Block out the silhouette. Choose the closest example **or** write a short
   generator. Work in mm, Y up, floor at Y=0. Name the parts you want to edit.
   A parent is a local frame, not a boolean union.
3. Validate and render cheaply. Look at the front, side and back. Correct proportions
   and contact before spending samples on materials. Never treat a clean exit as
   visual approval.
4. Inspect the matching camera at final aspect. Compare features, not just a
   silhouette score: openings, bevels, refracted edges, texture direction, highlight
   shape and shadows. For motion, inspect intermediate poses and silhouettes.
5. Deliver the editable JSON, settings, source generator when applicable, PNG or
   linear EXR, requested GLB or OBJ and the measurement report. Identify unresolved
   mismatches. Do not silently lower resolution, samples or depth.

### A complete run

```sh
make build/studio
./prisma create perfume --out out/perfume.json --lighting out/light.json
./prisma review out/perfume.json
./prisma preview out/perfume.json --width 320 --out out/draft.png
./prisma set out/perfume.json parts.flacon_cap.height 25 --out out/tall.json
./prisma review out/tall.json --frame --out out/framed.json
./prisma challenge out/framed.json --photo out/light.json --out out/trial \
  --width 384 --spp 24 --workers 3 --runs 3
./prisma render out/framed.json --photo out/light.json --device cpu \
  --width 1080 --spp 128 --out out/final.png
./prisma export out/framed.json --out out/product.glb
```

The settings file is independent. If you rename materials, update its texture keys.
For many edits use [a persistent session](studio.md#keep-a-worker-alive). For the
interactive editor, import the JSON in [Studio](studio-editor.md) or choose a
study directly. Use `?device=cpu` to bypass WebGPU and WebGL. Export your
edited scene as JSON or GLB. Inspect the actual CPU image for lighting and
material judgments rather than the interactive preview.

| Study | First edit to try | Review |
| --- | --- | --- |
| perfume | Glass wall profile, amber fill, droplet count in Python | Side wall and meniscus |
| berry | Drupe positions and fiber curves | Contact, silhouette, surface variation |
| machine | Existing Espresso lever and dial | Pivots at different times |
| sneaker | Additive upper and subtractive heel brush | Collar opening and shoelaces |
| character | Elbow keyframes, expression, hair strands | Wrist and face at 0.4 s |
| dress | Skirt flare and acceleration | Pinning, hem and leg clearance |
| splash | Lattice pitch, velocity or obstacle | Contact at 0.133 s |
| duet | Transform each named root | Occlusion, feet and interaction |

These are editable **studies**, not finished customer assets. The figures are
stylized articulated meshes, not reconstructed people. See [the generators](../examples/create/studies.py).

### Start from nothing

```python
from studio.create import Scene, brush

s = Scene(eye=(100,105,280), target=(0,60,0))
s.material("glaze", "porcelain", color=[.25,.55,.38])
s.material("bronze", "polishedBrass")
s.sculpt("body", "glaze", [
    brush([0,45,0], [42,45,42]),
    brush([0,86,0], [23,33,23]),
    brush([0,110,0], [15,25,15], carve=True),
], blend=5, resolution=56)
s.part("foot", "cylinder", "bronze", radius=23, height=6, bevel=1, pos=[0,3,0])
s.save("vase.json")
s.render("vase.png", width=384, spp=16, device="cpu")
```

The [Python API](../studio/create.py) also builds hollow bottles with a separate
fill, cap and deterministic condensation; articulated figures with an optional
cloth skirt; camera orbits; and keyframed equal-density bouncing spheres.
Use `Scene.group` and `Scene.part` for all [Studio shapes](studio.md).
The recipe is the editable result. Changing a generator parameter, such as
bottle diameter, means running the generator again, not editing linked constraints.

## A photo is evidence, not a 3D scan

```sh
./prisma fit reference.png --height 175 --mode loft --depth-ratio 0.72 --out out/fit.json
./prisma review out/fit.json --reference reference.png
./prisma challenge out/fit.json --reference reference.png --side unseen.png --out out/match
```

Use a single upright subject in a front-on, low-perspective image, with transparency
or a clean contrasting background. Input: non-interlaced RGB/RGBA PNG, plain-header
binary P6, or JPEG with optional Pillow. Limit: 32 MiB, 16,777,216 pixels. Large
images are sampled at up to 1,024 pixels on their longest side. Transparent
corners select alpha ≥128; otherwise distance from the corner median must exceed
`--threshold` (default 32, max RGB channel). Inspect the segmentation assumptions.
The foreground's mean colour is only an albedo starting point.

- **lathe** (default) revolves row widths about a single axis, for bottles and jars.
- **loft** follows row midpoints and widths, with assumed elliptical depth.
  JSON sections are `[y, centerX, centerZ, radiusX, radiusZ]`, strictly increasing Y.
  Both profiles use at most 96 sections and fill any gaps in a row.
- **hull** follows the binary mask, including holes. A second, right-hand view
  (`--side`) constrains depth; otherwise the front mask is extruded. Use
  `--depth-ratio` only for a single-view loft, hull or inflate (default depth
  0.65 times the width; for loft it applies to each section).
- **inflate** lifts inscribed disks into a rounded envelope. Slender parts stay
  thinner than the body. This is useful for soft shapes and handles. A flat
  feature can become curved. It is a geometric assumption, not measured depth.

```sh
./prisma fit front.png --mode hull --side right.png --height 99 --out out/hull.json
./prisma fit front.png --mode inflate --height 99 --out out/round.json
```

Both mask modes store binary strings (top row first, at most 192 × 192) and
`size:[width,height,depth]` in the JSON. The front camera is at +Z, looking
toward -Z. A right camera at +X sees -Z on the right. The two silhouettes must
have the same up axis and describe the same object; each is tightly cropped
and scaled to the supplied height. The mask grid uses 8–96 cells on the longest
3D axis (96 from `fit`); features smaller than a cell can disappear.

An image given to `fit` is training evidence. For a held-out test, give the
second image only to `review` or `challenge`, **not** to `fit`. Side scores use
a +90° orbit relative to the document camera. Check the rotated framing.
Neither mode estimates hidden cavities, reflectance, real scale or part
boundaries. For example, a mug may need a hollow lathe plus a separate curved
handle, not a single shape. Inspect an oblique view even with two good scores.

## Native geometry and motion

```json
{
  "shape":"sculpt", "material":"glaze", "resolution":48, "blend":3,
  "brushes":[
    {"center":[0,24,0],"radii":[23,24,20]},
    {"center":[0,44,0],"radii":[14,18,13],"carve":true}
  ]
}
```

The [C++ sculpt module](../include/prisma/sculpt.hpp) composes any number of ellipsoid
brushes in order. Positive brushes add, `carve` subtracts; start positive.
Blend is a smooth transition in field units. Resolution (8–512) is the longest
grid dimension before padding. Small details can vanish. A shared surface net
switches to welded tetrahedra on ambiguous faces; this can increase triangle count.
Use [Studio CSG](studio.md#booleans-optional) instead for exact solid operations.

```json
{"shape":"cloth","material":"fabric","pattern":"sheet","width":100,"drop":100,
 "columns":25,"rows":25,"floor":-68,"obstacles":[[0,-50,0,25]],"pos":[0,68,0]}
```

```json
{"shape":"liquid","material":"water","lattice":6,"pitch":6,"width":90,
 "floor":-80,"velocity":[50,-10,0],"pos":[0,80,0],"resolution":56}
```

[Native dynamics](../include/prisma/dynamics.hpp) run in **local coordinates**.
Each shape has a floor, fixed sphere obstacles `[x,y,z,r]`, acceleration
(default `[0,-9810,0]`), start and duration (default 0 and 4 s). Samples are
rounded to 120 Hz, hold outside the interval, and can be scrubbed backward.
A negative start pre-rolls the simulation. Eight bounded checkpoints retain
local state; an edit that changes physical parameters starts a new solve.

- Cloth uses Verlet integration and stretch, shear and bending constraints.
  `sheet` drops horizontally; `flag` and `skirt` pin their top row. The skirt
  uses width as waist diameter and flare as hem multiplier. Columns 6–512,
  rows 3–512. Open borders are expected. No self-collision, pattern sewing
  or automatic interaction with unrelated meshes.
- Liquid uses a seeded grid of 2³–48³ particles, local neighbour queries,
  iterative density projection and kernel meshing. Pitch is centre spacing;
  width is the square tank interior. Visual approximation, not CFD. No
  viscosity calibration, exact volume guarantee or two-way rigid coupling.
- A moving parent transports the local simulation. It does not drive inertial
  forces. GLB preserves rigid tracks and the **selected mesh pose** by default.
  Use `--bake-cloth SECONDS --keys N` to export linear position and normal morph
  targets from 0 to the requested end time (2–33 keys, up to 4 s). Check your
  viewer's morph limits. Changing liquid topology cannot become a morph track:
  render a sequence or export individual poses. The JSON recipe can re-simulate.
  A long simulation or fine sculpt still runs, with a line in `notes`.

```sh
./prisma create dress --out out/dress.json --lighting out/dress-light.json
./prisma export out/dress.json --bake-cloth 1.6 --keys 25 --out out/dress.glb
./prisma animate out/dress.json --photo out/dress-light.json --start 0 --end 1 \
  --fps 24 --width 512 --spp 16 --slices 4 --out out/frames
```

## Review and measurements

`review` casts a 192² pinhole first-hit ID buffer. It reports unobserved parts
(glass counts as a hit), contacts with the frame, aggregate floor offset, isolated
bounding boxes and a welded, directed edge audit per unique mesh. These are
diagnostics, not proof of visibility through glass, watertightness or absence of
intersections. `--frame --out NEW` adjusts target and distance in up to five
iterations; `--ground` also moves supported static roots to the floor. Do not
ground a levitating object intentionally. The original is never overwritten.

`challenge` saves three Fast views, the source, requested photo rig, GLB, a
warmup, measured PNGs, a different-worker-count control and `report.json`.
It records the worker, recipe, rig, external texture/HDR and image hashes.
Keep the original assets: their relative paths are not rebased or bundled. Median total time includes
render, readback, encoding and file write, not process startup, geometry update,
inspection, GLB or hashing. Scene update and review are separate. Cross-checks
compare bytes **within this run**. A mismatch is an error. Reference silhouette
IoU compares 160² centred masks normalized by longest side; it ignores absolute
placement and scale. Mean foreground RGB deltas are signed, not a perceptual score.
When `focal_mm` overrides the recipe, check views and masks use that field of
view. The pinhole diagnostics do not include displacement, depth of field,
refraction or motion blur.

With `--reference` or `--side`, inspect `front-diff.png` or `side-diff.png`:
white is shared area, cyan is missing and orange is extra geometry. Optional
`--min-iou` and `--min-side-iou` accept values from 0 to 1. Missed targets
produce a failed command **after** writing the report, so keep it as evidence.
Turn a complete run into an offline HTML file with
`python3 benchmarks/create/report.py out/trial --out out/trial.html`.
It verifies the hashes of the recipe, rig, GLB, timed PNGs and worker control. For the measured suite and
the handoff checklist see [benchmarks/create](../benchmarks/create/README.md).

## Connect an MCP client

Launch the absolute path of `prisma` with argument `mcp` and the repository as
working directory. This implements a local [MCP tools](https://modelcontextprotocol.io/specification/2025-06-18/server/tools)
subset over stdio (2025-06-18). Initialize the client, then call:

| Tool | Arguments | Result |
| --- | --- | --- |
| `prisma_study` | `{"subject":"sneaker"}` | Editable JSON |
| `prisma_fit` | Base64 PNG in `png`, optional `mode`, `height`, `threshold` and hull `side_png` | Editable JSON and silhouette diagnostics |
| `prisma_preview` | `scene` or `subject`; optional edit map `set`, `time`, `width`, `device` | First-hit review and a Fast PNG |
| `prisma_render` | Same, plus optional `spp` (1–64) | Review and a Photoreal PNG with fitted tabletop lights |

Both image tools and Python `Scene.render` accept `device`: `cpu` (default),
`gpu` (hardware required), or `auto` (CPU fallback allowed). The MCP text
result includes `render.requested_device`, `render.device` and, when relevant,
`render.device_fallback`. Only rendering moves to WebGPU. Geometry, visibility
review and the reproducible `challenge` reference remain on CPU.
See [setup and limitations](compute.md#studio-photoreal-on-webgpu).

For example, send this as the arguments to `prisma_render`:

```json
{"subject":"perfume","set":{"parts.flacon_cap.height":25},"width":384,"spp":24}
```

Requests are independent. The optional edit map replaces existing fields only.
Each request fits on one line. Output width is 32–512 pixels here;
the CLI supports larger renders and custom lighting. No network listener,
caller-supplied paths, CSG wheels or shell access in these tools. Use the CLI to
write deliverables. An ordinary chat without a local execution or MCP
connection cannot run the engine.
