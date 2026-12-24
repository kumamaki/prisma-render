# Prisma Studio · model, edit and export

[Espresso and measured edits](../benchmarks/espresso/README.md) · [C++ geometry](../include/prisma/geometry.hpp) · [Setup](setup.md) · [Tests](testing.md)

Studio is an offline command-line tool, not a cloud service or a prompt-to-mesh model.
It couples a C++20 worker to a Python 3.9+ standard-library front end. Build the
worker **once**. Editing a dimension, material, camera or pose does not run a
compiler. The public C++ headers have no Python or Node dependency.

For an agent workflow, start with [Create a product](create-a-product.md).
For `create`, `fit`, `review`, `challenge`, the local MCP tools and Python scene
builders, see [Native creation](agent-creation.md).

## First model

Run from the repository root. Use a **new file** for every output. The commands
do not overwrite files. Examples assume a little-endian host with 32-bit floats.

```sh
make build/studio
s=benchmarks/espresso/espresso.json
./prisma validate "$s"
./prisma inspect "$s" --time 2.5
./prisma preview "$s" --out out/first.png
./prisma set "$s" parts.boiler.radius 52 --out out/narrow.json
./prisma set out/narrow.json parts.boiler.material '"enamel"' --out out/green.json
./prisma diff "$s" out/green.json
./prisma render out/green.json --width 1080 --spp 32 --out out/final.png
./prisma export out/green.json --out out/model.glb
./prisma import out/model.glb --out out/recovered.json
./prisma diff out/green.json out/recovered.json
```

The last command returns an empty `changed` array. `diff` validates both
inputs and reports changed paths, treating arrays as single values. `set`
takes **one JSON value** and replaces an existing key or array element;
use a dot and a zero-based index, e.g. `camera.eye.0`. To add fields, replace
their parent object or edit the JSON directly. Names start with an ASCII
letter and contain at most 64 ASCII letters, digits, underscores or hyphens.

### A six-part model

A base, a cap and four screws use just two material slots. Save this as
`model.json` in the repository root, then use `s=model.json` in the
[Fast and Photoreal example](../README.md#build-your-own-scene).

```json
{
  "version": 1,
  "camera": {"eye":[155,170,240], "target":[0,30,0], "fov":38},
  "materials": {
    "body":{"preset":"lacquer"},
    "trim":{"preset":"polishedBrass", "rough":0.24}
  },
  "parts": {
    "base":{"shape":"box", "size":[116,10,92], "corner":11, "bevel":2,
            "pos":[0,5,0], "material":"body"},
    "cap":{"shape":"cylinder", "radius":36, "height":32, "bevel":2,
           "pos":[0,26,0], "material":"trim"},
    "screw":{"shape":"cylinder", "radius":4, "height":3, "sides":6,
             "pos":[47,11.5,-31], "material":"trim", "mirror":"x",
             "repeat":{"count":2, "step":[0,0,62]}}
  }
}
```

Lengths are **millimetres**, Y is up. `eye` and `target` define a perspective
camera; their XZ projections must be distinct. `fov` is in degrees. Optional
`background` is linear RGB, `light` rotates the four studio lights in degrees.
The lighting rig is tuned for tabletop products near the origin.

### Turn the dial

The [brass dial](../examples/studio/dial.json) uses the same shapes plus a
torus and circular arrays. Its `rotor` group rotates the grip, face, rim and
pointer together without moving the scale. After [rendering the original](../README.md#build-your-own-scene),
change the Y rotation from 108 to 243 degrees:

```sh
./prisma set examples/studio/dial.json parts.rotor.rot.1 243 --out out/turned.json
./prisma render out/turned.json --photo examples/studio/tabletop.json \
  --width 512 --spp 128 --out out/turned.png
```

The [Tabletop settings](../examples/studio/tabletop.json) are for a small
object centered at the origin, resting on the floor at `y = 0`. For a different
scene, change the light positions, targets and sizes in millimetres.
Focus follows the scene's camera target unless you set `focus_mm`.

## Keep a worker alive

```sh
./prisma live benchmarks/espresso/espresso.json <<'JSONL'
{"set":{"materials.chrome.rough":0.19}}
{"set":{"parts.boiler.radius":52},"time":2.5}
{"preview":{"out":"out/live.png","workers":4}}
{"export":"out/live.glb"}
{"save":"out/live.json"}
JSONL
```

Read the initial `ok` record, then send one JSON object per line. Normally each
request returns one line, flushed immediately. `{"inspect":true}`,
`{"time":1.2}` and `{"render":{"out":"out/live.exr","width":384,"spp":8}}`
are also valid. An [animation request](animation.md) streams one line per
frame, then a summary. Close stdin to exit. For example:

```python
import json, subprocess

with subprocess.Popen(["./prisma", "live", "benchmarks/espresso/espresso.json"],
                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
    assert json.loads(p.stdout.readline())["ok"]
    for radius in (52, 53):
        print(json.dumps({"set":{"parts.boiler.radius":radius}}), file=p.stdin, flush=True)
        result = json.loads(p.stdout.readline())
        if not result["ok"]:
            raise ValueError(result["error"])
        print(result["bvh"], result["update_ms"])
    p.stdin.close()
    assert p.wait() == 0
```

- A `set` map and optional `time` form **one transaction**. Invalid edits
  return `{"ok":false,"error":"…"}` and leave the last accepted model active.
  Inspect every response: a live session can exit successfully after a rejected
  line. One-shot scene/action failures instead return a nonzero exit status.
- `reuse` leaves the BVH untouched. `refit` rewrites changed vertex ranges and
  updates BVH bounds when face connectivity is identical. `build` constructs
  a new BVH for changed topology. The worker retains only referenced local
  meshes. Repeated shapes still occupy separate world-space triangles for tracing.
- `native_ms` measures the worker update, `update_ms` includes Python scene
  validation and worker I/O. Neither includes process launch or rendering.
  `./prisma benchmark SCENE --width 512 --workers 4 --runs 10` measures
  warm CPU preview through PNG save, skips one warm-up and checks identical
  files. Use `--photo SETTINGS.json` to measure Photoreal. For GPU, omit
  `--workers` and use `--device gpu`; `--device auto` permits CPU fallback.
  [Compare both devices](../benchmarks/device/README.md).
  See [the measured JSONL round trips](../benchmarks/espresso/README.md).
- `save` stores the editable **tracks**, not a frozen pose. Supply `--time`
  when reopening at an instant. Files are created through a temporary file
  and an exclusive hard link. Use a filesystem that supports hard links.

## Shape reference

The [procedural header](../include/prisma/geometry.hpp) returns unbuilt
`prisma::Mesh` values, with split normals at hard seams. Call `build()` once
after assembling geometry. In C++ the length unit is up to the caller.

```cpp
#include <prisma/geometry.hpp>
#include <prisma/obj.hpp>

int main() {
  auto tray = prisma::geometry::drilledPlate(13, 7, 9.f, 1.8f, 2.72f, 16);
  prisma::writeObj(tray, "tray-mm.obj"); // numeric coordinates, no unit conversion
}
```

In JSON every solid has `shape` and `material`. Unless coordinates are
specified explicitly, shapes are centred on the local origin. `sides`
controls tessellation. Avoid dimensions so small that float precision
collapses adjacent vertices.

| Shape | Required parameters | Optional parameters and conventions |
| --- | --- | --- |
| `box` | `size:[x,y,z]` | `corner` rounds XZ corners. A top/bottom `bevel` needs a larger corner radius. `sides` is segments per quarter (6). |
| `cylinder` | `radius,height` | Flat ends, optional chamfer `bevel`, 48 sides. |
| `sphere` | `radius` | 32 sides, minimum 6. |
| `torus` | `radius,tube` | Major and minor radii, 48 sides, 12 cross-section `steps`. |
| `lathe` | `profile:[[radius,y],…]` | Start at the bottom and trace the outside upwards. A `closed` loop joins the last section to the first; otherwise end caps reach the axis. `smooth:true` runs a curve through the points: a few are enough, turns over 60° stay sharp, and `sides` defaults to 128. |
| `sweep` | `path:[[x,y,z],…],radius` | Circular capped tube, transported frames, no reversing or repeated points. Choose bend radii to avoid self-intersection. `smooth:true` bends the tube through the points (32 sides). |
| `extrude` | `outline:[[x,z],…],height` | Strictly convex counter-clockwise outline in the XZ coordinate plane, no repeated endpoint. |
| `plate` | `columns,rows,pitch,height,radius` | Through-bores along Y. Radius below half-pitch. Sides divisible by 4 (16), columns × rows × sides ≤ 65,536. |
| `loft` | `profile:[[y,centerX,centerZ,radiusX,radiusZ],…]` | Elliptic cross sections with increasing Y. |
| `hull` | `size:[x,y,z],front` | Tightly cropped binary rows; optional `side` and `resolution`. See [fit](agent-creation.md#a-photo-is-evidence-not-a-3d-scan). |
| `inflate` | `size:[x,y,z],front` | Rounded single-mask envelope with optional `resolution`. |
| `sculpt` | `brushes` | Add or subtract ellipsoids. Optional `blend` and `resolution`. |
| `cloth` | `floor,width,drop` | `sheet`, `flag` or `skirt` pattern. [Local forces and limits](agent-creation.md#native-geometry-and-motion). |
| `liquid` | `floor,width,pitch` | A bounded particle lattice with an implicit surface. |
| `boolean` | `op,left,right` | Optional solid operations below. |

A part without a shape is a transform group. `parent` names a single node.
`pos` is local translation and `rot` is XYZ degrees, applied X then Y then Z.
For an array, `repeat:{"count":6,"step":[10,0,0]}` generates six solids
named `part[0]` through `part[5]`. `spin` is a per-copy XYZ rotation about
the parent origin, applied before the linear step. `mirror:"x"` adds a
reflected copy across the parent YZ plane with corrected winding; Y and Z
work likewise. Modifiers copy the solid, not a subtree. Do not parent to
a generated array element. For a moving array, animate its parent.

`motion` replaces static transforms and repetition. Supply 2–128
`{"time":seconds,"pos":[…],"rot":[…]}` keys starting at zero, at least
1 ms apart. Translation is linear and rotation uses shortest-arc quaternion
interpolation. Sampling past the last key holds its pose. Studio does not
infer mechanical constraints or simulate fluids.

## Materials

Use `{"preset":"walnut","coat":0.7}` or specify linear `color:[r,g,b]`,
`metal` and `rough` directly. Each component is in [0,1]. See the
[nine presets](../studio/presets.json) and [a material and camera edit](../benchmarks/espresso/finish.jsonl).

- `grain` adds local procedural wood grain. `coat` adds a thin reflective
  layer and attenuates the base. `anisotropy` varies reflection width by
  view direction relative to the projected local Y axis, falling back to X.
  These are bounded studio approximations, not a measured microfacet BRDF.
- For clear glass specify `ior` between 1.001 and 2.5, set metal and roughness
  to zero and omit the other effects. Color controls RGB absorption. Use
  closed, consistently oriented interfaces. This is not a general nested
  volume solver.

## Booleans, optional

The drilled plate uses the C++ headers directly, **not** this dependency.
For cuts beyond regular grids, use a Python 3.11+ virtual environment with
binary wheels for [Manifold and NumPy](../studio/requirements-csg.txt).
Manifold supplies solid intersection handling rather than relying on
floating-point triangle clipping in the header.

```sh
python3 -m venv build/csg-env
. build/csg-env/bin/activate
python3 -m pip install --only-binary=:all: -r studio/requirements-csg.txt
make check-csg
./prisma export benchmarks/espresso/bracket.json --out out/mount.glb
```

See the [nested union and through-cut](../benchmarks/espresso/bracket.json).
`op` accepts `union`, `difference` and `intersection`. Each operand has
its own shape and optional local position and rotation, not a material.
The result has one finish and flat face normals. Empty results are rejected.
Operand trees nest up to 64 levels, with about 4 million triangles per
operand/result. Extremely fine or self-intersecting geometry can still fail.

## Photographic output

The default CPU path is Fast. The [Photoreal guide](photoreal.md) covers
`--photo SETTINGS.json`, per-request JSONL settings, maps and measured limits.
This is independent of the model recipe and does not change GLB export.
Use [Animation](animation.md) to render motion tracks with a Photoreal shutter.

## Output and inspection

| Action | Result |
| --- | --- |
| `preview` | Square, default 512 px, 1 sample per pixel (spp), 1 reflected branch. |
| `render` | CPU default 2048 px, 16 spp, 2 reflected branches. |
| `export` to OBJ | Named objects in **metres**, transformed positions and normals at the selected time; no materials. |
| `export` to GLB | glTF 2.0, metres, Y up. Reused geometry, hierarchy, animation, base PBR factors, IOR, transmission, clearcoat and anisotropy as applicable. No baked lights, camera or procedural textures. |
| `import` | Restore a **Studio-exported GLB** to editable JSON. For any other model it writes a document that [imports the file](import.md). |
| `inspect` | Counts, bounds as [min X,Y,Z, max X,Y,Z] in mm, part materials and per-part bounds. |

The GLB includes the full scene recipe and pose in `extras.prismaStudio`.
A checksum catches stale geometry or modified metadata; it does not
authenticate the file. Another editor may strip or invalidate the recipe.
`import` reports the exported pose time separately. Other viewers read the
standard geometry and animation, not the recipe. Their lighting will differ.

CPU options: `--width` 1–16384, `--spp` 1–256, `--depth` 0–2 and
`--workers` 0–128 (0 selects automatically). PNG and P6 PPM use the display
transform. EXR stores uncompressed linear RGB float32 scanlines **before**
that transform; the integrator still caps each camera sample at 10.
[WebGPU and progressive checkpoints](compute.md#studio) are optional.

Both paths accept an optional render-time plume, for example:

```sh
./prisma preview benchmarks/espresso/espresso.json --out out/vapor.png \
  --vapor '{"base":[-6,70,70],"height":50,"density":1.15,"seconds":4.8}'
```

Use the same object under `vapor` in a live preview or render request.
The base is a world-space point in mm, height is 1–5000 mm along +Y and
density is 0–10 (0 disables the effect). Seconds default to the scene time.
The shader samples an animated density field at 24 points on each camera ray
and stops at the first surface, including glass. This is a procedural effect,
not a steam simulation; it is **not** saved in the scene or exported to GLB.

`plate_bores` counts grid holes only, not arbitrary CSG cuts.
`isolated_aabbs` lists parts with a gap above 0.05 mm on at least one
axis relative to every other part. Overlapping boxes do **not** prove
surface contact. Validation is not a CAD clearance or manufacturability test.
A scene has no budget of parts, materials or triangles: memory is the limit,
and repeated shapes are stored once. Positions reach 10 km from the origin.
A chain of parents has at most 64 links. Duplicate keys, unknown fields,
invalid references, cycles and non-finite numbers fail with an explanation.

Every command that reads a scene also takes a `.glb`, `.gltf` or `.obj` file.
See [Render a whole scene from Blender](import.md).
