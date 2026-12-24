# Create a product from scratch

A working guide for coding agents, and for people who write scenes by hand.
You turn a request or a photo into a JSON scene. Prisma turns the scene into
images, frames and a GLB. **You are the modeler:** Prisma does not interpret
prompts. With a clean front photo, [fit a silhouette](agent-creation.md#a-photo-is-evidence-not-a-3d-scan)
for the first version. Use `./prisma review scene.json` to find framing or mesh
issues. Neither tool can decide whether the product looks right. Inspect the renders.

You need a shell, Python 3.9+, a C++20 compiler and a way to view PNG files.
Run everything from the repository root. Keep your scene and its light file
together in a folder of your own, for example `out/lamp/`. Git ignores `out/`.

```sh
make build/studio     # once, see docs/setup.md if it fails
```

## Is Prisma the right tool?

- **Good fit:** objects you can describe with dimensions. Bottles, jars, lamps,
  speakers, appliances, dials, furniture, packaging, hardware.
- **Use a native study:** [brushes, stylized figures, small cloth and liquid
  simulations](agent-creation.md) have editable examples and separate limits.
- **Poor fit:** photorealistic humans or animals from a single reference,
  tailored garments with self-collision, large fluid systems, printed labels
  and lettering. Explain the limitation before simplifying the brief.

## 1. Write down the object

Before any JSON, list each visible part with its size in **millimetres**, its
material and what it rests on. Measure proportions in the reference photo: pick
one known dimension and derive the others from it. If the user gave no size,
choose a realistic one and say so.

Axes: **Y is up, the floor is y = 0, the front faces +Z.** Center the product
on x = 0, z = 0.

| You need | Use |
| :--- | :--- |
| Anything round around an axis: bottle, knob, cup, dome, lampshade | `lathe` |
| Rounded block, tray, plate, screen | `box` with `corner` and `bevel` |
| Disc, button, foot, straight rod | `cylinder` with `bevel` |
| Bent tube, handle, cable, arm | `sweep` |
| Flat piece with a custom **convex** outline | `extrude` |
| Round-hole grille | `plate`. Its holes run along Y: add `rot: [90,0,0]` to face the front |
| Ring, gasket | `torus` |
| Ribs, screws, ticks | one part with `repeat` (`step` for rows, `spin` for circles around the parent's origin) |
| Left and right copies | `mirror: "x"` |
| Holes and cut-outs elsewhere | `boolean`, [needs optional packages](studio.md#booleans-optional) |

Every parameter is in the [shape reference](studio.md#shape-reference).

## 2. Block it out

Start from [mill.json](../examples/studio/mill.json), a pepper mill with
turned wood, a steel dome and a crank that moves as one group. Copy it to a new
file and replace its `parts` and `materials`. Begin with the 3 to 8 largest
parts and get the silhouette right before you add details.

- Shapes are **centered** on their `pos`. A cylinder 20 mm tall that stands on
  the floor needs `pos: [0, 10, 0]`. `lathe` is the exception: its profile uses
  the heights you write, so it can start at 0.
- Trace a `lathe` profile from the bottom, up the **outside**. Add
  `"smooth": true` and Prisma draws a real curve through your points. Place one
  wherever the shape changes direction, 6 to 15 are enough. Turns over 60° stay
  sharp, and a straight wall next to a small bevel stays straight.
- `"smooth": true` also bends a `sweep`: handles, wires, laces.
- A part with only `pos` and `rot` is a group. Point other parts at it with
  `parent` to move or turn them together.
- On a `box`, `bevel` is **one flat cut**, not a curve. Keep it between 0.5 and
  2 mm, a large one looks faceted. `corner` is a true curve, but only around the
  part's own Y axis. For a block with round corners seen from the front, write
  `size: [width, depth, height]` and turn it with `rot: [90,0,0]`.
- Let parts that touch overlap by 0.2 to 1 mm. Exactly coincident faces flicker.
  Glass is different, see [below](#glass-and-liquid).

## 3. Look, fix, repeat

```sh
python3 studio/views.py scene.json --out out/v1
```

In well under a second this writes `hero`, `front`, `side` and `top` images,
framed to fit. It prints the real size, a `camera` that fits the whole object
and `notes` about parts that float or sink below the floor. **Open all four
images.** Then correct the scene and run it again with a new directory
(`out/v2`, `out/v3`): Prisma never overwrites a file.

Check on every pass:

- Do the proportions match the reference? Compare height to width as numbers.
- Is anything floating, sunk or poking through another part?
- Does each edge have a `bevel`? Perfectly sharp edges look fake.
- Is there enough detail for the size? Add seams, feet, screws, a thin gap
  between a lid and its body.
- Does `size_mm` match the size you planned?

Expect three to six passes. When the shape is ready, **paste the printed
`camera` into the scene before the first photo**, then adjust it to taste. A lower `eye` makes an object look
larger. Keep `fov` between 20 and 35 for products.

## 4. Take the photo

`views.py` also writes two light setups scaled to your object: `paper.json`, a
clean catalog backdrop, and `marble.json`, a stone table. Both read a panorama
from this repository, so keep running from its root.

```sh
# Draft, about 20 seconds on six threads
./prisma render scene.json --photo out/v3/paper.json --width 448 --spp 48 --out out/draft.png

# Good for most deliveries, one to two minutes
./prisma render scene.json --photo out/v3/paper.json --width 900 --spp 96 --out out/good.png

# Large final, about six times longer
./prisma render scene.json --photo out/v3/paper.json --width 1600 --spp 192 --out out/final.png
```

If the scene moves, add `--time`: without it you photograph second 0.
`--workers 6` limits the threads on a shared machine. Open the draft before you
spend time on the final. Copy the light file next to
your scene and edit that copy:

| Problem | Change |
| :--- | :--- |
| Too dark or too bright | `ev`, in steps of 0.3 |
| Backdrop grey instead of white | `ev` near 0.7 |
| Flat, no shape | Raise the first light's `radiance`, lower `gain` |
| Metal looks black or dull | Turn the room with `rotation`, in steps of 40 |
| Metal looks like plastic | `metal: 1` and a `rough` between 0.12 and 0.35 |
| Pale product lost on a pale background | Lower the three `floor` values to 0.5 or less |
| Backdrop looks tilted | Set `sweep.angle` to the camera's angle around the product, 0 is the front |
| Black patches inside glass | Raise `bounces` to 24 or 32 |
| Colors look washed out | `"tonemap": "neutral"`, then raise `ev`: it is darker |
| Brass looks orange | `{"color": [0.8, 0.56, 0.27], "metal": 1, "rough": 0.24}` |
| Grain in the image | More `--spp`. Glass needs the most |
| Fine detail in glass looks smeared | `denoise: false` with `--spp` 256 or more |
| Parts out of focus | Raise `f_stop` to 16 or 22 |

**Wood and brushed metal need a pattern here.** The preview shows wood grain
from the material alone. Photoreal does not. `views.py` adds the pattern for
materials with `grain` or `anisotropy`. If you add such a material later, add
`"textures": {"yourMaterial": {"pattern": "wood"}}` yourself, or run
`views.py` again. Only name materials that exist in the scene.

## Materials

Start from a preset and override what you need:
`{"preset": "stainlessSteel", "rough": 0.2}`. The presets are `chrome`,
`brushedAluminum`, `polishedBrass`, `stainlessSteel`, `walnut`, `porcelain`,
`opticalGlass`, `rubber` and `lacquer`. For anything else give all three:

```json
"matte":  {"color": [0.05, 0.07, 0.11], "metal": 0, "rough": 0.55},
"gloss":  {"color": [0.60, 0.04, 0.03], "metal": 0, "rough": 0.3, "coat": 1}
```

Colors are **linear**, not the hex values from a design tool. Convert each
channel with `(channel / 255) ** 2.2`. A mid grey `#808080` is 0.22, not 0.5.

### Glass and liquid

Glass needs a wall with thickness: trace the outside upward, cross the rim,
come back down the **inside** and end on the axis. Leave a **0.15 mm gap**
between a liquid and any glass, including a tube that stands in it. If they
touch or overlap, the liquid loses its color or renders wrong. Judge glass only
in a photo draft: the preview draws it very differently.

**Color builds up with depth.** Each channel keeps `exp(-(1 - color) * mm / 50)`
of the light, so a liquid 28 mm deep stays pale whatever color you choose. For
a product under about 80 mm wide, make a second scene for the photo with
**every** length multiplied by the same factor, gap included, 5 for a 30 ml
bottle. Run `views.py` on it so the camera and lights match. Export the GLB
from the real-size scene.

```json
"materials": {
  "glass": {"preset": "opticalGlass"},
  "oil": {"color": [0.86, 0.36, 0.05], "metal": 0, "rough": 0, "ior": 1.36}
},
"parts": {
  "bottle": {"shape": "lathe", "smooth": true, "material": "glass",
    "profile": [[0,0],[23,1],[24,3],[24,56],[12,66],[10,69],[10,78],
                [8,78],[8,69],[10,65],[21.5,55],[21.5,6],[20,4],[0,4]]},
  "oil": {"shape": "lathe", "smooth": true, "material": "oil",
    "profile": [[0,4.15],[19.85,4.15],[21.35,6.15],[21.35,45],[0,45]]}
}
```

A liquid around a dropper tube is a ring: trace its whole outline and add
`"closed": true`. 
Glass must have `rough: 0`. For **frosted glass** add `"glass_rough": 0.4` to the
light file. It frosts every glass and liquid in the picture, so a frosted bottle
next to a clear one is not possible.

## 5. Move it, vary it, export it

**Animation.** Replace a part's `pos` and `rot` with `motion`. Rotation takes
the shortest path, so split a full turn into steps under 180°. Speed between
keys is constant. For a soft start and stop, add keys that cover less distance
near the ends.

```json
"crank": {"motion": [
  {"time": 0, "pos": [0,121,0], "rot": [0,0,0]},
  {"time": 1, "pos": [0,121,0], "rot": [0,120,0]},
  {"time": 2, "pos": [0,121,0], "rot": [0,240,0]},
  {"time": 3, "pos": [0,121,0], "rot": [0,360,0]}]}
```

Check poses with `views.py scene.json --time 1.5 --out out/t15`. The printed
`camera` fits every key pose. Paste it into the scene, then render the sequence:

```sh
./prisma animate scene.json --photo paper.json --out out/frames \
  --start 0 --end 3 --fps 24 --width 640 --spp 64
```

Try it first with `--fps 2 --shutter 0 --width 320 --spp 16`. Without `--shutter 0`
so few frames look blurred. Every frame is a full photo, so
multiply before you start the real one. You get numbered PNG files to join with
your own video tool. Moving cameras and motion blur are in
[animation](animation.md).

**Variants.** Change one value and keep the camera and lights:

```sh
./prisma set scene.json materials.wood \
  '{"preset":"walnut","color":[0.5,0.32,0.16]}' --out out/oak.json
./prisma render out/oak.json --photo paper.json --width 1024 --spp 96 --out out/oak.png
```

`set` only replaces a key that is already written in the scene. To add one,
replace the whole object, as above.

**3D file.** `./prisma export scene.json --out out/product.glb` writes geometry,
basic materials and rigid motion for the web. Add `--bake-cloth 1 --keys 17`
to sample a second of fabric motion. A changing liquid mesh is a snapshot.
The GLB does not carry the photographic lights or procedural patterns. To include
the patterns as textures, pass your light file:

```sh
python3 studio/export_photo.py scene.json --photo paper.json --out out/product.glb
```

Turned parts come out well. Large flat faces, such as the sides of a wooden box,
come out blurred with visible wedges, even at `--tile 64`. Export those with the
plain command. A `color` map stays sharp, but only on faces along its `plane`:
the other sides stretch it. This export keeps one fabric pose, not its motion.
Open the file in a viewer before you deliver it. Limits are in
[portable assets](portable-assets.md).

## When a command fails

Errors are one line of JSON with the part name first.

| Message | Cause |
| :--- | :--- |
| `File exists` | Pick a new output path |
| `unknown: [...]` | That shape does not accept this key. Check the spelling |
| `unknown path: a.b.c` | `set` cannot add a key. Replace its parent object |
| `missing material X` | The part names a material that is not in `materials` |
| `invalid geometry dimensions` | On a `box`, `bevel` needs a larger `corner`, and `corner` must be under half the width and depth |
| `glass needs zero metal, ...` | `ior` was combined with roughness or coat |
| `vertical or coincident camera` | Move `eye` slightly off the vertical |
| `run make build/studio first` | The worker is not compiled |

## Before you deliver

- You opened the final image at full size, not only the preview.
- Nothing floats or intersects by accident in any of the four views.
- `./prisma validate scene.json` passes.
- You hand over the scene JSON, its light JSON, the PNG and, if asked, the GLB.
- You tell the user which sizes you assumed and what you simplified.
