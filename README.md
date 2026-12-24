# Prisma Engine

**Build 3D models in code. Render photorealistic images and animations on the CPU. No GPU required.**

Prisma is an experimental C++20 engine for developers and AI coding agents.
Describe a product once, then change the finish, move the camera or animate a
part without rebuilding the model by hand.

| Italian Morning | Studio | Macro |
| :---: | :---: | :---: |
| [![Chrome lever machine, walnut tamper and two cups on marble](benchmarks/espresso/photo/morning.png)](benchmarks/espresso/photo/morning.png) | [![Lever machine against a seamless grey backdrop](benchmarks/espresso/photo/studio.png)](benchmarks/espresso/photo/studio.png) | [![Espresso pouring into a porcelain cup, with bubbles in the crema](benchmarks/espresso/photo/macro.png)](benchmarks/espresso/photo/macro.png) |

<p align="center">
  <a href="benchmarks/espresso/photo/README.md#espresso-v2-in-motion"><img src="benchmarks/espresso/photo/film.webp" width="640" alt="Espresso V2 in window light, the pressure needle rising and coffee pouring into the cup"></a>
</p>

<p align="center">
  <a href="benchmarks/espresso/photo/README.md#espresso-v2-in-motion"><strong>Espresso V2 in motion</strong></a> · Photoreal on CPU · 6 seconds at 24 fps
</p>

[Create a product with an agent](#ask-your-coding-agent-for-a-product) · [Render Espresso V2](#render-espresso-v2) · [Edit a material](#edit-in-prisma-studio-without-recompiling) · [Build your own scene](#build-your-own-scene) · [Compare CPU times with Cycles](#cpu-benchmarks)

## Why use Prisma?

Need catalog images of one espresso machine in a dozen finishes?
Keep the camera and lights fixed, change one material in a script and render
each version from the same angle. You can do this on a CPU server without
installing Blender, running a browser or opening a 3D editor.

- **Choose how to model.** Edit JSON scenes from the command line with
  Prisma Studio (`./prisma`). Change dimensions, materials or poses without
  recompiling. You can also build geometry with the [C++ library](docs/scenes.md).
- **Review changes in Git.** Ask a coding agent to change the walnut
  finish, inspect the JSON diff and compare the renders. The agent
  edits the scene file; Prisma itself does not turn prompts into models.
- **Preview before the final render.** Use **Fast** to check framing and placement.
  Switch to **[Photoreal](docs/photoreal.md)** for soft shadows, reflections
  and depth of field on the same geometry.

- **Bring a scene from Blender.** Export a GLB and run
  `./prisma render room.glb --out out/room.png`. Textures, instances, lights
  and camera come along. Add a [sun, sky and haze](docs/import.md).

### When to use Prisma, Blender or Three.js

**Blender and Cycles.** For a scripted product shot, Prisma can handle
parametric modeling, lighting, mechanical animation and offline rendering
from start to finish. Choose Blender for visual brush sculpting, manual mesh
editing, complex character rigs or a material node editor.

**Three.js.** If you only need product images, animation frames or a 3D
asset, Prisma can generate them without a JavaScript scene or Node.js.
For an interactive configurator, export an animated GLB from Prisma and
choose a viewer. The [native-backed editor](docs/studio-editor.md) works
without Three.js. An older [offline demo](benchmarks/espresso/README.md#offline-viewer)
uses Three.js and its own lighting; it is not part of rendering.

## Ask your coding agent for a product

Clone this repository, open it in Claude Code, Codex or another agent that can
run commands, and describe what you want:

> Create a pepper mill in turned walnut with a steel dome and a hand crank.
> Give me a catalog photo and a GLB.

[Create a product from scratch](docs/create-a-product.md) takes the agent from
the request to a first model, four check views, lighting and the final files.
It works as a manual for people too.

For an editable starting point, run this from the repository root:

```sh
make build/studio
./prisma create sneaker --out out/shoe.json --lighting out/shoe-light.json
./prisma review out/shoe.json
./prisma challenge out/shoe.json --photo out/shoe-light.json --out out/shoe-study
```

Open `out/shoe-study/final.png` and the three check views. Edit the named parts
and repeat in a new directory. The [native creation guide](docs/agent-creation.md)
covers the Python API, local MCP tools, reference silhouettes, additive and
subtractive brushes, articulated figures, cloth, and small liquid simulations.
The [eight CPU studies](benchmarks/create/README.md) run without Blender,
Three.js or a GPU. A silhouette is a starting point, not a recovered 3D scan.

Want to edit a study visually? Run `python3 editor/server.py --scene study:dress`
and open [Studio in CPU mode](http://127.0.0.1:8765/?device=cpu). Choose a
scene, scrub the timeline and export an editable JSON or GLB.
See the [editor guide](docs/studio-editor.md) for what each export preserves.

## Choose CPU or GPU

Studio uses **CPU** by default. For optional WebGPU rendering, build Studio
and install the local Node.js binding once:

```sh
make build/studio
pnpm --dir examples/compute install --frozen-lockfile --ignore-scripts
./prisma devices
./prisma render examples/studio/dial.json --photo examples/studio/tabletop.json \
  --device gpu --width 512 --spp 16 --out out/dial-gpu.png
```

Choose **GPU** to require hardware, or **Auto** to allow CPU fallback.
In the editor, use the selector beside **Render Photoreal**. Check the
actual device in the result. Auto uses a workload threshold, not a speed
guarantee. [Supported settings](docs/compute.md#studio-photoreal-on-webgpu)
· [Benchmark your machine](benchmarks/device/README.md)

## Render Espresso V2

The three stills above are [Espresso V2](benchmarks/espresso/photo/README.md)
renders at 512 × 512 and 96 samples per pixel. The repo includes the model
generator, HDR panorama, materials, lights and cameras. Italian Morning
alone has 418 parts and 19 material slots.

You need Git, GNU Make, a C++20 compiler with thread support, Python 3.9+
and a little-endian CPU.
No GPU, Blender, Node.js or third-party Python packages are needed for these shots.
[Setup for Linux, macOS and Windows (WSL 2)](docs/setup.md).

Clone the repository and build Studio once. Use a fresh output directory
each time you run `takes.py`.

```sh
git clone https://github.com/Mdx2025/prisma-render.git
cd prisma-render
make build/studio
python3 benchmarks/espresso/photo/takes.py out/espresso --width 512 --spp 96
```

Open `out/espresso/` to find `morning.png`, `studio.png` and `macro.png`.

For the animation, follow [Espresso V2 in motion](benchmarks/espresso/photo/README.md#espresso-v2-in-motion)
to generate 144 frames at 1080 × 1080. The preview above is 960 × 960.

<details>
<summary>Render and verify Italian Morning at 2048 × 2048</summary>

To render only this shot at 256 samples per pixel, run:

```sh
python3 benchmarks/espresso/photo/takes.py out/final --width 2048 --spp 256 --shots morning
```

To verify the image on Linux,
compare `sha256sum out/final/morning.png` to the `morning.png` entry in
[finals.sha256](benchmarks/espresso/photo/finals.sha256). The
[reproduction notes](benchmarks/espresso/photo/README.md#make-and-edit-a-take)
explain why the exact bytes can vary across systems.

</details>

## Edit in Prisma Studio without recompiling

The [quick start](#render-espresso-v2) writes two JSON files per shot.
In `out/espresso/`, `studio.json` describes
the model and camera, while `studio-photo.json` sets the lighting, lens and
surface textures. Try making the walnut handles less glossy.
The commands below save a new scene, preview it, render the final image
and export the model. Use fresh filenames for each run.

```sh
./prisma set out/espresso/studio.json materials.walnut.rough 0.45 --out out/wood.json
./prisma preview out/wood.json --out out/draft.png
./prisma render out/wood.json --photo out/espresso/studio-photo.json \
  --width 512 --spp 64 --out out/wood.png
./prisma export out/wood.json --out out/wood.glb
```

- **Fast** is the default renderer. Use it for framing and quick edits. Keep the worker
  running with [`prisma live` and JSONL](docs/studio.md#keep-a-worker-alive).
- **[Photoreal](docs/photoreal.md)** is the optional path tracer. Pass
  `--photo` for multi-bounce lighting, HDR reflections, soft shadows, material
  maps and depth of field. Save a PNG or a linear OpenEXR.
- **GLB** carries geometry, basic PBR materials and mechanical motion,
  not the photographic lighting or procedural textures. Keep both JSON files
  and their assets to reproduce the look. For static geometry, export OBJ.
  [Export formats](docs/studio.md#output-and-inspection)

[Compare Fast and Photoreal on identical geometry](benchmarks/espresso/photo/README.md#same-geometry-two-render-modes)
· [Original Espresso and live editing example](benchmarks/espresso/README.md)

## Build your own scene

Start with a [six-part model](docs/studio.md#a-six-part-model) or try the
[brass dial](examples/studio/dial.json). Its grip is a circular array of
120 ribs. Both renders below use the same geometry, camera and 128 samples
per pixel. Look at how the grip reflects in the lacquer.

| Fast · default | Photoreal · tabletop lighting |
| :---: | :---: |
| [![Brass dial in the default Fast studio](examples/studio/dial-fast.png)](examples/studio/dial-fast.png) | [![Brass dial and green lacquer on marble in Photoreal](examples/studio/dial.png)](examples/studio/dial.png) |

```sh
make build/studio
s=examples/studio/dial.json
./prisma render "$s" --width 512 --spp 128 --out out/dial-fast.png
./prisma render "$s" --photo examples/studio/tabletop.json \
  --width 512 --spp 128 --out out/dial.png
```

**To light your own Studio model**, substitute its path for the dial JSON
and choose new output filenames. [Tabletop](examples/studio/tabletop.json)
uses the bundled HDR panorama, two area lights and a marble surface.
It works with any material names. The [Espresso preset](benchmarks/espresso/photo/studio.json)
expects six specific names. [Adjust the lights and focus](docs/photoreal.md)
to suit your object's size.

- **Studio JSON:** [turn the dial](docs/studio.md#turn-the-dial), combine
  [primitives, lathed profiles, sweeps and arrays](docs/studio.md#shape-reference)
  or use [optional boolean operations (CSG)](docs/studio.md#booleans-optional).
- **C++:** [draw your first triangle](docs/scenes.md) with the
  [header-only library](include/prisma/). No Python required.

For a more complex example, [Espresso V2](benchmarks/espresso/photo/README.md)
models the drip tray’s 91 holes as openings in the mesh. Even the stream
of coffee and the bubbles are modeled surfaces.

## CPU benchmarks

**Espresso V2 vs. Blender Cycles · 1024 × 1024.** Both engines used the
Italian Morning model and camera with two area lights instead of the gallery
lighting. Times cover rendering through EXR output, not setup or modeling.
Times are medians of three runs after warm-up on three AMD EPYC-Milan CPU
threads. Here, **spp** means samples per pixel.

| Renderer | Time (s) | RGB error ↓ |
| :--- | ---: | ---: |
| Prisma Photoreal · 64 spp | 17.59 | 3.057 |
| Prisma Photoreal · 128 spp | 33.54 | 2.418 |
| Blender Cycles · 64 spp | 36.97 | 2.577 |

At 64 spp, Prisma finished sooner but had more error.
At 128 spp, Prisma took **9.3% less time** than Cycles at 64 spp and came
closer to the reference. At 384 × 384, Cycles finished first: 5.22 s vs.
6.62 s for Prisma at those same sample counts.

RGB error is the mean absolute difference from a 512-spp Cycles reference
on a 0–255 display scale. It measures agreement with Cycles, not realism.

[Compare images and settings](benchmarks/espresso/photo/README.md#cpu-control) · [Raw 1024 px results](benchmarks/espresso/photo/results-1024.json) · [Recalculate the metrics](docs/testing.md#photoreal)

**Animation · [Knot](docs/knot.md).** On four CPU threads, Prisma generated
the model, exported the OBJ and wrote **48 frames in 5.41 s** (320 × 320,
4 spp). This [separate benchmark](benchmarks/speed/README.md) excludes video encoding.

For a faster preview workflow, see the [original Espresso animation in Fast](benchmarks/espresso/README.md#motion).

[Six Knot and Atelier workloads](benchmarks/speed/README.md) took 12.7–31.8%
less time than the previous Prisma CPU implementation. All 53 images and six
OBJ files matched byte for byte. [Tests and troubleshooting](docs/testing.md)

## More examples

| [Knot · animation](docs/knot.md) | [Atelier · glass and liquid](benchmarks/atelier/README.md) | [Atelier · metal](docs/optics.md) |
| :---: | :---: | :---: |
| ![Blue glazed trefoil rotating under fixed lights](docs/knot.webp) | ![Amber perfume inside a thick glass bottle](benchmarks/atelier/images/amber.png) | ![Three rings reflecting one another](benchmarks/atelier/images/alloy.png) |

- **[Portrait](docs/portrait.md)** projects a synthetic reference onto a
  parametric bust. Compare the [CPU render](docs/portrait/front.png) with
  [untextured geometry and strands](docs/portrait/fibers.png), or run
  `make check-portrait` to measure first-hit hair coverage.
- **[Knot](docs/knot.md)** uses C++ alone. Run `make build/knot`, then
  `./build/knot 48 320 4 out/spin` for an OBJ and 48 frames (one turn in two seconds at 24 fps).
- **[Atelier](benchmarks/atelier/README.md)** changes the glass, liquid and
  lighting without changing the bottle geometry.
- **[Berry POP](docs/berry-pop.md)** pairs procedural fruit with a translucent
  gel material. [Install the example tools](docs/setup.md#optional-example-tools)
  to run `make demo` or open the [interactive viewer](docs/viewer.md).
- **[Experimental WebGPU](docs/compute.md)** supports Knot, Atelier and Studio.
  [Compare the browser output with CPU references](docs/compute.md#render-in-a-browser).
  Studio supports Fast and compatible Photoreal stills through the Node.js binding.

## Research scenes

| [Néctar · fibers](benchmarks/nectar/README.md) | [Coins · glass](benchmarks/lab01/README.md#coins) | [Flow · particles](benchmarks/lab01/README.md#mist-and-flow) |
| :---: | :---: | :---: |
| ![Fine fibers on a raspberry](benchmarks/nectar/results/prisma.png) | ![Three tilted glass discs](benchmarks/lab01/images/prisma-1.png) | ![A flowing sheet of particles](benchmarks/lab01/images/prisma-3.png) |

These experiments use their own rendering code, not Studio presets.
[Néctar](benchmarks/nectar/README.md) compares complete raspberry workflows
with different lighting and materials. [Lab 01](benchmarks/lab01/README.md)
explores glass, shadows, fibers, particles and [water impact](benchmarks/lab01/README.md#water-impact).

[Propose a scene or reproduce a benchmark](docs/challenges.md).

## License

Prisma is free to use, modify and sell, including in commercial products,
under the [Apache License 2.0](LICENSE). Keep the license and
[notice](NOTICE) when you redistribute it. A few bundled test assets have
[their own terms](THIRD_PARTY.md). Unless you state otherwise, contributions
you submit are licensed under Apache 2.0 as well.

[Changelog](CHANGELOG.md)
