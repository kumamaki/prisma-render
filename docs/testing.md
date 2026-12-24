# Verification and troubleshooting

[Setup](setup.md) · [Render commands](../README.md) · [Benchmark protocol](../benchmarks/nectar/README.md)

Run from the repository root. The checks below are separate: a passing
core test does not confirm that a browser can load the viewer.

[Lab 01: optics, particles and simulation checks](../benchmarks/lab01/README.md)

## Native creation and references

Run `make check-create` after changing Studio authoring or dynamics. It covers
geometry, input errors, time reversal, native meshes, GLB morph playback,
MCP calls and first-hit comparisons. See [the evaluation protocol](../benchmarks/create/README.md)
for CPU timings and held-out views. After the optional WebGPU setup, run
`python3 tests/check_create_gpu.py` for the two texture kernels. This is not a
replacement for `tests/check_photo_gpu.py` or a hardware speed measurement.

## Performance and optional compute

Run the [matched CPU benchmark](../benchmarks/speed/README.md) against the pinned baseline.
For [Knot and Atelier WebGPU](compute.md), run `python3 tests/check_gpu.py` after setup.
Use `python3 tests/check_gpu.py --benchmark hardware.json` for a matched hardware test.
Software validation is not a hardware speed measurement.

## Portrait

Run `make check-portrait` for projection, signed flow, surface attachment,
ribbons, coverage and the [Mira](portrait.md) CPU example. A no-strand
control must give an empty mask even though the texture contains hair.
`make benchmark-portrait` measures geometry, acceleration structure and
sampling separately. Neither target changes Studio or requires a GPU.

## Photoreal

Run `make check-photo` for the HDR reader, direction PDFs, scattering, white-furnace energy,
worker determinism, per-material maps, displacement isolation, invalid asset
handling, filter error against an unfiltered 128-sample frame, EXR display
independence, light occlusion, penumbra,
indirect color transfer and all three Espresso V2 recipes. Run
`make check-studio` separately for the original worker and export contracts.
See the [CPU control](../benchmarks/espresso/photo/README.md) for the paired
renders. Recompute all sixteen sets of timings and RGB metrics from the
archived trials and images with `python3 benchmarks/espresso/photo/report.py`.
Neither the tests nor the report require Blender or third-party Python packages.

## Core

```sh
make check
```

[The C++ test](../tests/core.cpp) checks rejection of an empty mesh, BVH hits
and misses, masks, ray limits, normals, PPM header and payload, background and
center pixels. It requires identical bytes with one and three workers.
Keep assertions enabled; do not supply `-DNDEBUG` for this check.

The [OBJ test](../tests/obj.cpp) also runs under `make check`. It exercises
incomplete normals, one-based indices and rejection of invalid geometry.

[Optics tests](../tests/optics.cpp) cover a two-interface slab, absorption,
total internal reflection, the focus plane, a vertical softbox, shader
failures and sampling budgets. All run under `make check`.

## Studio and Espresso

```sh
make check-studio
```

[Geometry tests](../tests/geometry.cpp) check winding, unit normals, signed
volume, reversed edge pairs, Euler characteristic, reflection and through-rays.
[CLI tests](../tests/check_studio.py) exercise invalid JSONL and rollback,
no overwrite, material reuse, mesh refit, cold-frame equivalence, repeated
parts, mirrored OBJ, EXR scanlines, vapor occlusion and a GLB-to-scene round trip.
They check that every welded surface is connected and inspect
the **exported** GLB, including 455 clear paths through the tray, metal between
openings and a negative control that blocks a hole. These are not tests of
structural or mechanical safety.

For a longer [edit regression](../tests/studio_edits.py), use
`python3 tests/studio_edits.py` after building the worker. It alternates
120 seeded edits with 120 rejected transactions, then restores the original
model. Every fifth edit compares the saved document against an independently
updated copy. Both GLB and PPM must match a fresh process byte for byte.

After [optional CSG setup](studio.md#booleans-optional), `make check-csg`
checks known solid volumes, a through-cut and an empty intersection.
For [WebGPU](compute.md#studio), use `python3 tests/studio_gpu.py`. For the
[offline assembly viewer](../benchmarks/espresso/README.md#offline-viewer)
run `node tests/espresso-view.cjs build/espresso/Prisma-Espresso.html` after
bundling with Playwright available as described under [Viewer](#viewer).
The viewer test switches both finishes, checks both embedded downloads against
disk, exercises movement and controls, and simulates unavailable WebGL 2.
The viewer build loads the GLBs independently of the worker, cross-checks
materials and each object's world bounds in Three.js at 0, 0.615, 2.5 and
3.75 seconds, and compares the positions, normals and indices across finishes.

### Optional Blender import

After building the viewer, create reference bounds from the public CLI.
The [Blender check](../tests/espresso_blender.py) takes a directory with
`Espresso.glb`, `Lacquer.glb` and `inspection.jsonl`. Run in a new background
process, never an open project. It uses an empty scene for each import.

```sh
s=benchmarks/espresso/espresso.json
for t in 0 3 4; do ./prisma inspect "$s" --time "$t"; done > build/espresso/inspection.jsonl
blender --background --factory-startup --python-exit-code 1 --python tests/espresso_blender.py -- build/espresso
```

This checks material assignments, triangle count, a four-second track and the
world-space bounds of all 150 instances in both finishes at three times. It
does not compare Blender shading, playback between keys or render times.

## Atelier

```sh
make check-atelier
python3 benchmarks/atelier/report.py
```

Python 3.9+ is sufficient. The first command renders tiny scenes and checks
topology, dimensions, normals, CLI errors, repeatability across thread counts
and geometry preservation across material edits. The liquid surface is
intentionally open at its rim. The second command **reads the recorded
measurements**, not a fresh timing run. See [Atelier](../benchmarks/atelier/README.md)
to reproduce the experiment and inspect the 96-frame sequence.

## Knot

```sh
make check-knot
```

The [sequence test](../tests/check_knot.py) uses Python 3.9+ to inspect a
still and an eight-frame turntable in a temporary directory. It checks the
exported vertex normals, edge pairing across both seams, frame numbering,
distinct views, repeatability of the initial pose and invalid inputs. This
is not a test for self-intersections or perceptual motion quality.

## Berry POP

```sh
pnpm --dir examples/berry-pop install --frozen-lockfile --ignore-scripts
make check-demo
```

[The PNG test](../tests/check_demo.py) checks 640 × 640, 8-bit RGB, then
compares the decompressed unfiltered scanlines to the checked-in references.
It is specific to this writer, not a general PNG comparator. Both files should
report `exact RGB match`. For visual review, check the lobes and reflections
on the raspberry and the leaves, seeds and stem on the strawberry.

## Viewer

[Launch the viewer and learn the controls](viewer.md).

After installing the Berry POP dependencies, install the test browser separately.
This keeps Playwright out of the example lockfile.

```sh
make preview
npm install --prefix build/qa --no-audit --no-fund playwright@1.56.1
build/qa/node_modules/.bin/playwright install chromium --only-shell
NODE_PATH="$PWD/build/qa/node_modules" node tests/preview.cjs
```

[The browser test](../tests/preview.cjs) serves built files in memory, with no
running HTTP server. It checks English labels, rotation, lighting changes with
pose preserved, reset, macro, pinch, pan, wheel smoothing, keyboard controls and
browser errors. Inspect `build/mobile.png`, `build/desktop.png` and the per-fruit
front and side captures. The test uses a headless browser with sandboxing
disabled; use an isolated test environment and trusted local files only.

## Benchmark data

Recalculate the six CSV rows without Blender, then compare with the archive:

```sh
mkdir -p build
python3 benchmarks/nectar/report.py benchmarks/nectar/results/takes.json > build/recomputed.csv
diff -u benchmarks/nectar/results/benchmark.csv build/recomputed.csv
```

No diff is expected. This tests the recorded data, not the current machine's speed.
For new measurements, use the [separate Linux harness](../benchmarks/nectar/README.md).

## Common problems

| Symptom | What to check |
| --- | --- |
| Repository not found | Check the public HTTPS clone URL in [setup](setup.md#clone-and-verify) and your network connection. |
| Missing `std::jthread` or `starts_with` | Check both compiler and standard library versions. Restore `-std=c++20` if overriding flags. |
| Missing `three` | Install from the repository root with `pnpm --dir examples/berry-pop install --frozen-lockfile --ignore-scripts`. |
| Cannot open a mesh or find the executable | Run `make all meshes` before calling the Python script directly. Run it from the repository root. |
| Outside render limits | Check the [CLI limits](berry-pop.md); use 320 pixels, 4 samples and 4 workers as a small case. |
| Pixel mismatch | Check frame IDs, dimensions, sampling and compiler flags. Rebuild with `make -B check-demo`. Different math libraries can round differently. Inspect actual vs expected; do not replace references to silence a failure. |
| Blank viewer | Serve only `build/preview/` over HTTP, not `file://`. Check WebGL 2 support, the browser console and that `make preview` ran after the last change. |
| Playwright missing or unsupported | Run the isolated install above. Chromium was checked on Ubuntu 24.04 x64; Playwright 1.56.1 could not install its shell on Ubuntu 26.04 x64. Use a supported browser environment. |
| Cannot write a frame | Check that the output directory exists, is writable and has space. Reduce the width before increasing sample count. |

## Reference check record

The English guide was checked on Linux against the files in this repository.
This is a record of the guide validation, not a live CI badge.

| Check | Observed result |
| --- | --- |
| C++ core and standalone example | Thread outputs identical; 256 × 256 triangle rendered and inspected |
| Knot | OBJ reimported with Three.js (24,576 triangles); 48 distinct frames at 320 × 320 and a two-second H.264 encode at 24 fps |
| Berry POP | Both 640 × 640 renders matched every reference RGB channel; 320 × 320 macro rendered |
| Chromium | Mobile (390 × 844) and desktop (1280 × 800) captures inspected; interaction checks passed on Ubuntu 24.04 |
| Néctar archive | Six CSV rows regenerated exactly from timestamps |
| Néctar native still | 1080 × 1080 RGB matched the archived Prisma PNG exactly |

The native still check does not benchmark Blender. [Recorded paired runs](../benchmarks/nectar/README.md#recorded-runs)
are separate evidence. Native Windows, WSL and macOS were not exercised in this validation.

## Offline compute preview

After following [the browser demo setup](compute.md#render-in-a-browser), use
`node tests/compute-preview.cjs` with Playwright Chromium on `NODE_PATH`
as in the viewer test. It checks repeated software rendering, state reset
on scene changes, offline operation and the mobile no-WebGPU fallback.
This is a functional test, not a physical GPU benchmark.
