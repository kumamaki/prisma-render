# Native CPU creation · controls and measurements

Does the same editable scene produce the same PNG with different CPU worker
counts? How much does reusing a simulation save? Does an accurate front
silhouette imply a good three-quarter view? These are separate questions.

For the workflow from a request or a reference, see [Create with Prisma](../../docs/agent-creation.md).
No Blender, Three.js, Node.js, GPU or Python package is required for these
controls. Run at the repo root with a fresh output path for every command.

## Repeat the eight studies

```sh
make build/studio
make check-create
python3 benchmarks/create/measure.py out/fast --width 320 --spp 8 --workers 3 --runs 3
python3 benchmarks/create/measure.py out/photo --width 384 --spp 24 --workers 3 --runs 3 --photo
python3 benchmarks/create/report.py out/photo/machine out/photo/dress out/photo/splash --out out/studies.html
```

Open the last file offline. The reader first checks the local input hashes, run
median, and worker control. It embeds the final PNG, three Fast checks and any
mask diagnostics, not the original reference images. Keep `report.json` and
all files in each challenge directory for verification. The report identifies
the renderer binary and external HDR or texture files. Keep the same compiler
and architecture for exact reproduction; byte equality across machines is not
promised.

### Recorded run

AMD EPYC 7413, Linux x86-64, GCC 13.3.0, default optimized Makefile build,
Python 3.12.12. The [record](results.json) contains individual elapsed times,
image and recipe hashes, replay pairs and the mug scores. All 16 scene/mode
cases had **one PNG hash per case** across warmup, three measured runs at
three workers, and a one-worker control. No detected framing or floor warnings
on these poses. A consistent image can still be a poor match to a brief.

| Study | Triangles | Fast 320² · 8 spp | Photoreal 384² · 24 spp |
| --- | ---: | ---: | ---: |
| Perfume | 11,504 | 871 ms | 2.599 s |
| Berry | 46,088 | 183 ms | 2.642 s |
| Espresso machine | 55,626 | 184 ms | 2.627 s |
| Sneaker | 81,440 | 115 ms | 2.187 s |
| Character | 65,500 | 79 ms | 2.162 s |
| Dress | 66,184 | 86 ms | 2.207 s |
| Splash | 79,224 | 803 ms | 2.492 s |
| Duet | 130,164 | 113 ms | 2.399 s |

The table gives medians for render, readback, PNG encoding and writing a fresh
file **inside a warm Studio session**. Process start, scene creation, review,
GLB export and hashing are outside that interval. Pose time is 0.18 s except
for Splash (0.133 s). The two columns have deliberately different budgets
and integrators: do not divide them to infer a speedup. These are small
study images, not predictions for a 1080p production frame or Metal.

### Replay

Each invocation also compares fresh and persistent Studio workers at ticks
12, 16, …, 48 (120 Hz), alternating which method runs first. The update
timer measures the Python scene update and native geometry preparation,
including acceleration structures, but not process launch, rendering or
reading the comparison mesh. Discard the first pair for timings. Compare
all ten local mesh payloads byte for byte by hash. The fresh method rebuilds
the entire scene: these are workflow savings, **not** solver-only speedups.

| Study | Fresh → persistent, first invocation | Fresh → persistent, second invocation |
| --- | ---: | ---: |
| Dress | 83.46 → 6.74 ms | 75.69 → 5.97 ms |
| Splash | 98.83 → 63.58 ms | 95.40 → 62.53 ms |

All 40 paired hashes matched. Cloth retains the same topology. A changing
liquid surface can require remeshing and a new BVH. Scrubbing back to an
earlier tick must not depend on the previous request; the integration test
also checks a forward/backward GLB round trip.

## Can a fitted silhouette predict an unseen view?

```sh
python3 benchmarks/create/holdout.py out/mug
./prisma challenge out/mug/inflate/scene.json --reference out/mug/source/0.png \
  --side out/mug/source/90.png --width 160 --spp 8 --min-iou 0.90 --out out/mug-check
python3 benchmarks/create/report.py out/mug-check --out out/cup.html
```

A hollow lathed cup with a separate handle supplies centre-sampled 320²
silhouettes at 0°, 45° and 90°. Each candidate uses its known 99 mm height,
the same optics and orbit radius. Only the two-view hull sees the 90° mask
during fitting. No fitter receives the 45° mask. Scores are intersection over
union of masks centred and resampled to 160², not material or depth accuracy.
The CLI's independent review traces a 192² buffer and can differ slightly.

| Geometric assumption | Front (fit) | 45° (not fitted) | Right |
| --- | ---: | ---: | ---: |
| Revolution | 0.7570 | 0.8064 | 0.7601 |
| Elliptical loft | 0.9094 | 0.9154 | 0.7927 |
| One-view hull | 0.9681 | 0.7414 | 0.9641 |
| Two-view hull | 0.9729 | 0.7155 | 0.9708 (fit) |
| Rounded inflation | 0.9699 | 0.8650 | 0.7748 |

The hull can preserve the handle opening yet make the handle as deep as the
cup. Conversely, loft fills the hole but scores best at 45°. Check openings,
volume, normals and semantic parts as well as the score. This is a development
fixture, not an independent validation set: inflation was added after inspecting
the first four rows. No customer photo was used.

## A fresh reference or a written challenge

1. Record the exact brief, permitted references and their hashes, scale or
   assumptions, desired views, motion, physical details, materials and formats.
   Decide whether the task tests the automated fitter or a modeling agent.
2. Before seeing any trial, fix resolution, samples, depth, time, worker count,
   time limit, allowed edits and any pass thresholds. Use the same machine
   and settings for a performance comparison. Record modeling and revision
   time separately from render time.
3. Keep a second view hidden until after freezing the model and camera.
   For an upright front image try `./prisma fit front.png --height 140 --mode
   loft --out out/model.json`. For a textual brief build named parts. Do not
   count a supplied side image as an unseen control if used during fitting.
4. Run `./prisma challenge out/model.json --reference front.png --side right.png
   --out out/trial`. Omit references for a brief-only test. Use explicit
   `--min-iou` or `--min-side-iou` only if the brief calls for a numeric target.
   Keep failed reports. Compare the final camera, right view, rear and an
   oblique angle, not just an aggregate score.
5. Deliver the editable recipe, light rig, sources, actual images, GLB or OBJ
   and limitations. Confirm that a second agent can make a targeted change
   without engine edits before making any claim about general agent usability.

## Motion proof

```sh
python3 benchmarks/create/reel.py out/motion --width 768 --spp 32 --frames 48 > out/motion.jsonl
```

This renders four independent camera moves (character, dress, splash, machine)
on CPU. Use `--shot machine` to reproduce a single shot. Each pose has a
128² first-hit framing check, not an aesthetic judgment. `sequence.pngs` is
a stream of complete PNGs, 48 per shot. Playback at 24 fps is an eight-second
proof with deliberate time remapping, not real-time rendering. An optional
video encoder can package the frames after the render:

```sh
ffmpeg -f image2pipe -framerate 24 -vcodec png -i out/motion/sequence.pngs \
  -c:v libx264 -preset slow -crf 14 -pix_fmt yuv420p -movflags +faststart out/motion.mp4
```
