# WebGPU · Knot, Atelier and Studio

[Overview](../README.md) · [Results and images](../benchmarks/speed/README.md) · [CPU Atelier](../benchmarks/atelier/README.md)

This experimental renderer implements **Knot, perfume, alloy, lens and Studio scenes** in
[WGSL](../examples/compute/). It is not an automatic converter for arbitrary
C++ shaders. It does not port Berry POP, Lab 01 or Néctar. The C++ library
still works without Node, WebGPU or a graphics driver.

## Render in a browser

From the repository root, with the [C++ toolchain](setup.md) and Node.js 24:

```sh
make build/gpu-scene build/knot build/atelier
node examples/compute/preview.mjs build/prisma.html
```

Open the new file locally. It contains five CPU references, the corresponding
scene data, the shaders and the Atelier gallery. No server or npm packages are
needed. Choose a model, click **Render with WebGPU** and switch between CPU,
WebGPU and the 16× absolute difference. Save PNG exports the selected view.

The browser chooses the adapter. When WebGPU is unavailable the CPU gallery
is still useful. An identified software adapter needs a second click and
will not produce hardware timings. The browser times device setup, compilation
and upload separately from dispatch through pixel readback. A repeat render
reuses the pipeline. **The CPU reference is precomputed**, not a live CPU
measurement or a basis for a speedup claim.

## Render from the command line

For offline frames, the optional [Dawn binding](https://github.com/dawn-gpu/node-webgpu)
provides WebGPU in Node.js. The command requests **Metal on macOS** or
**Vulkan on Linux**. It fails on an unavailable adapter rather than timing
a different renderer. Use a fresh output directory for each take.

```sh
make build/gpu-scene build/knot build/atelier
pnpm --dir examples/compute install --frozen-lockfile --ignore-scripts
node examples/compute/render.mjs knot 1 512 8 out/knot-gpu
node examples/compute/render.mjs perfume 1 256 32 out/amber-gpu --yaw 19
node examples/compute/render.mjs perfume 1 256 32 out/marine-gpu --yaw -26 --marine 1 --aperture .12
node examples/compute/render.mjs alloy 1 256 32 out/alloy-gpu --rough .39
node examples/compute/render.mjs lens 1 256 32 out/lens-gpu
```

Arguments: `SCENE FRAMES WIDTH SPP NEW_DIRECTORY`. Use 1–360 frames, 1–2048
square pixels per side and 1–256 **uniform** camera samples per pixel. The
sample seed is zero. For Atelier, use the same `--yaw`, `--light`, `--rough`,
`--density`, `--aperture` and `--marine` controls as the [CPU version](../benchmarks/atelier/README.md#run-a-take).
Marine is a perfume option. Use at least 16 px for comparison with Atelier CPU.

Each invocation writes an OBJ and one P6 PPM per frame. The adapter and
phase times are in `timings.json`. Setup starts after module imports;
`scene_obj_ms` covers the C++ exporter and reading its stream.
`compute_readback_ms` measures wall time until buffer mapping, **not** GPU
cycles. Frame wall time also includes RGB packing and PPM output. For a
sequence, render multiple frames in one invocation to share the pipeline,
mesh upload and output buffers.

## Studio

With the same Node setup above, build the Studio worker. The CLI passes the
assembled mesh, flattened BVH, material table, transforms and camera to Dawn
without writing an intermediate scene. Use a new path for each output.

```sh
make build/studio
s=benchmarks/espresso/espresso.json
./prisma preview "$s" --webgpu --width 512 --spp 16 --progressive out/stages --out out/gpu.png
./prisma preview "$s" --width 512 --spp 16 --workers 4 --depth 1 --out out/cpu.png
python3 tests/studio_gpu.py
```

Optional `--progressive NEW_DIRECTORY` reuses the device's **linear sums**
and saves intermediate P6 PPMs after 1, 4, 16 and 64 samples when below the
requested total. A 16-spp job writes 1- and 4-spp previews, not 21 samples.
No recomputation is needed. The final PNG or PPM is a separate file.
The intermediate readbacks and file I/O invalidate compute-only timing.
Studio shares the CPU geometry worker across live requests, not the Node
process or GPU pipeline. Compare identical sample counts and **depth 1**:
WebGPU supports a maximum width of 2048, one reflected split, no CPU
worker override and no linear EXR output.

On a software-only Vulkan host, add `--allow-software` to the WebGPU
command and to the test, **not** to the CPU command. Software timings are
suppressed. The [Espresso controls](../benchmarks/espresso/README.md) compare
both poses and an alternate finish and check the intermediate outputs
against independent draws. Studio is separate from the five-view browser demo.

## Compare like for like

Use Python 3.9+ after the Node setup. The first command checks three Knot
poses with partial workgroups and a partial sample batch, the four Atelier
views, geometry identity and CLI guards. The second saves full-size pairs,
the adapter identity and image errors, without reporting speed.

```sh
python3 tests/check_gpu.py
python3 tests/check_gpu.py --evidence out/pairs
```

On a machine with only a software Vulkan implementation, add
`--allow-software` to either of these commands or to the Node renderer.
Do not interpret those numbers as physical GPU performance.

To measure an actual device, run:

```sh
python3 tests/check_gpu.py --benchmark hardware.json
```

The benchmark rejects a software adapter. It warms each mode once per case,
then times four pairs in alternating order. Both commands start a new process,
render one view with **the same samples**, export OBJ and save PPM. It uses
four CPU workers, 512 px at 8 spp for Knot and 256 px at 32 spp for Atelier.
CPU adaptive sampling is disabled. The JSON includes all measured runs,
median wall times and their CPU/GPU ratio. Report the chip, OS, power mode
and toolchain alongside it. A short take can spend more time starting Node
and compiling the shader than rendering.

For an animation, compare entire turns separately, with fresh output paths:

```sh
time ./build/knot 48 320 4 out/cpu-turn 4
time node examples/compute/render.mjs knot 48 320 4 out/gpu-turn
```

## Implementation and limits

The [exporter](../examples/compute/export.cpp) emits little-endian triangles,
a flattened BVH with subtree skips, studio lights and rotations. Knot traces
object-space rays; Atelier keeps the mesh fixed and rotates the camera and
studio. The [shared kernel](../examples/compute/kernel.mjs) accumulates batches
of up to four samples on the device, with one final readback per frame.
The WGSL shaders evaluate materials and lighting, not the reference images.
Keep changes to C++ shading and WGSL in sync. The gallery is illustrative;
it is not used as a texture or as shader input.

GPU arithmetic, ray ties and refraction near a boundary can produce different
pixels. The checks use identical OBJ bytes and compare display RGB, not
physical realism. See [validation limits and measured differences](../benchmarks/speed/README.md#webgpu-output-check).
There is no native Apple GPU timing in the archive.

## Studio Photoreal on WebGPU

Use the optional Dawn runtime for Studio `render` on Metal (macOS), Vulkan
(Linux), or D3D12 (Windows where supported by the binding). For example:

```sh
./prisma render scene.json --photo photo.json --device auto --width 512 --spp 32 --out frame.png
./prisma render scene.json --photo photo.json --device gpu --width 64 --spp 8 --out linear.exr
```

Run `./prisma devices` to check the worker build and adapter discovery.
Discovery is not a scene compatibility test. The CLI accepts `--device` for
`preview`, `render` and `benchmark`. JSONL `preview` and `render` accept
the same `device` key. Compare `requested_device` with `device`.
[Measure paired frames](../benchmarks/device/README.md) before choosing a device for speed.
 `cpu` is the default
and does not probe for an adapter. `auto` tries WebGPU only for supported
scenes, on a non-software adapter, and at or above 4,194,304 pixel-samples
(`width * width * spp`). This cutoff is a policy, not a measured speed claim.
If the probe fails or times out, or GPU rendering fails or exceeds its
300-second process timeout, `auto` renders the frame on CPU. Read `device`
for the actual choice and `device_fallback` for the reason when `auto` uses
CPU. Explicit `gpu` errors rather than silently changing renderer; add
`--allow-software` to that mode for validation only. Software timings are
suppressed. Existing Fast `--webgpu` remains available; with Fast `render`,
`auto` requires `--depth 1` instead of reducing the CPU default depth.

The `photo-gpu` worker exports the private displaced BVH, softboxes, lens,
procedural and image texture parameters, map texels, and the CPU LayerEnergy
and Sobol tables. Dawn batches up to four samples per dispatch over bounded
pixel tiles and reads back float32 RGB sums and squared-luminance sums.
The worker averages RGB without exposure for EXR; for PNG or PPM it uses
exactly the same denoiser and film as the CPU path. At equal distances
the shader keeps the lowest triangle index and the CPU the first one its
binary tree reaches. Those ties and floating-point shader arithmetic can
cause pixel differences. The GPU limit is 2048 pixels per side and 256 spp.

HDR panoramas travel with their CDF rounded up to the 24-bit grid of the
random numbers, so both devices pick the same texel. Denoising, exposure,
tone curve and glare run in the worker after the readback, shared with the CPU.
CPU worker overrides and options that change the integrator (`blue_noise`,
`seed`, `noise`, `oidn`, `detail`, `energy`, `metal_edge`, `glass_rough`,
`dispersion`), imported Photoreal models, `sky` and `haze` are CPU-only: `auto` reports a CPU selection reason and forced
`gpu` rejects them.
Progressive checkpoint output remains Fast-only. Height maps are supported
through CPU mesh displacement, not a second application in the shader.

`make check-device` tests selection and CPU recovery without a GPU.
After building `build/studio`, run `tests/check_photo_gpu.py` with Python
for a matched linear comparison and a denoised HDR product shot. It skips when Dawn or an eligible
adapter is unavailable. Pass `--allow-software` to compare on software, or
`--packet-only` to check serialization and displacement without Dawn.
