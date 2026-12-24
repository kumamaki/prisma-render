# Studio device comparison

Compare identical framing and sampling across CPU and WebGPU. There are two
different questions: does the image agree, and is the final file ready sooner?
A software adapter can answer only the first.

## Plan and reproduction

1. From the repository root build the worker and check the optional adapter.
2. Render Dial and Espresso in Fast (one reflection) and Photoreal. Hold
   sampling and materials fixed. Discard one warm-up per case and device.
3. Alternate the order of CPU and GPU, verify hashes for repeatability on each
   device, then compare the final RGB PPMs. A changed device or failed frame
   aborts the run. A speed ratio is not an image-quality verdict.
4. Repeat on each physical target at production dimensions before using the
   results to route work. Record driver, power mode and competing load.

```sh
make build/studio
pnpm --dir examples/compute install --frozen-lockfile --ignore-scripts
./prisma devices
python3 benchmarks/device/compare.py out/device --width 512 --spp 16 --runs 5
```

Use a new output directory. The report includes the CPU, adapter, OS, worker
hash, run times, medians, CPU/GPU ratio, RGB errors and hashes. Times are
milliseconds from the render action through the final file write. Scene
setup is excluded. The WebGPU path includes probing, packing, a fresh Node
process and pipeline, transfer, compute, readback and final processing.
It does not measure isolated shader throughput. CPU workers default to
the engine policy; `--workers N` in this script applies to CPU only.

On a host with a configured software Vulkan driver use:

```sh
python3 benchmarks/device/compare.py out/validation --validate-software --width 128 --spp 8 --workers 3 --runs 3
```

This permission is only for image validation. Software timing and speedup
are null. For a single-scene PNG measurement, use:

```sh
./prisma benchmark examples/studio/dial.json --device cpu --width 512 --spp 16 --runs 3
./prisma benchmark examples/studio/dial.json --device auto --width 512 --spp 16 --runs 3
```

Add `--photo examples/studio/tabletop.json` to both for Photoreal, or
substitute `--device gpu` to require hardware. The JSON names the actual
device; Auto is not synonymous with GPU. These commands use preview defaults.

## Validation snapshot · Linux, AMD EPYC-Milan, SwiftShader 5.0.0

[Raw paired results](validation/results.json), 128 × 128, 8 spp, three measured
pairs per case, three CPU workers. RMSE and maximum absolute error are in
8-bit channel levels, not percentages. All outputs were repeatable within
each device. None were byte-identical across devices.

| Scene | Integrator | CPU median (ms) | WebGPU RMSE vs CPU | Max error |
| --- | --- | ---: | ---: | ---: |
| Dial | Fast | 45.513 | 0.01353 | 2 |
| Dial | Photoreal | 154.590 | 0.10452 | 2 |
| Espresso | Fast | 50.362 | 0.00451 | 1 |
| Espresso | Photoreal | 130.613 | 0.09706 | 2 |

Separately, the existing 72 × 72, 4 spp Espresso HDR regression went from
2.201 RMSE on `593d62b` to 0.160 with bounded-angle sine/cosine in the
sampling shader. The acceptance limit remains 1.5. That test had outliers
above two levels; do not extrapolate the table to other shots or drivers.

### Auto fallback, not GPU performance

Dial, 512 × 512, 16 spp, one warm-up and three PNGs per mode, default worker
policy. Separate runs on a shared host; run-to-run variability and probe
overhead are both included. These are not estimates of probe cost.

| Path | CPU median | Auto median | Actual Auto device | PNG hash vs CPU |
| --- | ---: | ---: | --- | --- |
| Fast | [1.325 s](validation/fast-cpu.json) | [1.409 s](validation/fast-auto.json) | CPU | identical |
| Photoreal | [4.214 s](validation/photo-cpu.json) | [5.587 s](validation/photo-auto.json) | CPU | identical |

The physical adapter probe found no Vulkan device. With SwiftShader enabled,
Auto rejected emulation and forced GPU failed instead of returning a CPU
frame. No hardware speedup was measured.
