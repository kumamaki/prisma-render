# Set up Prisma

[Back to Prisma](../README.md) · [First scene](scenes.md) · [Troubleshooting](testing.md)

Choose the smallest toolchain for your task. The core does not need the Berry POP
dependencies. The benchmarks are separate from both.

| Task | Tools |
| --- | --- |
| Core, triangle and [Knot](knot.md) | Git, GNU Make, C++20 compiler and standard library with `std::jthread` and floating-point `std::to_chars` |
| [WebGPU](compute.md) (optional) | Core and Atelier tools, Node.js 24; pnpm 11 and a Metal or Vulkan device for the Node renderer |
| [Studio](studio.md) and [Espresso](../benchmarks/espresso/README.md) | Core tools, Python 3.9+, little-endian CPU. Optional CSG needs Python 3.11+ and two wheels; optional offline viewer bundling uses Node.js 24 and pnpm. |
| [Photoreal](photoreal.md) and [Espresso V2](../benchmarks/espresso/photo/README.md) | Same as Studio. The CPU path tracer and the results reader need neither Blender nor third-party Python packages. Blender is only needed to generate new Cycles references or to check GLB imports. |
| [Portrait](portrait.md) | Core tools for the header, Python 3.9+ standard library for the example and measurements |
| [Atelier](../benchmarks/atelier/README.md) | Core tools; Python 3.9+ for measurement scripts |
| Berry POP PNGs | Core tools plus Node.js 24, pnpm 11, Python 3.9+ (standard library only) |
| [Interactive viewer](viewer.md) | GNU Make, Node.js, pnpm, a local HTTP server and a WebGL 2 browser |
| Browser automation | Viewer tools plus npm and Playwright Chromium; [isolated install](testing.md#viewer) |
| [Lab 01 studies](../benchmarks/lab01/README.md) | C++20, Node.js 24; OpenMP for the water solver |
| Recalculate archived results | Python 3.9+ only |
| Rerun both timed pipelines | [Linux benchmark environment](../benchmarks/nectar/README.md) |

The Linux reference run used GCC 15.2, Node.js 24.20, pnpm 11.25 and Python 3.12.
The macOS and Windows instructions are setup guidance, not claims of native test coverage.

## Linux

On recent Ubuntu or Debian releases:

```sh
sudo apt-get update
sudo apt-get install git build-essential python3
g++ --version
make --version
```

On other distributions, install equivalent packages. Older standard libraries may
lack C++20 threading support even when the compiler accepts `-std=c++20`.

## macOS

Install the command line developer tools with `xcode-select --install`. After
installation, check `clang++ --version` and `make --version`. Use a recent
Apple Clang with C++20 library support. With Homebrew, `brew install make python`
provides GNU Make as `gmake` and Python 3. Replace `make` with `gmake` in the
examples if needed, for example `gmake CXX=clang++ check`.

## Windows

Use **WSL 2 with Ubuntu**, not a native MSVC prompt. On a system without WSL,
run `wsl --install -d Ubuntu` in administrator PowerShell, restart if prompted
and finish the Ubuntu account setup. Inside Ubuntu, follow the Linux instructions.
Clone under your Linux home directory. Install the Linux versions of Node.js,
pnpm and Python there too, rather than mixing Windows executables with WSL.

## Clone and verify

The public repository can be cloned over HTTPS without a GitHub account.

```sh
git clone --branch dev https://github.com/Mdx2025/prisma-render.git
cd prisma-render
make check
```

The test writes `build/single.ppm` and `build/multi.ppm`. If you change compiler,
flags or operating system, use a fresh checkout or force a rebuild with
`make -B check` and `make -B check-demo`. Never copy the binary meshes between hosts.

For a first model and animation, follow [Knot](knot.md). No Node.js packages
are required. The optional sequence test uses Python 3.9+ and video encoding
uses FFmpeg.

## Optional example tools

Install Node.js 24 from [Node.js](https://nodejs.org/en/download) or your
version manager. With npm available, install pnpm for your user-managed Node
environment, then check the versions in the same shell:

```sh
npm install --global pnpm@11
node --version
pnpm --version
python3 --version
pnpm --dir examples/berry-pop install --frozen-lockfile --ignore-scripts
make check-demo
```

The installation needs registry access. Afterward the renderer and viewer
use local files. [Render Berry POP](berry-pop.md) or [open the 3D viewer](viewer.md).
