# AGENTS.md — prisma-render

Facts and rules for coding agents (Codex, Claude Code, the OpenClaw fleet) working in this repository.
Keep it short and true. When a task changes a command, folder or rule below, update this file in the same PR.

## Two kinds of work

- **Creating a product, render, animation or GLB with Prisma:** follow [docs/create-a-product.md](docs/create-a-product.md). You only add a scene and its light file. The branch, test and commit rules below do not apply unless you are asked to commit it.
- **Starting from an image, creating procedural shapes, cloth or liquid, or evaluating a challenge:** see [native creation](docs/agent-creation.md) for the CPU-only workflow. Look at the actual images, including intermediate poses. Never count a fitted view as a blind test.
- **Changing the engine, tools or docs:** follow the rest of this file.

## Project

- Prisma Engine: standalone offline C++20 renderer for product imagery.
- Repository: `Mdx2025/prisma-render`.

## Commands

- Native authoring: `make check-create` verifies `./prisma create`, `fit`, `review`, `challenge`, `mcp` and cloth GLB baking. For timing, see [the protocol](benchmarks/create/README.md).
- For interactive review links, use `make preview` after installing example dependencies. Serve only `build/preview/`. Reuse `viewer/camera.mjs` for smooth interaction; do not replace the viewer with stills.
- Run `make check` for the core. Use the README for Berry POP dependencies and `make demo`.
- Studio: `make check-studio` checks the worker and the JSON CLI. See `docs/studio.md` for optional CSG, `docs/compute.md` for Studio WebGPU and `benchmarks/espresso/README.md` for the offline proof. Use fresh output paths.
- Portrait: `make check-portrait` tests the opt-in C++ helpers and Mira example. See `docs/portrait.md` for CPU timings, fresh PNGs and first-hit diagnostics. Keep the reference and fitted landmarks in `examples/portrait/`, not in the library.
- Photoreal: run `make check-photo` for the opt-in CPU path tracer and `make check-studio` for Fast regressions. See `docs/photoreal.md` and `benchmarks/espresso/photo/` for the three shots and separate Cycles control.
- Product: `make check-product` for `prisma::product`, page-aware stills with a separate accent layer. Glass is `openpbr::Params`; materials and lights stay in the calling scene. For motion blur, `add` one stage per moment to `product::Exposure`. `Denoiser::Neural` needs Open Image Denoise 2; its test is skipped without it.
- Engine speed and options: `make check-engine` compares the wide BVH with the binary one and brute force, and checks samplers, denoising and display curves. `make check-device` checks CPU/GPU selection; `python3 tests/check_photo_gpu.py --allow-software` compares both renderers. Any BVH or integrator change must keep default pixels identical. `make tuned` (GCC) builds the profile-guided worker. Quality against time: `benchmarks/v3/`. Check `./prisma devices` and follow [the device protocol](benchmarks/device/README.md) for paired Studio runs.
- Whole models: `make check-scenes` checks textures, instances, damaged files, sun, sky and haze on files it writes itself. See `docs/import.md`. A scene is never refused for its size, and a part that cannot be read is named in `notes` while the rest renders.
- Animation: `make check-animation` checks the Photoreal shutter and `./prisma animate`. See `docs/animation.md` for a runnable sequence.
- Knot: `make check-knot` for CPU. Optional WebGPU for Knot and Atelier in `examples/compute/`: follow `docs/compute.md` to build the exporter and run `python3 tests/check_gpu.py`. Do not report software adapter timings as hardware speed.
- For optics and CLI edits, run `make check-atelier`. Use `python3 benchmarks/atelier/report.py` to read the archive, not to time a new render.
- On the MDX fleet host, builds, typechecks, lint and tests run through `test-remote run <slug> -- <command>`, never as bare commands.
- Size tests to the change (`~/.openclaw/workspace/docs/fast-tests-playbook.md` §0): add a test only for a real risk, open only the screens the change touches, and keep browser suites in CI selected by impact with a nightly full sweep.

## Branches and deploy

- Work on a short branch from `dev` and open a PR to `dev`. The offline library and optional static viewer have no production service.
- `main` is the protected release branch. It changes only through an approved release PR; never push to it directly.
- Who approves what: `~/.openclaw/workspace/docs/branch-and-deploy-model.md`.

## Structure

- `studio/`: C++ worker, Python CLI, four-view helper (`views.py`) and preset data. `benchmarks/espresso/`: example, two renders, timings, sequence and viewer sources. Keep generated GLB, binaries and HTML out of git.
- `examples/berry-pop/`: geometry exporter, scene and PNG writer.
- `benchmarks/speed/`: matched CPU comparisons against the previous revision.
- `benchmarks/atelier/`: C++ product scenes, paired CPU measurements and motion controls built against the public headers.
- `include/prisma/`: header-only library; keep scene assets and JS out of this directory.
- `tests/`: tests.

## Conventions

- Follow the patterns in neighboring code before adding new ones; a new dependency needs a stated reason.
- Prisma is Apache 2.0. Do not copy GPL code. Record third-party code and assets, with author and license, in `THIRD_PARTY.md`.
- Never commit secrets. Configuration comes from environment variables.
- This file never relaxes the fleet's safety rules (production, customer data, secrets, ads); those still apply.

## Done means

- The relevant commands above pass, user-visible changes were checked in rendered output, and this file still matches the repo.
- How to start the app and check its main flows: `.claude/skills/verify/SKILL.md`.
- Commits carry a `Verification:` trailer saying how the change was checked (`~/.openclaw/skills/agent-core/references/VERIFICATION.md` §5).
