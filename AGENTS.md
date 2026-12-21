# AGENTS.md — prisma-render

Facts and rules for coding agents (Codex, Claude Code, the OpenClaw fleet) working in this repository.
Keep it short and true. When a task changes a command, folder or rule below, update this file in the same PR.

## Project

- Prisma Engine: standalone offline C++20 renderer for product imagery.
- Repository: `Mdx2025/prisma-render`.

## Commands

- For interactive review links, use `make preview` after installing example dependencies. Serve only `build/preview/`. Reuse `viewer/camera.mjs` for smooth interaction; do not replace the viewer with stills.
- Run `make check` for the core. Use the README for Berry POP dependencies and `make demo`.
- Studio: `make check-studio` checks the worker and the JSON CLI. See `docs/studio.md` for optional CSG, `docs/compute.md` for Studio WebGPU and `benchmarks/espresso/README.md` for the offline proof. Use fresh output paths.
- Portrait: `make check-portrait` tests the opt-in C++ helpers and Mira example. See `docs/portrait.md` for CPU timings, fresh PNGs and first-hit diagnostics. Keep the reference and fitted landmarks in `examples/portrait/`, not in the library.
- Photoreal: run `make check-photo` for the opt-in CPU path tracer and `make check-studio` for Fast regressions. See `docs/photoreal.md` and `benchmarks/espresso/photo/` for the three shots and separate Cycles control.
- Product: `make check-product` for `prisma::product`, page-aware stills with a separate accent layer. Glass is `openpbr::Params`; materials and lights stay in the calling scene.
- Knot: `make check-knot` for CPU. Optional WebGPU for Knot and Atelier in `examples/compute/`: follow `docs/compute.md` to build the exporter and run `python3 tests/check_gpu.py`. Do not report software adapter timings as hardware speed.
- For optics and CLI edits, run `make check-atelier`. Use `python3 benchmarks/atelier/report.py` to read the archive, not to time a new render.
- On the MDX fleet host, builds, typechecks, lint and tests run through `test-remote run <slug> -- <command>`, never as bare commands.
- Size tests to the change (`~/.openclaw/workspace/docs/fast-tests-playbook.md` §0): add a test only for a real risk, open only the screens the change touches, and keep browser suites in CI selected by impact with a nightly full sweep.

## Branches and deploy

- Work on a short branch from `dev` and open a PR to `dev`. The offline library and optional static viewer have no production service.
- `main` is the protected release branch. It changes only through an approved release PR; never push to it directly.
- Who approves what: `~/.openclaw/workspace/docs/branch-and-deploy-model.md`.

## Structure

- `studio/`: C++ worker, Python CLI and preset data. `benchmarks/espresso/`: example, two renders, timings, sequence and viewer sources. Keep generated GLB, binaries and HTML out of git.
- `examples/berry-pop/`: geometry exporter, scene and PNG writer.
- `benchmarks/speed/`: matched CPU comparisons against the previous revision.
- `benchmarks/atelier/`: C++ product scenes, paired CPU measurements and motion controls built against the public headers.
- `include/prisma/`: header-only library; keep scene assets and JS out of this directory.
- `tests/`: tests.

## Conventions

- Follow the patterns in neighboring code before adding new ones; a new dependency needs a stated reason.
- Never commit secrets. Configuration comes from environment variables.
- This file never relaxes the fleet's safety rules (production, customer data, secrets, ads); those still apply.

## Done means

- The relevant commands above pass, user-visible changes were checked in rendered output, and this file still matches the repo.
- How to start the app and check its main flows: `.claude/skills/verify/SKILL.md`.
- Commits carry a `Verification:` trailer saying how the change was checked (`~/.openclaw/skills/agent-core/references/VERIFICATION.md` §5).
