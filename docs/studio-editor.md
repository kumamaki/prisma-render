# Studio editor

An interactive scene editor on top of the native Studio renderer. One local
Python server keeps a single persistent `build/studio` worker alive and drives
it over the same stdin protocol `studio/cli.py` uses, so every transform,
material, time and undo step refits or reuses the worker's BVH instead of
starting a new process. The browser draws the scene with WebGPU when an adapter
exists and falls back to WebGL2 plus live frames from the worker.

## Run

```sh
make build/studio
python3 editor/server.py --port 8765      # or --port 0 for a free port
# LISTENING http://127.0.0.1:8765
```

- The server binds `127.0.0.1` only. `--host` accepts `127.0.0.1` or
  `localhost`; anything else (for example `0.0.0.0`) exits with status 2 before
  binding. Requests with a foreign `Host` header get 403.
- `--port 0` picks a free port and prints `LISTENING http://127.0.0.1:<port>`,
  then `WORKER pid=<pid>`.
- SIGINT or SIGTERM closes the listener, closes the worker's stdin, waits for
  it (kill after 3 s) and prints `STOPPED`. The worker also has
  `PR_SET_PDEATHSIG`, so it dies if the server is killed hard.
- `make check-editor` runs `tests/check_editor.py`, the end-to-end check below.

## Interface

- **Top bar:** scene selector and import, viewport mode (WebGPU PBR, Path
  Trace, Studio Fast), gizmo (Translate `W`, Rotate `E`, Scale `R`), Undo and
  Redo with their depth, Render Photoreal, and live telemetry: worker PID, last
  BVH action (`build`, `refit`, `reuse`), native and update milliseconds,
  triangles, parts and the active backend label.
- **Scene tree (left):** parts with their parent hierarchy and instances,
  search, visibility toggles and selection synced with the viewport.
- **Viewport (centre):** orbit (left drag), pan (right or middle drag, or
  Shift + drag), zoom (wheel or pinch), the Reset button, and `F` to
  frame the selection. Click picks an object. Axis handles drag along X, Y or Z with
  live transient updates; release commits one undo step.
- **Inspector (right):** exact numeric position, rotation and scale, and the
  OpenPBR material with presets. Each OpenPBR field is tagged `CPU` when the
  Studio renderer consumes it or `GPU` when only the WebGPU PBR view does.
- **Timeline (bottom):** play and pause, scrubber 0.0 to 4.0 s, keyframe ticks
  for the selection and a Key button that stores the current transform at the
  playhead.
- **Mobile (below 900 px):** the viewport stays on top, Scene and Inspector
  become tabs, controls are 44 px and inputs use 16 px text.

Shortcuts: `W` `E` `R` gizmo, `Ctrl+Z` undo, `Ctrl+Shift+Z` or `Ctrl+Y` redo,
`Space` play or pause, `Esc` clears the selection and closes the compare
viewer. In the scene tree, arrow keys move and expand, `Enter` selects.

Deep links for review: `?select=<part>&tab=inspector&gizmo=rotate&mode=fast&render=photoreal`.

## Viewport backends

| Mode | When | What draws |
| --- | --- | --- |
| WebGPU PBR | `navigator.gpu` gives an adapter | `runtime/webgpu/pbr_raster.wgsl` with an `r32uint` instance-id target used for picking |
| Path Trace | same | `runtime/webgpu/pathtrace.wgsl` (`trace_main`, `tonemap_main`) accumulating while the camera is still |
| Studio Fast | always | WebGL2 interactive raster while moving, then a progressive frame from the live worker (`/api/render/preview`, 1 then 4 spp) |

The scene buffers come from `runtime/webgpu/scene_pack.mjs`; the page's import
map points its `node:zlib` import at `editor/src/zlib-shim.js` so the shared
module loads unchanged in the browser. The backend label in the top bar is the
real adapter description, or `WebGL2 + Studio CPU` on the fallback. When WebGPU
is missing the two GPU modes are disabled with the reason in their tooltip.

## Scenes

- `examples/studio/dial.json` loads by default; `benchmarks/espresso/espresso.json`
  is in the selector.
- `.glb`, `.gltf` and `.obj` files under the repository (for example
  `tests/fixtures/gltf/*`) load through `studio/gltf_import.py` and
  `studio/obj_import.py`, or upload from the browser. Imported meshes keep
  their node names and materials and become `indexed` Studio shapes. Models are
  scaled uniformly so they fit the Studio volume: 1 unit = 1000 mm unless the
  model radius would exceed 900 mm, in which case it is scaled to 900 mm. The
  factor is reported in `state.scene.import.mm_per_unit`.
- Paths are repository relative. Absolute paths, `..` segments and other
  extensions answer 400; missing files 404. A failed load leaves the previous
  scene in the worker.

## OpenPBR mapping

| OpenPBR field | Studio CPU | WebGPU PBR |
| --- | --- | --- |
| `base_color` | `color` | yes |
| `metalness` | `metal` | yes |
| `specular_roughness` | `rough` | yes |
| `specular_ior` | `ior` (glass only) | yes |
| `transmission_weight` | glass when > 0 (needs zero metal, roughness, coat) | yes |
| `coat_weight` | `coat` | yes |
| `specular_anisotropy` | `anisotropy` | yes |
| `coat_roughness`, `sheen_weight`, `thin_film_weight`, `thin_film_thickness_nm`, `subsurface_weight`, `emission_luminance` | stored in the editor only | yes |

Edits answer with `cpu_applied` and `gpu_only` so the inspector can tag each
change. Values outside their range answer 400 and nothing changes.

## API

All bodies are JSON (`Content-Type: application/json`, 48 MiB max, finite
numbers only). Every mutating reply carries `worker_pid`, `bvh`, `time`,
`undo`, `redo` and the cumulative `counts` of build, refit and reuse.

| Method and path | Body | Result |
| --- | --- | --- |
| `GET /api/state` | | scene, worker, bvh telemetry, parts, objects with AABBs, materials, presets, camera, time, undo and redo |
| `GET /api/mesh?keys=a,b` | | world-space meshes for the viewport |
| `POST /api/scene/load` | `{path}` | loads a repository scene into the same worker |
| `POST /api/scene/upload` | `{filename, data_base64}` | loads an uploaded `.glb`, `.gltf` or `.obj` into the same worker |
| `POST /api/pick` | `{u, v, camera, instance_id?}` | ray against worker AABBs then triangles; `mrt_agrees` compares with the GPU id buffer |
| `POST /api/edit` | `{target: "part", name, transform: {pos, rot, scale}, transient?}` | atomic transform; `transient` updates the worker without an undo step (gizmo drag) |
| `POST /api/edit` | `{target: "material", name, openpbr: {...}}` or `{..., preset}` | atomic material edit |
| `POST /api/edit` | `{target: "keyframe", name, time}` | stores the part's transform at `time` |
| `POST /api/time` | `{time}` | evaluates motion at 0.0 to 4.0 s |
| `POST /api/undo`, `POST /api/redo` | | restores the exact previous values; 409 when the stack is empty |
| `POST /api/render/preview` | `{width, spp, camera}` | Studio Fast frame, PNG base64 |
| `POST /api/render/photoreal` | `{width, spp, camera}` | Photoreal frame from the same worker with `examples/studio/tabletop.json` photo settings: `png_base64`, `render_ms`, `worker_pid`, `bvh`, `scene_rebuilt` |

Each edit is applied to a copy, pushed to the worker and only committed when
the worker answers `ok`; on any error the previous scene is pushed back and the
reply is 400.

## Check

`tests/check_editor.py` (stdlib only) refuses `--host 0.0.0.0`, starts the
server on `127.0.0.1:0` and drives dial.json end to end: state, static and
runtime assets, pick, transform edits with the same worker PID and refit,
transient drags, OpenPBR edits with reuse, rollback of an invalid edit, time,
exact undo and redo, keyframes, Photoreal and preview PNGs from the same
worker without a rebuild, `tests/fixtures/gltf/Box.glb` import and edit, `..`
and absolute path rejection, espresso time refit, and SIGTERM and SIGINT
shutdown with the worker reaped.

## Limits

- The Studio CPU renderer has no sheen, thin film, subsurface, emission or
  coat roughness; those fields only change the WebGPU PBR view.
- Imported meshes are limited by the worker to 98304 vertices and 32768 faces
  per part.
- Undo does not move the playhead; keyframe edits are undoable.
- One editor session per server: all tabs share the same worker and history.
