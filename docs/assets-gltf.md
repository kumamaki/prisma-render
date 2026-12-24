# Assets Pipeline: glTF 2.0 / GLB, OBJ + MTL, and Binary Scene Wire (`assets-gltf`)

Wave 1 pillar providing generic asset import, incremental binary Python <-> C++ transport, and
round-trip glTF 2.0 GLB export without modifying any frozen Wave 0 contracts.

## Components

- `studio/gltf_import.py` (Python 3.9+ stdlib only):
  - Loads `.glb` (JSON + BIN chunks) and `.gltf` (external `.bin` and base64 `data:` URIs).
  - Full accessor decoding: `BYTE`, `UNSIGNED_BYTE`, `SHORT`, `UNSIGNED_SHORT`, `UNSIGNED_INT`,
    `FLOAT`; `SCALAR`, `VEC2`, `VEC3`, `VEC4`, `MAT2`, `MAT3`, `MAT4`; `normalized`, `byteStride`,
    and `sparse` accessors.
  - Triangulates `TRIANGLES`, `TRIANGLE_STRIP`, and `TRIANGLE_FAN`.
  - Extracts `POSITION`, `NORMAL` (auto-generates smooth or flat normals if missing),
    `TEXCOORD_n` sets, `TANGENT` (`vec4` with handedness), `JOINTS_0`/`WEIGHTS_0`, morph `targets`,
    node hierarchies (with cycle detection), `perspective`/`orthographic` cameras, `skins`
    (`inverseBindMatrices`, `joints`), and `animations` (`STEP`, `LINEAR`, `CUBICSPLINE`).
  - Decodes embedded/external PNG (stdlib `zlib` + filters 0..4, bit depths 8/16) and PPM
    (`P3`/`P6`), parses JPEG dimensions (`SOF0`/`SOF1`/`SOF2`) with raw encoded passthrough,
    sampler wrap/filter, and `KHR_texture_transform`.
  - Maps PBR materials to OpenPBR (`prisma::scene::Material`): `pbrMetallicRoughness`,
    `normalTexture` (`scale`), `emissiveFactor`, `alphaMode`/`alphaCutoff`, `doubleSided`,
    `KHR_materials_ior`, `KHR_materials_transmission`, `KHR_materials_volume`,
    `KHR_materials_clearcoat`, `KHR_materials_sheen`, `KHR_materials_anisotropy`,
    `KHR_materials_iridescence`, and `KHR_materials_emissive_strength`.
  - Hardened against malformed containers, out-of-range buffer/index accesses, cyclic node
    graphs, non-finite floats, disallowed URI schemes, and `../` path traversal.
- `studio/obj_import.py` (Python 3.9+ stdlib only):
  - Loads Wavefront `.obj` + `.mtl` (`v`, `vn`, `vt`, triangles and n-gons via fan, relative
    negative indices, `g`/`o`, `usemtl`, `mtllib`, `Kd`, `Ks`, `Ns`, `d`, `Tr`, `Ni`, `Pr`, `Pm`,
    `map_Kd`) into the same `SceneIR` and `PRMW` v1 binary wire stream.
- `studio/gltf_export_ir.py` (Python 3.9+ stdlib only):
  - Exports `SceneIR` back to valid glTF 2.0 `.glb` preserving shared meshes/instances,
    OpenPBR materials + `KHR_materials_*` extensions, embedded textures, cameras, skeletons,
    and animations (`STEP`, `LINEAR`, `CUBICSPLINE`).
- `include/prisma/wire_scene.hpp` (standalone header-only C++20, namespace `prisma::wire`):
  - Zero external dependencies; compiles with `-std=c++20 -O3 -ffp-contract=off -Wall -Wextra -Wpedantic`.
  - Uses existing `PRMW` v1 opcodes from frozen `include/prisma/wire.hpp` and `studio/wire.py`
    (sub-tagged `PWS1` in `Hello`, `GMET`/`GSKN`/`GMRP` in `GeometryCurves`, `MAT1` in
    `MaterialBatch`, `SKL1`/`INS1`/`ANM1` in `InstanceBatch`, `CAM1` in `CameraState`, `LGT1` in
    `LightBatch`).
  - Validates frame magic/version/CRC-32, bounds, string/element limits, finite matrices,
    and `Scene::validate()`.

## GLB round trips

Use `studio/gltf_export_ir.py` to convert an existing glTF scene. For an editable
Studio model and separate Photoreal settings, see [portable Studio assets](portable-assets.md).

- Each texture slot keeps its UV set and any `KHR_texture_transform` coordinate override.
  Splitting vertices for flat normals also splits the UV streams. The occlusion slot
  retains its linear map and strength, including zero.
- Point, spot and directional lights in the active scene keep their shared definitions
  and local transform chains. For an animated light or ancestor, the importer warns
  and exports the static pose. Check `warnings` in the command's JSON output.
- Unknown required extensions stop conversion. Unknown optional extensions produce
  a warning. Required declarations survive for extensions emitted by the exporter.
  Material extensions cover the fields mapped by the importer.
- PRMW v1 still transmits the first UV set. The additional UV channels, occlusion
  binding and glTF light hierarchy are specific to GLB interchange.

## CLI Usage

```sh
python3 studio/gltf_import.py scene.glb --wire scene.prmw --summary summary.json
python3 studio/obj_import.py model.obj --wire model.prmw --summary summary.json
python3 studio/gltf_export_ir.py input.gltf roundtrip.glb
```

## Verification

```sh
make check-assets
```

Runs standalone compilation of `include/prisma/wire_scene.hpp`, end-to-end
`Python import -> PRMW v1 wire -> C++ wire_scene.hpp -> prisma::scene::Scene` checks across 11
official Khronos glTF Sample Assets (see `tests/fixtures/gltf/SOURCES.md`), OBJ+MTL round-trip,
synthetic `TRIANGLE_STRIP`/`TRIANGLE_FAN`/`KHR_materials_sheen`/`KHR_materials_anisotropy`/
`KHR_texture_transform`/camera tests, structural GLB validation (plus official Khronos
`gltf-validator` when available), and negative security tests.
