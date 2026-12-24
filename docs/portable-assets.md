# Portable Studio assets

Use `./prisma export` for an editable model with basic materials. To include
[Photoreal](photoreal.md) surfaces, pass the settings explicitly to one of the
tools below. They use the existing Studio worker. For conversion of an existing
glTF scene, see [GLB round trips](assets-gltf.md#glb-round-trips).

## Try the Espresso model

Run from the repository root with Python 3.10+ and a C++20 compiler. Paths in the
original photo settings resolve from the current working directory. Choose fresh
output paths and use trusted inputs.

```sh
make build/studio
work=$(mktemp -d)
python3 benchmarks/espresso/photo/takes.py "$work/shots" --prepare-only
scene="$work/shots/studio.json"
photo="$work/shots/studio-photo.json"

python3 studio/export_photo.py "$scene" --photo "$photo" --out "$work/model.glb"
./prisma import "$work/model.glb" --out "$work/recovered.json"

python3 studio/package_photo.py "$scene" --photo "$photo" --out "$work/kit"
```

The single GLB contains meshes, animation, embedded PNG textures and Studio's
editable model recipe. Use `--time` in seconds to select a pose. Studio import
recovers the model and pose. Keep the settings for further procedural edits.

The kit adds `scene.json`, `photo.json`, the referenced HDR and PPM files, and a
reference PNG. It copies the scene verbatim. Review its contents and asset rights
before redistribution. Move the kit and replay it from its new working directory.

```sh
prisma="$PWD/prisma"
(cd "$work/kit" && "$prisma" render scene.json --photo photo.json \
    --width 512 --spp 16 --out replay.png)
```

## What travels with the model

- Plain planar color maps keep their source pixels and repeating local coordinates.
  Procedural finishes use the worker's material evaluator. Each material has a
  texture atlas with one padded patch per triangle. Base color uses sRGB. Roughness
  and metallic multipliers use the green and blue channels of a linear texture.
  Normals use tangent space. Height maps move existing vertices without subdivision.
- The model can be relit. The HDR environment, rectangular lights, floor, exposure
  and lens settings travel separately in the kit. An ordinary GLB viewer supplies
  its own lighting. Other renderers can produce different reflections and focus.
- The default `--tile 10` allocates ten pixels per edge including padding. The range
  is 6 to 64. Doubling the value roughly quadruples atlas area. Atlas sides are
  limited to 4096 pixels and the GLB to 96 MiB. Large triangles can lose fine detail.
  Inspect seams under minification and highlights on brushed surfaces.

Run `make check-portable` for relocation, replay, relighting, material maps,
displacement and editable reimport. Use `make check-assets` for glTF round trips.
