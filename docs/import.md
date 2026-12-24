# Render a whole scene from Blender

Prisma renders glTF, GLB and OBJ files as they are: textures, instances,
lights and the camera included. No conversion step, no size budget.

```sh
make build/studio
./prisma render room.glb --out out/room.png --width 1440
```

In Blender use **File > Export > glTF 2.0**. Turn on *Cameras* and *Punctual
Lights* under *Include* if you want them, and *GPU Instances* under *Scene
Graph* when objects are repeated many times. Leave *Compression* off and
images as *Automatic* (PNG and JPEG).

Without a `--photo` file the scene gets Photoreal, 64 samples per pixel (spp),
a clear sky and a sun. A sun in the file sets where that sky's light comes
from. Without a camera in the file, Prisma frames the whole model.

## Sun, sky and haze

Put the light in a [photo file](photoreal.md):

```json
{
  "sky": {"azimuth": 72, "elevation": 52},
  "haze": {"density": 0.02},
  "blue_noise": true,
  "tonemap": "agx",
  "ev": 1
}
```

| Key | Meaning |
| --- | --- |
| `sky` | `true` or an object. A physical clear sky and its sun, instead of `hdri`. |
| `sky.azimuth`, `sky.elevation` | Where the sun is, in degrees. Azimuth runs from +Z towards +X. A low sun turns orange by itself. |
| `sky.sun`, `sky.gain` | Strength of the sun alone, and of sun and sky together. Default 1. |
| `sky.size` | Width of the sun in degrees. Larger gives softer shadows. |
| `sky.haze` | Dust high in the air, 0 to 20. Whitens the horizon. |
| `haze.density` | Dust between the walls: extinction per metre. 0.02 shows light shafts in a 30 m passage. |
| `haze.forward` | −0.95 to 0.95. Higher glows around the sun. Default 0.4. |
| `haze.color` | Share of light that dust scatters instead of absorbing, per channel. |

`haze` fills the bounds of the scene plus a margin, so an open landscape has
clear air beyond its last object. It works with any lighting, also in scenes
made in Studio, and can double the time per sample.

## Change it without touching the file

A document can import a model and edit it by name. The path is relative to the
document.

```json
{
  "version": 1,
  "import": "room.glb",
  "materials": {"Bricks": {"color": [0.6, 0.3, 0.2], "metal": 0, "rough": 0.9}},
  "parts": {"plinth": {"shape": "box", "size": [400, 40, 400], "material": "Bricks"}},
  "camera": {"eye": [0, 1700, 6000], "target": [0, 1500, 0], "fov": 45}
}
```

`materials` replaces a material of the file or adds one. `parts` adds Studio
parts next to the model. One unit of the file is 1000 mm. `./prisma inspect
room.glb` lists names, bounds and `notes` in JSON.

The [editor](studio-editor.md) opens the same files, moves their parts and
renders them with textures.

## Large scenes

An object used many times is stored once. Beyond a million triangles, when
copies would dominate, Prisma keeps one ray index per shape and one for their
placement. Smaller scenes keep the previous single index and the same pixels.

What a scene costs is memory for its distinct triangles and textures. If the
system runs out, the error says so.

| Scene | Triangles drawn / stored | Load | Memory |
| --- | ---: | ---: | ---: |
| Passage, no instances | 838 thousand / 838 thousand | 2.1 to 2.6 s | 588 MB |
| Passage with plants, chains and planks | 29 million / 945 thousand | 0.9 to 2 s | about 800 MB |

Measured on 21 December 2026 with 4 CPU cores at small sizes. The second one
took about 10 minutes at 1440 × 1440, 48 spp and 8 bounces, with haze and Intel
Open Image Denoise, and peaked at 2 GB.

## What is drawn and what is not

Drawn: triangles, strips and fans; base colour, metal, roughness, normal and
emission maps; vertex colours; alpha mask and blend; texture transforms;
transmission, IOR, clearcoat and anisotropy factors; skins and morph targets in
their default pose; sun, point and spot lights; `EXT_mesh_gpu_instancing`; PNG
and JPEG images.

Left out, with a line in `notes`: Draco and meshopt compression, WebP and KTX2
images, points and lines, and animation. One damaged mesh or image does not
stop the rest. `./prisma export` writes Studio parts only, so it does not copy
an imported model into a new file.

Imported scenes render on the CPU. `--device auto` picks it for them.

`make check-scenes` verifies colours, transforms, instances, damaged files,
sun direction, light conservation in haze and its extinction.
