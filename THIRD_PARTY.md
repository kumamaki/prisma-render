# Third-party material

Prisma's own source, documentation and renders are licensed under
[Apache 2.0](LICENSE). The files below are redistributed in this repository
under their own terms.

## Assets

| File | Author | License |
| :--- | :--- | :--- |
| [`benchmarks/espresso/photo/studio.hdr`](benchmarks/espresso/photo/studio.hdr), unmodified [Brown Photostudio 02](https://polyhaven.com/a/brown_photostudio_02) | Sergej Majboroda, Poly Haven | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |

The test models in [`tests/fixtures/gltf/`](tests/fixtures/gltf/SOURCES.md) are
unmodified copies from the
[Khronos glTF Sample Assets](https://github.com/KhronosGroup/glTF-Sample-Assets):

| Model | Author | License |
| :--- | :--- | :--- |
| Box, BoxAnimated, BoxTextured, RiggedSimple | © 2017 Cesium | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| EmissiveStrengthTest | Ed Mackey, © 2022 AGI | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| SimpleSparseAccessor | Marco Hutter, 2017 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| SimpleMorph | Marco Hutter, 2017 | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| InterpolationTest | Khronos, 2017 | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |
| CompareClearcoat, CompareIor, CompareIridescence | Eric Chadwick and DGG, 2024 | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) |

BoxTextured shows the Cesium logo and the Compare models show the glTF logo.
Those marks belong to Cesium and the Khronos Group. No license here covers them.

## Code

[`studio/vendor/stb_image.h`](studio/vendor/stb_image.h) is
[stb_image](https://github.com/nothings/stb) v2.34 by Sean Barrett and
contributors, commit `1da9ade1e66195252114f5da497f244704a6c58d`, under MIT or
public domain, as stated at its end. One change, marked `Prisma:` in the file: a
JPEG scan that ends early is completed with zeros instead of failing.

The display curves in [`studio/look.hpp`](studio/look.hpp) are C++ adaptations of:

| Source | Author | License |
| :--- | :--- | :--- |
| [Minimal AgX](https://iolite-engine.com/blog_posts/minimal_agx_implementation), a fit of Troy Sobotka's AgX | © 2024 Missing Deadlines (Benjamin Wrensch) | MIT, below |
| [Khronos PBR Neutral](https://github.com/KhronosGroup/ToneMapping) | The Khronos Group | [Apache 2.0](LICENSE) |

```text
MIT License

Copyright (c) 2024 Missing Deadlines (Benjamin Wrensch)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Optional tools, not included

Some examples and tests install packages such as Three.js, esbuild, `webgpu`,
Manifold and NumPy, or load a copy of Open Image Denoise or Embree that you
install yourself. They come from their own sources under their own licenses.
The core headers and Studio do not require them. The generated Berry POP and
Espresso viewers embed Three.js and keep its MIT license notice.

## Adding material

List every new third-party file here with its source, author and license, in
the same pull request. Do not copy GPL code into Prisma.
