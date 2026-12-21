# Official Khronos glTF Sample Assets Fixtures

All files in this directory were fetched unmodified from the official repository:
`https://github.com/KhronosGroup/glTF-Sample-Assets` (`main` branch).

They provide compact (< 700 KB total), deterministic offline test coverage for static geometry,
embedded textures, PBR `KHR_materials_*` extensions, animation interpolation modes, skeletal
skinning, morph targets, sparse accessors, and external `.bin` buffers.

| File | Source path | Bytes | SHA-256 | Profile covered |
| --- | --- | ---: | --- | --- |
| `Box.glb` | `Models/Box/glTF-Binary/Box.glb` | 1664 | `ed52f7192b8311d700ac0ce80644e3852cd01537e4d62241b9acba023da3d54e` | Static mesh + hierarchy |
| `BoxTextured.glb` | `Models/BoxTextured/glTF-Binary/BoxTextured.glb` | 5956 | `b510eca2e2ef33f62f9ed57d6e7ce2d10ebb2bdebc4a8e59d347719ba81abdf4` | Static mesh + UVs + embedded PNG texture |
| `BoxAnimated.glb` | `Models/BoxAnimated/glTF-Binary/BoxAnimated.glb` | 11944 | `ad0d18d9a21df0d7c2bd3890e60ce69d60d39a55d9b82bacea7e77ac9e583839` | Animated hierarchy (`LINEAR` T/R) |
| `InterpolationTest.glb` | `Models/InterpolationTest/glTF-Binary/InterpolationTest.glb` | 7952 | `a86eb331b4a083715e75fe19a1f747eac5692d5b9ff120f1eaa457c23ba72bca` | `STEP`, `LINEAR`, `CUBICSPLINE` T/R/S + instancing (10 instances / 2 geometries) |
| `RiggedSimple.glb` | `Models/RiggedSimple/glTF-Binary/RiggedSimple.glb` | 15104 | `3a79dabb67bb0cd598a18d08b954d9d357c27c30672f82ef5d3f4e7fe6ca3401` | Skeletal skinning (`JOINTS_0`, `WEIGHTS_0`, `inverseBindMatrices`) + animation |
| `CompareClearcoat.glb` | `Models/CompareClearcoat/glTF-Binary/CompareClearcoat.glb` | 193920 | `9dc6879f797c7dd9dd1322dc6a392ff66952855f329ac5239b9c58a68f804a88` | PBR + `KHR_materials_clearcoat`, `KHR_materials_ior` |
| `CompareIor.glb` | `Models/CompareIor/glTF-Binary/CompareIor.glb` | 213104 | `3588b4b522d2a756809b337353c017a412b9e38793b60355fdc6eb162b360019` | PBR + `KHR_materials_ior`, `KHR_materials_transmission`, `KHR_materials_volume` |
| `CompareIridescence.glb` | `Models/CompareIridescence/glTF-Binary/CompareIridescence.glb` | 214756 | `abda6e8bcb13ad04534c90bc4ce9b21e80f2d8b74ac4d911800269f0009ff073` | PBR + `KHR_materials_iridescence` |
| `EmissiveStrengthTest.glb` | `Models/EmissiveStrengthTest/glTF-Binary/EmissiveStrengthTest.glb` | 10668 | `074898ec4c3636230faffe0cacac7403c3f6135db61f943da28ffaa88ca2a39f` | PBR + `KHR_materials_emissive_strength` |
| `SimpleMorph.gltf` | `Models/SimpleMorph/glTF/SimpleMorph.gltf` | 2737 | `99ec94e30b326077edb3958f5d2b68b4d8ad181529da86f5adf883065e68a2d2` | Morph targets + weight animation + external `.bin` |
| `SimpleMorph_geometry.bin` | `Models/SimpleMorph/glTF/SimpleMorph_geometry.bin` | 116 | `44e308fa30e6864c143c44d43bcf0dd3a48c0e21b8abd33344cf4949166c12ea` | Companion buffer for `SimpleMorph.gltf` |
| `SimpleMorph_animation.bin` | `Models/SimpleMorph/glTF/SimpleMorph_animation.bin` | 60 | `bba8e6c8579b04fca092057a83266582a2f22fbe390d16f0eb92b577c60f9776` | Companion buffer for `SimpleMorph.gltf` |
| `SimpleSparseAccessor.gltf` | `Models/SimpleSparseAccessor/glTF/SimpleSparseAccessor.gltf` | 1756 | `852cea1ab8665caca6bee912422ed246feb42819c9905ba17a542937e058825a` | Sparse accessor + external `.bin` |
| `SimpleSparseAccessor.bin` | `Models/SimpleSparseAccessor/glTF/SimpleSparseAccessor.bin` | 284 | `8b01fde2d485b480626115ff804f972edb4ef87f23d2600054bcc859cee38f92` | Companion buffer for `SimpleSparseAccessor.gltf` |

Licenses remain as declared in each upstream asset's `asset.copyright` field (CC0 / CC-BY 4.0) and the Khronos glTF Sample Assets repository.
