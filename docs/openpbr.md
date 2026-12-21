# OpenPBR Physical Transport (`physical-transport`)

Header-only C++20 implementation of OpenPBR Surface closures and physical light
transport for Prisma Engine v2 (`include/prisma/openpbr.hpp` and
`include/prisma/openpbr_transport.hpp`). Both headers compile standalone with
`-std=c++20 -O3 -ffp-contract=off -Wall -Wextra -Wpedantic -pthread` and zero
external dependencies.

## Headers and Namespaces

- `include/prisma/openpbr.hpp` (`prisma::openpbr`):
  - `Params` and `Params::from_material(const prisma::scene::Material &)` bridge.
  - Exact unpolarized dielectric Fresnel (`fresnel_dielectric`), Schlick conductor
    Fresnel (`fresnel_schlick`), and Airy thin-film interference
    (`eval_thin_film`, strictly bounded in `[0, 1]` per RGB channel at sRGB
    dominant wavelengths 610/540/460 nm).
  - Anisotropic GGX microfacet helpers (`ggx_alpha`, `ggx_D`, `ggx_G1`,
    height-correlated reciprocal `ggx_G2`, Heitz 2018 VNDF sampling
    `ggx_sample_vndf`).
  - Precomputed 33x33 energy-conservation LUTs (`GgxEnergyLut` for
    Turquin/Kulla-Conty multiscattering and dielectric layer coupling;
    `SheenEnergyLut` for Charlie sheen albedo scaling).
  - Layered `BSDF` closure with `eval()`, `pdf()`, and `sample()`:
    1. **Sheen** (Charlie / Estevez & Kulla 2017) using uniform-hemisphere
       importance sampling and reciprocal energy-conserving base attenuation.
    2. **Clearcoat** as an independent dielectric GGX lobe (`coat_weight`,
       `coat_roughness`, `coat_ior`, `coat_color`) with symmetric Fresnel
       transmission attenuation and Beer-Lambert slab absorption. Does **not**
       narrow the base specular roughness.
    3. **Base** anisotropic GGX metal (with Kulla-Conty multiscattering),
       dielectric specular (with optional thin-film modulation), energy-conserving
       diffuse, and rough/delta dielectric transmission driven by the active
       interface IOR ratio.

- `include/prisma/openpbr_transport.hpp` (`prisma::openpbr`):
  - `SobolSampler`: deterministic hash/Owen-scrambled base-2 Sobol sequence
    keyed by `(seed, pixel_index, sample_index, bounce, dim)` with no
    256-sample cap and bit-identical output across any thread count.
  - `MediumEntry` and fixed-capacity `MediumStack` (priority-based nested
    dielectrics, Schmidt & Budge / Cycles / PBRT style) with Beer-Lambert RGB
    absorption, suppressing lower-priority internal exit boundaries.
  - Henyey-Greenstein phase function (`hg_phase`, `sample_hg`) for homogeneous
    volume scattering and random-walk subsurface scattering.
  - `compute_sss_coefficients` and `random_walk_sss` for color- and
    radius-dependent subsurface transmission inside closed geometry.
  - `render_film`: multi-threaded row-parallel integration writing directly into
    `prisma::aov::Film`, strictly honoring `FilmConfig::max_sample_luminance`
    (`<= 0.f` preserves true unclamped linear HDR; `> 0.f` applies explicit
    peak-channel clamping preserving chromaticity).
  - `trace_path`: generic OpenPBR path tracer combining `BSDF`, `MediumStack`,
    homogeneous volumes, and unclamped HDR emission.

## Legacy Compatibility

`include/prisma/render.hpp`, `include/prisma/mesh.hpp`, all frozen Wave 0
contracts, and `studio/*` are untouched, preserving historical hashes for Fast,
Photoreal, Espresso, Knot, and Atelier.

## Verification

```sh
make check-openpbr
```

Runs standalone `-Werror` header-only syntax checks on both headers and
executes `build/test-openpbr` covering:

- White furnace energy conservation (`max_err < 0.02`) for opaque dielectric,
  rough metal, clearcoat over diffuse, clearcoat over metal, sheen, and
  thin-film.
- Clearcoat layer independence (broad base preserved under sharp coat).
- Helmholtz reciprocity (`f(wi, wo) == f(wo, wi)`), Monte Carlo PDF integral
  (`~1.0`), and `prisma::scene::Material` bridging.
- Thin-film chromatic shift vs thickness and grazing angle.
- Nested dielectrics (`air -> glass -> liquid -> air bubble`) and Beer-Lambert
  absorption.
- Backlit SSS slab transmission vs `subsurface_radius` and color.
- Unclamped HDR radiance (`250.0` preserved when `max_sample_luminance = 0.f`,
  clamped to `10.0` when `max_sample_luminance = 10.f`) and bit-identical
  `1` vs `4` worker determinism in `prisma::aov::Film`.
