#pragma once
#include "optics.hpp"
#include "radiance.hpp"

namespace prisma::photo {
// Per-dimension digital shifts on base-2 matrices. One coordinate per
// light selector, area coordinate, environment selector and scattering choice.
struct PathSamples {
  uint32_t pixel, block;
  int row, depth;
  // Camera jitter and pupil coordinates use Samples dimensions 0..3.
  // Eight direction numbers stratify each 256-sample block across the ten path
  // dimensions; higher sample counts scramble each subsequent 256-sample block.
  PathSamples(const Samples &s, int bounce)
      : pixel(s.pixel), block(uint32_t(s.step) >> 8), row(s.step & 255), depth(bounce) {
    if (s.step < 0 || depth < 0 || depth > 32)
      throw std::out_of_range("outside Photoreal sample table");
    // Independently permute the rows at later bounces or higher 256-sample blocks.
    // These triangular operations preserve power-of-two stratification within each pixel.
    if (depth || block) {
      const uint32_t key = hash32(pixel + uint32_t(depth) + block * 0x9e3779b9u);
      row ^= (row >> 1) & key;
      row ^= (row >> 2) & (key >> 8);
      row ^= (row >> 4) & (key >> 16);
      row ^= key >> 24;
    }
  }
  struct Table {
    uint32_t data[256][10] = {};
    constexpr Table() {
      // Sobol recurrence: degree, interior polynomial bits, initial numerators.
      // Coordinate zero uses bit reversal.
      const int seeds[10][8] = {{0},
                                {1, 0, 1},
                                {2, 1, 1, 3},
                                {3, 1, 1, 3, 1},
                                {3, 2, 1, 1, 1},
                                {4, 1, 1, 1, 3, 3},
                                {4, 4, 1, 3, 5, 13},
                                {5, 2, 1, 1, 5, 5, 17},
                                {5, 4, 1, 1, 5, 5, 5},
                                {5, 7, 1, 1, 7, 11, 19}};
      for (int i = 0; i < 10; i++) {
        uint32_t v[8] = {};
        auto a = seeds[i];
        int deg = a[0];
        for (int k = 0; k < 8; ++k) {
          if (!deg || k < deg)
            v[k] = uint32_t(!deg ? 1 : a[2 + k]) << (31 - k);
          else {
            v[k] = v[k - deg] ^ (v[k - deg] >> deg);
            for (int j = 1; j < deg; j++)
              if (a[1] & (1 << (deg - j - 1)))
                v[k] ^= v[k - j];
          }
          for (int j = 0; j < 256; j++)
            if (j & (1 << k))
              data[j][i] ^= v[k];
        }
      }
    }
  };
  float at(int i) const {
    if (i < 4 || i >= 14)
      throw std::out_of_range("invalid path dimension");
    static constexpr Table t;
    uint32_t h = hash32(pixel + 0x9e3779b9u * uint32_t(i + depth * 10) ^ (block * 0x85ebca6bu));
    uint32_t q = t.data[row][i - 4];
    // Pixel-scrambled, prefix-preserving perturbations.
    q ^= (q >> 1) & h;
    q ^= (q >> 2) & (h * 0x9e3779b9u);
    q ^= (q >> 4) & (h * 0x85ebca6bu);
    q ^= (q >> 8) & (h * 0xc2b2ae35u);
    return u01(q ^ hash32(h));
  }
};

// Local coordinates: z = normal. The sampling density is the complete
// diffuse / visible-GGX mixture, including for next-event estimation.
struct Scatter {
  V value; // BSDF times incident cosine
  float pdf;
};
struct BSDF {
  V n, t, b, albedo, f0, wo;
  float ax, ay, spec, skin, chalk;
  V diffuse(V wi) const;
  BSDF(V normal, V tangent, V view, V base, float metal, float rough, float anisotropy, float coat,
       float mineralChalk = 0.f) {
    n = normal;
    t = unit(tangent - n * dot(tangent, n));
    if (dot(t, t) < .99f)
      t = perp(n);
    b = cross(n, t);
    wo = local(view);
    float aspect = sqrtf(1 - .9f * anisotropy);
    float alpha = max(.001f, sq(mix(rough, min(rough, .105f), coat)));
    ax = alpha / aspect;
    ay = alpha * aspect;
    skin = .04f + .025f * coat;
    chalk = sat(mineralChalk);
    f0 = mix(V(skin), base, metal);
    albedo = base * (1 - metal);
    spec = metal == 1 ? 1.f : std::clamp(luma(fresnel(wo.z)) / (.01f + luma(albedo)), .12f, .9f);
  }
  V local(V v) const { return {dot(v, t), dot(v, b), dot(v, n)}; }
  V world(V v) const { return t * v.x + b * v.y + n * v.z; }
  V fresnel(float c) const { return f0 + (V(1) - f0) * p5(1 - sat(c)); }
  float smith(V d) const { return 2 * d.z / (d.z + sqrtf(sq(ax * d.x) + sq(ay * d.y) + sq(d.z))); }
  Scatter eval(V direction) const {
    V wi = local(direction);
    if (wi.z <= 0 || wo.z <= 0)
      return {};
    V h = unit(wi + wo);
    float D = 1 / (pi * ax * ay * sq(sq(h.x / ax) + sq(h.y / ay) + sq(h.z)));
    float p = D * smith(wo) / max(4 * wo.z, 1e-8f);
    V F = fresnel(dot(wo, h));
    return {F * (p * smith(wi)) + diffuse(wi) * (wi.z / pi), spec * p + (1 - spec) * wi.z / pi};
  }
  V sample(float choice, float u, float v) const {
    float r = sqrtf(u), x = r * cosf(tau * v), y = r * sinf(tau * v);
    if (choice >= spec)
      return world({x, y, sqrtf(max(0.f, 1 - u))});
    // Stretch the view, sample its projected visible hemisphere and undo the stretch.
    V view = unit({ax * wo.x, ay * wo.y, wo.z});
    V a = view.z < .999999f ? unit(V(-view.y, view.x, 0)) : V(1, 0, 0);
    V c = cross(view, a);
    y = mix(sqrtf(max(0.f, 1 - x * x)), y, .5f * (1 + view.z));
    V h = a * x + c * y + view * sqrtf(max(0.f, 1 - x * x - y * y));
    return world(reflect(-wo, unit({ax * h.x, ay * h.y, max(0.f, h.z)})));
  }
};
// Directional and cosine-averaged dielectric layer reflectance. Components
// are the coefficients of the constant and Schlick edge terms. The two
// sides of the base lobe cross the interface separately. Normalize the
// diffuse term by the average transmitted fraction so a white dielectric
// stays white in a uniform environment (reciprocal, energy-preserving
// layer). Approximate anisotropic masking with equal-area roughness.
struct LayerEnergy {
  // Integrate the same Smith and visible-normal functions as eval().
  // One immutable 33 x 33 table for all materials and all worker threads.
  static constexpr int N = 32;
  V table[N + 1][N + 1]{}, average[N + 1]{};
  LayerEnergy() {
    for (int y = 0; y <= N; ++y) {
      for (int x = 0; x <= N; ++x) {
        float z = max(.0001f, float(x) / N);
        V view{sqrtf(1 - z * z), 0, z};
        BSDF b({0, 0, 1}, {1, 0, 0}, view, 1, 1, float(y) / N, 0, 0);
        V term;
        for (int i = 0; i < 256; i++) {
          V d = b.sample(0, (i + .5f) / 256, fract(.618033989f * i));
          if (d.z <= 0)
            continue;
          float g = b.smith(d);
          term += V(g, g * p5(1 - sat(dot(view, unit(d + view)))), 0);
        }
        table[y][x] = term / 256;
        average[y] += table[y][x] * (z * (x == N ? 1 : 2) / N);
      }
    }
  }
  static float at(V e, float f0) { return f0 * e.x + (1 - f0) * e.y; }
};
inline V BSDF::diffuse(V wi) const {
  if (spec == 1)
    return {};
  static const LayerEnergy lut;
  float v = LayerEnergy::N * sat(sqrtf(sqrtf(ax * ay)));
  int y = min(int(v), LayerEnergy::N - 1);
  auto rho = [&](float c) {
    float u = LayerEnergy::N * sat(c);
    int x = min(int(u), LayerEnergy::N - 1);
    auto row = [&](int k) { return mix(lut.table[k][x], lut.table[k][x + 1], u - x); };
    return LayerEnergy::at(mix(row(y), row(y + 1), v - y), skin);
  };
  float r = LayerEnergy::at(mix(lut.average[y], lut.average[y + 1], v - y), skin);
  V base = albedo * ((1 - rho(wi.z)) * (1 - rho(wo.z))) / (1 - r);
  if (chalk > 0) {
    // Reciprocal Oren-Nayar rough mineral diffuse: broadens light wrap across
    // cast concrete and softens harsh Lambertian terminators without breaking energy.
    float sigma2 = sq(chalk * .78f);
    float A = 1.f - .5f * (sigma2 / (sigma2 + .33f));
    float B = .45f * (sigma2 / (sigma2 + .09f));
    float sinI = sqrtf(max(0.f, 1.f - sq(wi.z)));
    float sinO = sqrtf(max(0.f, 1.f - sq(wo.z)));
    float cosPhi = 0.f;
    if (sinI > 1e-4f && sinO > 1e-4f)
      cosPhi = max(0.f, (wi.x * wo.x + wi.y * wo.y) / (sinI * sinO));
    float sinAlpha = max(sinI, sinO);
    float tanBeta = min(sinI, sinO) / max(max(wi.z, wo.z), 1e-3f);
    float oren = min(1.06f, A + B * cosPhi * sinAlpha * tanBeta);
    base *= oren;
  }
  return base;
}
inline float powerWeight(float p, float q) { return sq(p) / (sq(p) + sq(q) + 1e-30f); }
// Display transform only. Leave linear EXR samples in scene space.
inline unsigned char film(float x) {
  x = max(0.f, x);
  float a = sat((x * (2.51f * x + .03f)) / (x * (2.43f * x + .59f) + .14f));
  float srgb = a < .0031308f ? 12.92f * a : 1.055f * powf(a, 1 / 2.4f) - .055f;
  return static_cast<unsigned char>(255 * srgb + .5f);
}
} // namespace prisma::photo
