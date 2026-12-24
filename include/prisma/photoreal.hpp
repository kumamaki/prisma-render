#pragma once
#include "optics.hpp"
#include "radiance.hpp"

namespace prisma::photo {
// Per-dimension digital shifts on base-2 matrices. One coordinate per
// light selector, area coordinate, environment selector and scattering choice.
struct PathSamples {
  uint32_t pixel, block;
  int row, depth;
  Samples source; // A copy: callers may pass a temporary.
  // Camera jitter and pupil coordinates use Samples dimensions 0..3.
  // Eight direction numbers stratify each 256-sample block across the ten path
  // dimensions; higher sample counts scramble each subsequent 256-sample block.
  PathSamples(const Samples &s, int bounce)
      : pixel(s.pixel), block(uint32_t(s.step) >> 8), row(s.step & 255), depth(bounce), source(s) {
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
    if (source.blue) {
      // Pairs that are consumed together share one two-dimensional pattern.
      static constexpr int pair[10] = {0, 1, 1, 2, 3, 2, 4, 5, 5, 6};
      static constexpr int axis[10] = {0, 0, 1, 0, 0, 1, 0, 0, 1, 0};
      return blue::sample(source.order, uint32_t(2 + 7 * depth + pair[i - 4]), axis[i - 4],
                          source.seed);
    }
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
  // Further coordinates for effects beyond the reference integrator. They are
  // independent of the ten above, so those keep their values.
  float extra(int i) const {
    if (source.blue)
      return blue::sample(source.order, uint32_t(1024 + 32 * depth + i / 2), i % 2, source.seed);
    static constexpr float stride[2] = {.754877666f, .569840296f};
    return fract(u01(hash32(hash32(pixel ^ 0x6c8e9cf5u) + 0x9e3779b9u * uint32_t(i + depth * 64))) +
                 (row + .5f) * stride[i % 2]);
  }
};

// Heitz (2018) projected-disk GGX VNDF. x and y are uniform on the disk.
inline V visibleNormal(V wo, float ax, float ay, float x, float y) {
  V view = unit({ax * wo.x, ay * wo.y, wo.z});
  V a = view.z < .999999f ? unit(V(-view.y, view.x, 0)) : V(1, 0, 0);
  V c = cross(view, a);
  y = mix(sqrtf(max(0.f, 1 - x * x)), y, .5f * (1 + view.z));
  V h = a * x + c * y + view * sqrtf(max(0.f, 1 - x * x - y * y));
  return unit({ax * h.x, ay * h.y, max(0.f, h.z)});
}

// Local coordinates: z = normal. The sampling density is the complete
// diffuse / visible-GGX mixture, including for next-event estimation.
struct Scatter {
  V value; // BSDF times incident cosine
  float pdf;
};
struct BSDF {
  V n, t, b, albedo, f0, wo;
  float ax, ay, spec, skin, chalk;
  V edgeTint{};
  float missingEnergy = 0; // (1 - E) / E; zero on the legacy path
  V diffuse(V wi) const;
  void physical(V base, float metal, bool energy, float metalEdge);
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
    spec = metal == 1 ? 1.f
                      : std::clamp(luma(fresnel<false>(wo.z)) / (.01f + luma(albedo)), .12f, .9f);
  }
  V local(V v) const { return {dot(v, t), dot(v, b), dot(v, n)}; }
  V world(V v) const { return t * v.x + b * v.y + n * v.z; }
  template <bool Physical = true> V fresnel(float c) const {
    V F = f0 + (V(1) - f0) * p5(1 - sat(c));
    if constexpr (Physical) {
      if (edgeTint.x || edgeTint.y || edgeTint.z) {
        constexpr float c82 = .139173101f; // cos(82 degrees)
        c = sat(c);
        float b = c * (1 - c) * p5(1 - c) / (c82 * (1 - c82));
        F = vmin(V(1), vmax(V(0), F - edgeTint * b));
      }
    }
    return F;
  }
  float smith(V d) const { return 2 * d.z / (d.z + sqrtf(sq(ax * d.x) + sq(ay * d.y) + sq(d.z))); }
  template <bool Physical = true> Scatter eval(V direction) const {
    V wi = local(direction);
    if (wi.z <= 0 || wo.z <= 0)
      return {};
    V h = unit(wi + wo);
    float D = 1 / (pi * ax * ay * sq(sq(h.x / ax) + sq(h.y / ay) + sq(h.z)));
    float p = D * smith(wo) / max(4 * wo.z, 1e-8f);
    V F = fresnel<Physical>(dot(wo, h));
    if constexpr (Physical) {
      if (missingEnergy > 0)
        F = F * (V(1) + f0 * missingEnergy);
    }
    return {F * (p * smith(wi)) + diffuse(wi) * (wi.z / pi), spec * p + (1 - spec) * wi.z / pi};
  }
  V sample(float choice, float u, float v) const {
    float r = sqrtf(u), x = r * cosf(tau * v), y = r * sinf(tau * v);
    if (choice >= spec)
      return world({x, y, sqrtf(max(0.f, 1 - u))});
    return world(reflect(-wo, visibleNormal(wo, ax, ay, x, y)));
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
  template <bool Edge> static V moments(const BSDF &b, V view, int samples) {
    V term;
    for (int i = 0; i < samples; i++) {
      V d = b.sample(0, (i + .5f) / samples, fract(.618033989f * i));
      if (d.z <= 0)
        continue;
      float g = b.smith(d);
      if constexpr (Edge)
        term += V(g, g * p5(1 - sat(dot(view, unit(d + view)))), 0);
      else
        term.x += g;
    }
    return term / samples;
  }
  LayerEnergy() {
    for (int y = 0; y <= N; ++y) {
      for (int x = 0; x <= N; ++x) {
        float z = max(.0001f, float(x) / N);
        V view{sqrtf(1 - z * z), 0, z};
        BSDF b({0, 0, 1}, {1, 0, 0}, view, 1, 1, float(y) / N, 0, 0);
        table[y][x] = moments<true>(b, view, 256);
        average[y] += table[y][x] * (z * (x == N ? 1 : 2) / N);
      }
    }
  }
  static float at(V e, float f0) { return f0 * e.x + (1 - f0) * e.y; }
  static float directional(float mu, float alpha);
};
inline float LayerEnergy::directional(float mu, float alpha) {
  // Separate, lazy white-conductor table. Refine the quadrature and warp the
  // cosine axis towards grazing for smooth GGX, where E varies rapidly.
  constexpr int size = 64;
  struct White {
    float table[size + 1][size + 1];
    White() {
      for (int y = 0; y <= size; ++y) {
        float rough = y / float(size), a = max(.001f, sq(rough));
        for (int x = 0; x <= size; ++x) {
          float q = x / float(size);
          float z = max(1.e-7f, a * q / (1 - q + a * q));
          V view{sqrtf(1 - z * z), 0, z};
          BSDF b({0, 0, 1}, {1, 0, 0}, view, 1, 1, rough, 0, 0);
          table[y][x] = moments<false>(b, view, 2048).x;
        }
      }
    }
  };
  static const White lut;
  mu = sat(mu);
  float u = size * mu / (mu + alpha * (1 - mu)), v = size * sqrtf(alpha);
  int x = min(int(u), size - 1), y = min(int(v), size - 1);
  auto row = [&](int k) { return mix(lut.table[k][x], lut.table[k][x + 1], u - x); };
  return std::clamp(mix(row(y), row(y + 1), v - y), .001f, 1.f);
}
inline void BSDF::physical(V base, float metal, bool energy, float metalEdge) {
  edgeTint = (V(1) - base) * (metal * metalEdge);
  missingEnergy = 0;
  if (energy) {
    float E = LayerEnergy::directional(wo.z, sqrtf(ax * ay));
    missingEnergy = (1 - E) / E;
  }
}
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
// A three-band Cauchy-like approximation, with green at the scene IOR.
inline float channelIor(float base, float dispersion, int channel) {
  return channel < 0 ? base : base + (base - 1) * (.06f * dispersion * (channel - 1));
}
struct GlassSample {
  V direction{}, weight{};
  float nextIor = 1;
  int channel = -1;
  bool transmitted = false;
};

// from is the current (already wavelength-adjusted) medium; to is the
// base IOR on the other side. A zero-weight event is discarded, not retried.
inline GlassSample sampleGlass(V d, V n, V g, float from, float to, float roughness,
                               float dispersion, int channel, float u, float v, float choice,
                               float wavelength) {
  if (dot(d, n) >= -.0001f || dot(n, g) < .15f)
    n = g;
  V h = n;
  float alpha = max(.001f, sq(roughness));
  if (roughness > 0) {
    V t = perp(n), b = cross(n, t);
    V wo{-dot(d, t), -dot(d, b), -dot(d, n)};
    float r = sqrtf(u);
    V m = visibleNormal(wo, alpha, alpha, r * cosf(tau * v), r * sinf(tau * v));
    h = t * m.x + b * m.y + n * m.z;
    if (dot(d, h) >= 0)
      return {};
  }
  bool pickChannel = dispersion > 0 && channel < 0;
  float ior = channelIor(to, dispersion, channel);
  const int variants = pickChannel ? 3 : 1;
  Split splits[3]{};
  V reflected;
  auto split = [&] {
    reflected = reflect(d, h);
    for (int i = 0; i < variants; ++i)
      splits[i] = dielectric(d, h, from, pickChannel ? channelIor(to, dispersion, i) : ior);
  };
  split();
  if (roughness == 0) {
    bool wrongSide = dot(reflected, g) <= 0;
    for (int i = 0; i < variants; ++i)
      wrongSide |= splits[i].reflection < 1 && dot(splits[i].transmitted, g) >= 0;
    if (wrongSide) {
      h = n = g;
      split();
    }
  }
  V R = pickChannel ? V(splits[0].reflection, splits[1].reflection, splits[2].reflection)
                    : V(splits[0].reflection);
  float p = pickChannel ? (R.x + R.y + R.z) / 3 : R.x;
  GlassSample out;
  out.channel = channel;
  if (choice < p) {
    // A reflected path is still RGB. Correct each channel for the common
    // branch probability; selecting a hero only after base-IOR Fresnel
    // would miss wavelength-dependent reflection and total internal reflection.
    out.direction = reflected;
    out.weight = pickChannel ? R / p : V(1);
  } else {
    int k = pickChannel ? min(int(3 * wavelength), 2) : 0;
    if (splits[k].reflection >= 1)
      return {};
    out.direction = splits[k].transmitted;
    out.transmitted = true;
    out.nextIor = ior;
    out.weight = V(1);
    if (pickChannel) {
      out.channel = k;
      out.nextIor = channelIor(to, dispersion, k);
      float w = 3 * (1 - splits[k].reflection) / (1 - p);
      out.weight = V(k == 0 ? w : 0, k == 1 ? w : 0, k == 2 ? w : 0);
    }
  }
  float side = out.transmitted ? -1.f : 1.f;
  float z = side * dot(out.direction, n);
  if (z <= 0 || side * dot(out.direction, g) <= 0)
    return {};
  if (roughness > 0 && !(out.transmitted && from == out.nextIor)) {
    // VNDF sampling cancels D, G1(view), and the direction Jacobian.
    // With separable Smith G2, the remaining G2/G1(view) is G1(out).
    out.weight *= 2 * z / (z + sqrtf(sq(z) + sq(alpha) * max(0.f, 1 - sq(z))));
  }
  out.direction = unit(out.direction);
  return out;
}
inline float powerWeight(float p, float q) {
  // A light seen from very far away has a density whose square overflows to infinity.
  constexpr float cap = 1e18f;
  p = min(p, cap), q = min(q, cap);
  return sq(p) / (sq(p) + sq(q) + 1e-30f);
}
// Display transform only. Leave linear EXR samples in scene space.
inline unsigned char film(float x) {
  x = max(0.f, x);
  float a = sat((x * (2.51f * x + .03f)) / (x * (2.43f * x + .59f) + .14f));
  float srgb = a < .0031308f ? 12.92f * a : 1.055f * powf(a, 1 / 2.4f) - .055f;
  return static_cast<unsigned char>(255 * srgb + .5f);
}
} // namespace prisma::photo
