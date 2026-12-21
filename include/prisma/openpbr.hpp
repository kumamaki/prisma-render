#pragma once
#include "math.hpp"
#include "scene_ir.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace prisma::openpbr {

// OpenPBR Surface material parameters (standalone or bridged from prisma::scene::Material).
struct Params {
  // Base
  V base_color{0.8f, 0.8f, 0.8f};
  float base_weight = 1.f;
  float metalness = 0.f;

  // Specular (anisotropic GGX)
  float specular_roughness = 0.5f;
  float specular_ior = 1.5f;
  float specular_anisotropy = 0.f;
  float specular_rotation = 0.f;

  // Clearcoat (independent dielectric GGX layer over base)
  float coat_weight = 0.f;
  float coat_roughness = 0.08f;
  float coat_ior = 1.5f;
  V coat_color{1.f, 1.f, 1.f};

  // Sheen (Charlie microfiber layer)
  float sheen_weight = 0.f;
  float sheen_roughness = 0.3f;
  V sheen_color{1.f, 1.f, 1.f};

  // Thin-film iridescence (Airy interference)
  float thin_film_weight = 0.f;
  float thin_film_thickness_nm = 500.f;
  float thin_film_ior = 1.5f;

  // Transmission & nested dielectrics
  float transmission_weight = 0.f;
  V transmission_color{1.f, 1.f, 1.f};
  float transmission_depth = 0.f;
  int32_t transmission_priority = 0;
  // Scattering albedo-density over transmission_depth. Zero keeps the interior clear.
  V transmission_scatter{0.f, 0.f, 0.f};
  float transmission_scatter_anisotropy = 0.f;

  // Subsurface scattering (random walk)
  float subsurface_weight = 0.f;
  V subsurface_color{1.f, 1.f, 1.f};
  float subsurface_radius = 1.f;
  float subsurface_anisotropy = 0.f;

  // Emission & opacity
  V emission_color{1.f, 1.f, 1.f};
  float emission_luminance = 0.f;
  float opacity = 1.f;

  static Params from_material(const prisma::scene::Material &m) {
    Params p;
    p.base_color = m.base_color;
    p.base_weight = m.base_weight;
    p.metalness = m.metalness;
    p.specular_roughness = m.specular_roughness;
    p.specular_ior = m.specular_ior;
    p.specular_anisotropy = m.specular_anisotropy;
    p.specular_rotation = m.specular_rotation;
    p.coat_weight = m.coat_weight;
    p.coat_roughness = m.coat_roughness;
    p.coat_ior = m.coat_ior;
    p.coat_color = m.coat_color;
    p.sheen_weight = m.sheen_weight;
    p.sheen_roughness = m.sheen_roughness;
    p.sheen_color = m.sheen_color;
    p.thin_film_weight = m.thin_film_weight;
    p.thin_film_thickness_nm = m.thin_film_thickness_nm;
    p.thin_film_ior = m.thin_film_ior;
    p.transmission_weight = m.transmission_weight;
    p.transmission_color = m.transmission_color;
    p.transmission_depth = m.transmission_depth;
    p.transmission_priority = m.transmission_priority;
    p.subsurface_weight = m.subsurface_weight;
    p.subsurface_color = m.subsurface_color;
    p.subsurface_radius = m.subsurface_radius;
    p.subsurface_anisotropy = 0.f;
    p.emission_color = m.emission_color;
    p.emission_luminance = m.emission_luminance;
    p.opacity = m.opacity;
    return p;
  }
};

// ---------- Small scalar/vector helpers ----------

inline V clamp01(V v) { return {sat(v.x), sat(v.y), sat(v.z)}; }

inline float max_comp(V v) { return max(v.x, max(v.y, v.z)); }

inline float ior_to_f0(float eta_i, float eta_t) {
  if (eta_i <= 0.f || eta_t <= 0.f)
    return 0.04f;
  const float r = (eta_t - eta_i) / (eta_t + eta_i);
  return sat(r * r);
}

inline V fresnel_schlick(float cos_theta, V f0) {
  const float s = p5(1.f - sat(cos_theta));
  return f0 + (V(1.f) - f0) * s;
}

inline float fresnel_schlick_scalar(float cos_theta, float f0) {
  return f0 + (1.f - f0) * p5(1.f - sat(cos_theta));
}

// Exact unpolarized dielectric Fresnel reflectance; returns 1 on total internal reflection.
inline float fresnel_dielectric(float cos_theta_i, float eta_i, float eta_t) {
  cos_theta_i = sat(cos_theta_i);
  if (std::abs(eta_i - eta_t) < 1e-6f)
    return 0.f;
  const float eta = eta_i / eta_t;
  const float sin2_t = eta * eta * max(0.f, 1.f - cos_theta_i * cos_theta_i);
  if (sin2_t >= 1.f)
    return 1.f;
  const float cos_t = std::sqrt(max(0.f, 1.f - sin2_t));
  const float rs = (eta_i * cos_theta_i - eta_t * cos_t) / (eta_i * cos_theta_i + eta_t * cos_t);
  const float rp = (eta_t * cos_theta_i - eta_i * cos_t) / (eta_t * cos_theta_i + eta_i * cos_t);
  return sat(0.5f * (rs * rs + rp * rp));
}

inline bool refract_dir(V wi, V n, float eta, V &wt) {
  const float cos_i = dot(n, wi);
  const float sin2_i = max(0.f, 1.f - cos_i * cos_i);
  const float sin2_t = eta * eta * sin2_i;
  if (sin2_t >= 1.f)
    return false;
  const float cos_t = std::sqrt(max(0.f, 1.f - sin2_t));
  wt = unit(-wi * eta + n * (eta * cos_i - cos_t));
  return true;
}

// ---------- Thin-film Airy interference ----------

// Physical unpolarized s/p-averaged Airy thin-film reflectance for a single wavelength (nm).
// Uses exact complex amplitude summation so output is strictly bounded in [0, 1].
// Supports both dielectric substrates (real n3) and metallic substrates (derived from f0).
inline float airy_reflectance_lambda(float cos_theta_1, float n1, float n2, float n3_dielectric,
                                     float thickness_nm, float lambda_nm, bool is_metal,
                                     float metal_f0) {
  cos_theta_1 = sat(cos_theta_1);
  if (thickness_nm <= 0.f) {
    if (is_metal)
      return fresnel_schlick_scalar(cos_theta_1, sat(metal_f0));
    return fresnel_dielectric(cos_theta_1, n1, n3_dielectric);
  }
  const float ratio12 = n1 / max(n2, 1e-4f);
  const float sin2_2 = ratio12 * ratio12 * max(0.f, 1.f - cos_theta_1 * cos_theta_1);
  if (sin2_2 >= 1.f)
    return 1.f;
  const float cos_2 = std::sqrt(max(0.f, 1.f - sin2_2));

  // Interface 1 -> 2 (exact real dielectric amplitudes, s and p polarizations)
  const float r12_s = (n1 * cos_theta_1 - n2 * cos_2) / (n1 * cos_theta_1 + n2 * cos_2);
  const float r12_p = (n2 * cos_theta_1 - n1 * cos_2) / (n2 * cos_theta_1 + n1 * cos_2);

  // Interface 2 -> 3
  float r23_s = 0.f;
  float r23_p = 0.f;
  if (is_metal) {
    // Derive effective normal-incidence conductor amplitude from f0 (with pi phase shift).
    const float amp = std::sqrt(sat(metal_f0));
    const float edge = std::sqrt(fresnel_schlick_scalar(cos_2, sat(metal_f0)));
    r23_s = -max(amp, edge);
    r23_p = -edge;
  } else {
    const float ratio23 = n2 / max(n3_dielectric, 1e-4f);
    const float sin2_3 = ratio23 * ratio23 * max(0.f, 1.f - cos_2 * cos_2);
    if (sin2_3 >= 1.f) {
      // Total internal reflection at film/substrate interface; all energy returns through film.
      return 1.f;
    }
    const float cos_3 = std::sqrt(max(0.f, 1.f - sin2_3));
    r23_s = (n2 * cos_2 - n3_dielectric * cos_3) / (n2 * cos_2 + n3_dielectric * cos_3);
    r23_p = (n3_dielectric * cos_2 - n2 * cos_3) / (n3_dielectric * cos_2 + n2 * cos_3);
  }

  // Round-trip optical phase delay inside the film (OPD = 2 * n2 * d * cos_2).
  const float delta = (2.f * tau * n2 * thickness_nm * cos_2) / max(lambda_nm, 1.f);
  const float c = std::cos(delta);
  const float s = std::sin(delta);

  auto polar_power = [&](float r12, float r23) {
    const float num_re = r12 + r23 * c;
    const float num_im = r23 * s;
    const float den_re = 1.f + r12 * r23 * c;
    const float den_im = r12 * r23 * s;
    const float num = num_re * num_re + num_im * num_im;
    const float den = max(1e-12f, den_re * den_re + den_im * den_im);
    return sat(num / den);
  };
  return sat(0.5f * (polar_power(r12_s, r23_s) + polar_power(r12_p, r23_p)));
}

// Evaluates RGB thin-film interference reflectance using linear sRGB dominant wavelengths
// (610 nm, 540 nm, 460 nm) with exact Airy summation (Belcour & Barla / KHR_materials_iridescence).
// Output is strictly in [0, 1] per channel.
inline V eval_thin_film(float cos_theta_1, float n1, float n2, float n3_dielectric,
                        float thickness_nm, bool is_metal, V metal_f0) {
  constexpr float kLambdaR = 610.f;
  constexpr float kLambdaG = 540.f;
  constexpr float kLambdaB = 460.f;
  if (n2 <= 0.f)
    return is_metal ? fresnel_schlick(cos_theta_1, clamp01(metal_f0))
                    : V(fresnel_dielectric(cos_theta_1, n1, n3_dielectric));
  return {airy_reflectance_lambda(cos_theta_1, n1, n2, n3_dielectric, thickness_nm, kLambdaR,
                                  is_metal, metal_f0.x),
          airy_reflectance_lambda(cos_theta_1, n1, n2, n3_dielectric, thickness_nm, kLambdaG,
                                  is_metal, metal_f0.y),
          airy_reflectance_lambda(cos_theta_1, n1, n2, n3_dielectric, thickness_nm, kLambdaB,
                                  is_metal, metal_f0.z)};
}

// ---------- Anisotropic GGX microfacet helpers ----------

inline void ggx_alpha(float roughness, float anisotropy, float &ax, float &ay) {
  const float r = max(0.001f, sat(roughness));
  const float a = r * r;
  const float aniso = std::clamp(anisotropy, 0.f, 0.99f);
  const float aspect = std::sqrt(max(0.01f, 1.f - 0.9f * aniso));
  ax = max(1e-4f, a / aspect);
  ay = max(1e-4f, a * aspect);
}

inline float ggx_D(V h, float ax, float ay) {
  if (h.z <= 0.f)
    return 0.f;
  const float tx = h.x / ax;
  const float ty = h.y / ay;
  const float denom = tx * tx + ty * ty + h.z * h.z;
  return 1.f / max(1e-18f, pi * ax * ay * denom * denom);
}

inline float ggx_lambda(V v, float ax, float ay) {
  const float az = std::abs(v.z);
  if (az < 1e-7f)
    return 1e6f;
  const float t2 = (sq(ax * v.x) + sq(ay * v.y)) / (az * az);
  return 0.5f * (std::sqrt(1.f + t2) - 1.f);
}

inline float ggx_G1(V v, float ax, float ay) {
  if (std::abs(v.z) < 1e-7f)
    return 0.f;
  return 1.f / (1.f + ggx_lambda(v, ax, ay));
}

// Height-correlated Smith G2 (strictly symmetric/reciprocal in wo and wi).
inline float ggx_G2(V wo, V wi, float ax, float ay) {
  if (std::abs(wo.z) < 1e-7f || std::abs(wi.z) < 1e-7f)
    return 0.f;
  return 1.f / (1.f + ggx_lambda(wo, ax, ay) + ggx_lambda(wi, ax, ay));
}

// Heitz (2018) VNDF microfacet normal sampling in local space (+Z = normal).
inline V ggx_sample_vndf(V wo, float ax, float ay, float u1, float u2) {
  const V vh = unit({ax * wo.x, ay * wo.y, max(wo.z, 1e-6f)});
  const float lensq = vh.x * vh.x + vh.y * vh.y;
  const V t1 = lensq > 1e-12f ? V(-vh.y, vh.x, 0.f) * (1.f / std::sqrt(lensq)) : V(1.f, 0.f, 0.f);
  const V t2 = cross(vh, t1);
  const float r = std::sqrt(sat(u1));
  const float phi = tau * u2;
  const float p1 = r * std::cos(phi);
  float p2 = r * std::sin(phi);
  const float s = 0.5f * (1.f + vh.z);
  p2 = (1.f - s) * std::sqrt(max(0.f, 1.f - p1 * p1)) + s * p2;
  const V nh = t1 * p1 + t2 * p2 + vh * std::sqrt(max(0.f, 1.f - p1 * p1 - p2 * p2));
  return unit({ax * nh.x, ay * nh.y, max(0.f, nh.z)});
}

inline float ggx_vndf_pdf(V wo, V h, float ax, float ay) {
  if (wo.z <= 1e-7f || h.z <= 0.f)
    return 0.f;
  return (ggx_G1(wo, ax, ay) * ggx_D(h, ax, ay)) / max(4.f * wo.z, 1e-8f);
}

// ---------- Charlie Sheen microfacet helpers (Estevez & Kulla 2017) ----------

inline float charlie_D(float n_dot_h, float roughness) {
  const float alpha = max(1e-3f, sq(sat(roughness)));
  const float inv_alpha = 1.f / alpha;
  const float cos2 = sat(n_dot_h * n_dot_h);
  const float sin_h = std::sqrt(max(0.f, 1.f - cos2));
  // Guard against 0^0 / NaN at exact pole.
  const float lobe = sin_h > 1e-6f ? std::pow(sin_h, inv_alpha) : 0.f;
  return (2.f + inv_alpha) * lobe / (2.f * pi);
}

inline float charlie_L(float x, float alpha) {
  const float t = sq(1.f - sat(alpha));
  const float a = mix(21.5473f, 25.3245f, t);
  const float b = mix(3.82987f, 3.32435f, t);
  const float c = mix(0.19823f, 0.16801f, t);
  const float d = mix(-1.97760f, -1.27393f, t);
  const float e = mix(-4.32054f, -4.85967f, t);
  return a / (1.f + b * std::pow(max(x, 1e-6f), c)) + d * x + e;
}

inline float charlie_lambda(float cos_theta, float roughness) {
  const float alpha = max(1e-3f, sq(sat(roughness)));
  cos_theta = sat(cos_theta);
  const float l = cos_theta < 0.5f ? charlie_L(cos_theta, alpha)
                                   : (2.f * charlie_L(0.5f, alpha) - charlie_L(1.f - cos_theta, alpha));
  return std::exp(std::clamp(l, -30.f, 30.f));
}

inline float charlie_G(float n_dot_o, float n_dot_i, float roughness) {
  if (n_dot_o <= 1e-6f || n_dot_i <= 1e-6f)
    return 0.f;
  // Estevez & Kulla (2017) softening at grazing angles for clean, reciprocal energy bounds.
  const float lo = charlie_lambda(n_dot_o, roughness);
  const float li = charlie_lambda(n_dot_i, roughness);
  return 1.f / (1.f + lo + li);
}

inline float charlie_f_white(V wo, V wi, float roughness) {
  if (wo.z <= 1e-6f || wi.z <= 1e-6f)
    return 0.f;
  const V h = unit(wo + wi);
  const float denom = max(4.f * wo.z * wi.z, 1e-6f);
  return (charlie_D(h.z, roughness) * charlie_G(wo.z, wi.z, roughness)) / denom;
}

// ---------- Precomputed energy-conservation LUTs (immutable singletons) ----------

// 33x33 directional albedo LUT for height-correlated GGX + Schlick Fresnel decomposition:
//   E(mu, r) = f0 * e_const + (1 - f0) * e_edge
// Also provides pure white conductor albedo e_const and cosine-weighted averages for
// exact Turquin/Kulla-Conty multiscattering compensation and reciprocal layer coupling.
struct GgxEnergyLut {
  static constexpr int N = 32;
  // x = e_const (white conductor single-scatter albedo), y = e_edge (Schlick edge coefficient)
  float e_const[N + 1][N + 1]{};
  float e_edge[N + 1][N + 1]{};
  float avg_const[N + 1]{};
  float avg_edge[N + 1]{};

  GgxEnergyLut() {
    constexpr int kSamples = 512;
    for (int iy = 0; iy <= N; ++iy) {
      const float r = max(0.001f, float(iy) / float(N));
      float ax = 0.f, ay = 0.f;
      ggx_alpha(r, 0.f, ax, ay);
      double ac = 0.0, ae = 0.0;
      for (int ix = 0; ix <= N; ++ix) {
        const float mu = max(1e-3f, float(ix) / float(N));
        const V wo{std::sqrt(max(0.f, 1.f - mu * mu)), 0.f, mu};
        const float g1o = ggx_G1(wo, ax, ay);
        double sc = 0.0, se = 0.0;
        for (int s = 0; s < kSamples; ++s) {
          const float u1 = (float(s) + 0.5f) / float(kSamples);
          const float u2 = fract(0.61803398875f * float(s) + 0.381966f);
          const V h = ggx_sample_vndf(wo, ax, ay, u1, u2);
          const V wi = reflect(-wo, h);
          if (wi.z <= 0.f)
            continue;
          const float w = ggx_G2(wo, wi, ax, ay) / max(g1o, 1e-8f);
          const float edge = p5(1.f - sat(dot(wo, h)));
          sc += double(w);
          se += double(w * edge);
        }
        e_const[iy][ix] = sat(float(sc / double(kSamples)));
        e_edge[iy][ix] = sat(float(se / double(kSamples)));
        const double trap = (ix == 0 || ix == N) ? 0.5 : 1.0;
        ac += double(e_const[iy][ix]) * double(mu) * trap;
        ae += double(e_edge[iy][ix]) * double(mu) * trap;
      }
      avg_const[iy] = sat(float(2.0 * ac / double(N)));
      avg_edge[iy] = sat(float(2.0 * ae / double(N)));
    }
  }

  static const GgxEnergyLut &instance() {
    static const GgxEnergyLut lut;
    return lut;
  }

  void sample_pair(float mu, float eff_rough, float &ec, float &ee) const {
    const float fu = float(N) * sat(mu);
    const float fv = float(N) * sat(eff_rough);
    const int ix = min(int(fu), N - 1);
    const int iy = min(int(fv), N - 1);
    const float tx = fu - float(ix);
    const float ty = fv - float(iy);
    ec = mix(mix(e_const[iy][ix], e_const[iy][ix + 1], tx),
             mix(e_const[iy + 1][ix], e_const[iy + 1][ix + 1], tx), ty);
    ee = mix(mix(e_edge[iy][ix], e_edge[iy][ix + 1], tx),
             mix(e_edge[iy + 1][ix], e_edge[iy + 1][ix + 1], tx), ty);
  }

  void sample_avg_pair(float eff_rough, float &ac, float &ae) const {
    const float fv = float(N) * sat(eff_rough);
    const int iy = min(int(fv), N - 1);
    const float ty = fv - float(iy);
    ac = mix(avg_const[iy], avg_const[iy + 1], ty);
    ae = mix(avg_edge[iy], avg_edge[iy + 1], ty);
  }

  float directional_white(float mu, float eff_rough) const {
    float ec = 0.f, ee = 0.f;
    sample_pair(mu, eff_rough, ec, ee);
    return ec;
  }

  float avg_white(float eff_rough) const {
    float ac = 0.f, ae = 0.f;
    sample_avg_pair(eff_rough, ac, ae);
    return ac;
  }

  float directional_dielectric(float mu, float eff_rough, float f0) const {
    float ec = 0.f, ee = 0.f;
    sample_pair(mu, eff_rough, ec, ee);
    return sat(f0 * ec + (1.f - f0) * ee);
  }

  float avg_dielectric(float eff_rough, float f0) const {
    float ac = 0.f, ae = 0.f;
    sample_avg_pair(eff_rough, ac, ae);
    return sat(f0 * ac + (1.f - f0) * ae);
  }
};

// 33x33 directional albedo LUT for Charlie sheen (uniform hemisphere quadrature).
struct SheenEnergyLut {
  static constexpr int N = 32;
  float table[N + 1][N + 1]{};
  float average[N + 1]{};

  SheenEnergyLut() {
    constexpr int kSamples = 512;
    for (int iy = 0; iy <= N; ++iy) {
      const float r = max(0.01f, float(iy) / float(N));
      double avg = 0.0;
      for (int ix = 0; ix <= N; ++ix) {
        const float mu = max(0.02f, float(ix) / float(N));
        const V wo{std::sqrt(max(0.f, 1.f - mu * mu)), 0.f, mu};
        double sum = 0.0;
        for (int s = 0; s < kSamples; ++s) {
          const float u1 = (float(s) + 0.5f) / float(kSamples);
          const float u2 = fract(0.754877666f * float(s) + 0.569840296f);
          // Uniform upper hemisphere sampling: pdf = 1 / (2 * pi)
          const float z = u1;
          const float sin_t = std::sqrt(max(0.f, 1.f - z * z));
          const float phi = tau * u2;
          const V wi{sin_t * std::cos(phi), sin_t * std::sin(phi), z};
          const float f = charlie_f_white(wo, wi, r);
          sum += double(f * z) * double(tau);
        }
        table[iy][ix] = std::min(0.999f, float(sum / double(kSamples)));
        const double trap = (ix == 0 || ix == N) ? 0.5 : 1.0;
        avg += double(table[iy][ix]) * double(mu) * trap;
      }
      average[iy] = std::min(0.999f, float(2.0 * avg / double(N)));
    }
  }

  static const SheenEnergyLut &instance() {
    static const SheenEnergyLut lut;
    return lut;
  }

  float directional(float mu, float roughness) const {
    const float fu = float(N) * sat(mu);
    const float fv = float(N) * sat(roughness);
    const int ix = min(int(fu), N - 1);
    const int iy = min(int(fv), N - 1);
    const float tx = fu - float(ix);
    const float ty = fv - float(iy);
    return mix(mix(table[iy][ix], table[iy][ix + 1], tx),
               mix(table[iy + 1][ix], table[iy + 1][ix + 1], tx), ty);
  }

  float avg(float roughness) const {
    const float fv = float(N) * sat(roughness);
    const int iy = min(int(fv), N - 1);
    const float ty = fv - float(iy);
    return mix(average[iy], average[iy + 1], ty);
  }
};

// ---------- BSDF evaluation & importance sampling ----------

struct EvalResult {
  V value{}; // BSDF * |wi.z|
  float pdf = 0.f;
};

struct SampleResult {
  V wi{}; // World-space unit outgoing direction (towards light / next vertex)
  V value{}; // BSDF * |wi.z|
  float pdf = 0.f;
  bool is_delta = false;
  bool is_transmission = false;
};

// Layered OpenPBR BSDF closure in world space.
// Layers (top -> bottom):
//   1. Sheen (Charlie / Estevez-Kulla) with reciprocal energy-conserving attenuation.
//   2. Clearcoat (independent dielectric GGX layer, does NOT narrow base roughness)
//      with reciprocal Fresnel transmission attenuation and Beer-Lambert coat_color absorption.
//   3. Base: anisotropic GGX metal (with Turquin/Kulla-Conty multiscattering) +
//      dielectric specular (with optional Airy thin-film iridescence) +
//      reciprocal diffuse base + dielectric transmission (with exact interface IOR ratio).
class BSDF {
  Params p_{};
  V n_{0.f, 0.f, 1.f};
  V t_{1.f, 0.f, 0.f};
  V b_{0.f, 1.f, 0.f};
  V wo_{0.f, 0.f, 1.f}; // Local-space view direction (+Z = n_)

  float ext_ior_ = 1.f;
  float base_ext_ior_ = 1.f; // Effective IOR above base specular (blends coat_ior when coated)
  float ax_ = 0.25f;
  float ay_ = 0.25f;
  float base_eff_rough_ = 0.5f;
  float coat_alpha_ = 0.0064f;
  float coat_eff_rough_ = 0.08f;
  float coat_f0_ = 0.04f;
  float base_f0_d_ = 0.04f;
  float sheen_max_ = 0.f;

  bool transmissive_ = false;
  bool delta_trans_ = false;

  // Sampling probabilities summing to 1.0
  float p_sheen_ = 0.f;
  float p_coat_ = 0.f;
  float p_spec_ = 0.f;
  float p_interface_ = 0.f; // rough dielectric, reflection and refraction together
  float p_diff_ = 1.f;

  // Cached per-material thin-film directional reflectance table (populated only when active).
  static constexpr int kTfN = 16;
  std::array<V, kTfN + 1> tf_rho_{};
  V tf_rho_avg_{};

  // Cached per-material clearcoat-over-metal internal reflectance table (populated only when both active).
  static constexpr int kCmN = 16;
  std::array<float, kCmN + 1> coat_metal_r_{};
  bool has_coat_metal_ = false;

  V to_local(V v) const { return {dot(v, t_), dot(v, b_), dot(v, n_)}; }
  V to_world(V v) const { return t_ * v.x + b_ * v.y + n_ * v.z; }

  V base_fresnel_dielectric(float cos_theta) const {
    const float bare = fresnel_dielectric(cos_theta, base_ext_ior_, max(1.f, p_.specular_ior));
    if (p_.thin_film_weight <= 0.f)
      return V(fresnel_schlick_scalar(cos_theta, base_f0_d_));
    const V tf = eval_thin_film(cos_theta, base_ext_ior_, p_.thin_film_ior,
                                max(1.f, p_.specular_ior), p_.thin_film_thickness_nm, false,
                                V(base_f0_d_));
    return mix(V(bare), tf, sat(p_.thin_film_weight));
  }

  V base_fresnel_metal(float cos_theta) const {
    const V f0 = clamp01(p_.base_color);
    const V bare = fresnel_schlick(cos_theta, f0);
    if (p_.thin_film_weight <= 0.f)
      return bare;
    const V tf = eval_thin_film(cos_theta, base_ext_ior_, p_.thin_film_ior, 1.f,
                                p_.thin_film_thickness_nm, true, f0);
    // Modulate metallic reflectance directly with Airy thin-film reflectance.
    return mix(bare, clamp01(tf), sat(p_.thin_film_weight));
  }

  // Symmetric Fresnel attenuation for thin-film dielectric over diffuse.
  V dielectric_rho(float mu) const {
    if (p_.thin_film_weight <= 0.f) {
      return V(GgxEnergyLut::instance().directional_dielectric(mu, base_eff_rough_, base_f0_d_));
    }
    const float fu = float(kTfN) * sat(mu);
    const int i = min(int(fu), kTfN - 1);
    return mix(tf_rho_[i], tf_rho_[i + 1], fu - float(i));
  }

  V dielectric_rho_avg() const {
    if (p_.thin_film_weight <= 0.f) {
      return V(GgxEnergyLut::instance().avg_dielectric(base_eff_rough_, base_f0_d_));
    }
    return tf_rho_avg_;
  }

  // Beer-Lambert absorption through tinted clearcoat slab along both wo and wi.
  // Returns V(1) identically when coat_color == (1,1,1) or coat_weight == 0.
  V coat_tint_atten(float wo_z, float wi_z) const {
    const float wc = sat(p_.coat_weight);
    if (wc <= 0.f)
      return V(1.f);
    const V c = clamp01(p_.coat_color);
    if (c.x >= 1.f && c.y >= 1.f && c.z >= 1.f)
      return V(1.f);
    const float inv_n2 = 1.f / sq(max(1.f, p_.coat_ior));
    const float ct_o = std::sqrt(max(0.0625f, 1.f - (1.f - sq(sat(wo_z))) * inv_n2));
    const float ct_i = std::sqrt(max(0.0625f, 1.f - (1.f - sq(sat(wi_z))) * inv_n2));
    const float path = 0.5f * (1.f / ct_o + 1.f / ct_i);
    const V tint = mix(V(1.f), c, wc);
    return {std::pow(max(1e-5f, tint.x), path), std::pow(max(1e-5f, tint.y), path),
            std::pow(max(1e-5f, tint.z), path)};
  }

  // Chance that a sampled microfacet of a rough dielectric reflects. The macroscopic normal
  // cannot decide this: past its critical angle, tilted facets still let light out.
  float interface_reflection(float wo_h) const {
    const float f = fresnel_dielectric(wo_h, ext_ior_, max(1.f, p_.specular_ior));
    const float refracted = (1.f - f) * sat(p_.transmission_weight);
    return f / max(1e-8f, f + refracted);
  }

  // Compute exact lobe probabilities so sample() and pdf() agree identically.
  void init_sampling_weights() {
    if (transmissive_) {
      p_diff_ = 0.f;
      if (delta_trans_)
        return;
      const float f = fresnel_dielectric(wo_.z, ext_ior_, max(1.f, p_.specular_ior));
      const float wc = sat(p_.coat_weight);
      const float ws = sheen_max_;
      const float w_s = ws * 0.25f;
      const float w_c = wc * fresnel_schlick_scalar(wo_.z, coat_f0_);
      const float w_i = f + (1.f - f) * sat(p_.transmission_weight);
      const float total = max(1e-6f, w_s + w_c + w_i);
      p_sheen_ = w_s / total;
      p_coat_ = w_c / total;
      p_interface_ = w_i / total;
      return;
    }

    const float ws = sheen_max_;
    const float wc = sat(p_.coat_weight);
    const float metal = sat(p_.metalness);

    const float e_s = ws > 0.f ? SheenEnergyLut::instance().directional(wo_.z, p_.sheen_roughness) : 0.f;
    const float e_c =
        wc > 0.f ? GgxEnergyLut::instance().directional_dielectric(wo_.z, coat_eff_rough_, coat_f0_) : 0.f;
    const float base_vis = max(0.05f, (1.f - ws * e_s) * (1.f - wc * e_c));

    float w_s = ws > 0.f ? max(0.05f, ws * e_s) : 0.f;
    float w_c = wc > 0.f ? max(0.05f, wc * e_c) : 0.f;
    const float spec_luma =
        metal * max_comp(clamp01(p_.base_color)) + (1.f - metal) * max_comp(dielectric_rho(wo_.z));
    float w_sp = base_vis * max(0.08f, spec_luma);
    float w_d = base_vis * (1.f - metal) * max(0.05f, (1.f - max_comp(dielectric_rho(wo_.z))));

    // Pure metal has no diffuse lobe.
    if (metal >= 0.9999f)
      w_d = 0.f;

    const float total = max(1e-6f, w_s + w_c + w_sp + w_d);
    p_sheen_ = w_s / total;
    p_coat_ = w_c / total;
    p_spec_ = w_sp / total;
    p_diff_ = w_d / total;
  }

  void init_thin_film_table() {
    if (p_.thin_film_weight <= 0.f)
      return;
    // Integrate thin-film dielectric directional reflectance over GGX VNDF for each cosine bin
    // so the diffuse layer underneath conserves energy accurately in every RGB channel.
    constexpr int kS = 32;
    V avg{};
    for (int ix = 0; ix <= kTfN; ++ix) {
      const float mu = max(0.01f, float(ix) / float(kTfN));
      const V wo{std::sqrt(max(0.f, 1.f - mu * mu)), 0.f, mu};
      const float g1o = ggx_G1(wo, ax_, ay_);
      V sum{};
      for (int s = 0; s < kS; ++s) {
        const float u1 = (float(s) + 0.5f) / float(kS);
        const float u2 = fract(0.61803398875f * float(s) + 0.381966f);
        const V h = ggx_sample_vndf(wo, ax_, ay_, u1, u2);
        const V wi = reflect(-wo, h);
        if (wi.z <= 0.f)
          continue;
        const float w = ggx_G2(wo, wi, ax_, ay_) / max(g1o, 1e-8f);
        sum += base_fresnel_dielectric(max(0.f, dot(wo, h))) * w;
      }
      tf_rho_[ix] = clamp01(sum / float(kS));
      const float trap = (ix == 0 || ix == kTfN) ? 0.5f : 1.f;
      avg += tf_rho_[ix] * (mu * trap);
    }
    tf_rho_avg_ = clamp01(avg * (2.f / float(kTfN)));
  }

  void init_coat_metal_table() {
    if (p_.coat_weight <= 0.f || p_.metalness <= 0.f || transmissive_)
      return;
    has_coat_metal_ = true;
    const auto &lut = GgxEnergyLut::instance();
    const float ec_a = lut.avg_dielectric(coat_eff_rough_, coat_f0_);
    constexpr int kS = 32;
    for (int ix = 0; ix <= kCmN; ++ix) {
      const float mu = max(0.01f, float(ix) / float(kCmN));
      const V wo{std::sqrt(max(0.f, 1.f - mu * mu)), 0.f, mu};
      const float g1o = ggx_G1(wo, ax_, ay_);
      float sum = 0.f;
      float e_ss = 0.f;
      for (int s = 0; s < kS; ++s) {
        const float u1 = (float(s) + 0.5f) / float(kS);
        const float u2 = fract(0.61803398875f * float(s) + 0.381966f);
        const V h = ggx_sample_vndf(wo, ax_, ay_, u1, u2);
        const V wi = reflect(-wo, h);
        if (wi.z <= 0.f)
          continue;
        const float w = ggx_G2(wo, wi, ax_, ay_) / max(g1o, 1e-8f);
        e_ss += w;
        sum += w * lut.directional_dielectric(wi.z, coat_eff_rough_, coat_f0_);
      }
      const float inv_s = 1.f / float(kS);
      const float e_ms = max(0.f, 1.f - e_ss * inv_s);
      coat_metal_r_[ix] = sat(sum * inv_s + e_ms * ec_a);
    }
  }

  float coat_metal_reflectance(float mu) const {
    const float fu = float(kCmN) * sat(mu);
    const int i = min(int(fu), kCmN - 1);
    return mix(coat_metal_r_[i], coat_metal_r_[i + 1], fu - float(i));
  }

  float coat_pdf_local(V wi) const {
    if (p_coat_ <= 0.f || wi.z <= 0.f || wo_.z <= 0.f)
      return 0.f;
    const V h = unit(wo_ + wi);
    return ggx_vndf_pdf(wo_, h, coat_alpha_, coat_alpha_);
  }

  float spec_pdf_local(V wi) const {
    if (wi.z <= 0.f || wo_.z <= 0.f)
      return 0.f;
    const V h = unit(wo_ + wi);
    return ggx_vndf_pdf(wo_, h, ax_, ay_);
  }

  float trans_pdf_local(V wi) const {
    if (wi.z >= 0.f || wo_.z <= 0.f)
      return 0.f;
    const float eta_i = ext_ior_;
    const float eta_t = max(1.f, p_.specular_ior);
    V h = -(wo_ * eta_i + wi * eta_t);
    if (dot(h, h) < 1e-12f)
      return 0.f;
    h = unit(h);
    if (h.z < 0.f)
      h = -h;
    const float wo_h = dot(wo_, h);
    const float wi_h = dot(wi, h);
    if (wo_h <= 0.f || wi_h >= 0.f)
      return 0.f;
    const float denom = eta_i * wo_h + eta_t * wi_h;
    if (std::abs(denom) < 1e-8f)
      return 0.f;
    const float pdf_h = ggx_G1(wo_, ax_, ay_) * wo_h * ggx_D(h, ax_, ay_) / max(wo_.z, 1e-8f);
    const float jac = (eta_t * eta_t * std::abs(wi_h)) / (denom * denom);
    return (1.f - interface_reflection(wo_h)) * pdf_h * jac;
  }

  float eval_pdf_local(V wi) const {
    if (delta_trans_)
      return 0.f;
    float pdf = 0.f;
    if (wi.z > 0.f) {
      if (p_sheen_ > 0.f)
        pdf += p_sheen_ * (1.f / tau); // Uniform upper hemisphere
      if (p_coat_ > 0.f)
        pdf += p_coat_ * coat_pdf_local(wi);
      if (p_spec_ > 0.f)
        pdf += p_spec_ * spec_pdf_local(wi);
      if (p_interface_ > 0.f)
        pdf += p_interface_ * interface_reflection(dot(wo_, unit(wo_ + wi))) * spec_pdf_local(wi);
      if (p_diff_ > 0.f)
        pdf += p_diff_ * (wi.z / pi);
    } else if (wi.z < 0.f && p_interface_ > 0.f) {
      pdf += p_interface_ * trans_pdf_local(wi);
    }
    return pdf;
  }

  // Returns BSDF * |wi.z| in local space.
  V eval_value_local(V wi) const {
    if (delta_trans_ || wo_.z <= 1e-6f)
      return {};

    // Dielectric transmission half-space (wi.z < 0)
    if (wi.z < 0.f) {
      if (!transmissive_)
        return {};
      const float eta_i = ext_ior_;
      const float eta_t = max(1.f, p_.specular_ior);
      V h = -(wo_ * eta_i + wi * eta_t);
      if (dot(h, h) < 1e-12f)
        return {};
      h = unit(h);
      if (h.z < 0.f)
        h = -h;
      const float wo_h = dot(wo_, h);
      const float wi_h = dot(wi, h);
      if (wo_h <= 0.f || wi_h >= 0.f)
        return {};
      const float denom = eta_i * wo_h + eta_t * wi_h;
      if (std::abs(denom) < 1e-8f)
        return {};
      const float D = ggx_D(h, ax_, ay_);
      const float G2 = ggx_G2(wo_, wi, ax_, ay_);
      const float F = fresnel_dielectric(wo_h, eta_i, eta_t);
      const float factor = (std::abs(wi_h) * std::abs(wo_h) * eta_t * eta_t) /
                           max(1e-12f, std::abs(wo_.z) * denom * denom);
      // Note: value is f * |wi.z|, so |wi.z| cancels cleanly from BTDF denominator.
      // When transmission_depth > 0, Beer-Lambert absorption already applies transmission_color.
      const V tint = p_.transmission_depth > 0.f
                         ? V(sat(p_.transmission_weight))
                         : clamp01(p_.transmission_color) * sat(p_.transmission_weight);
      return tint * ((1.f - F) * D * G2 * factor);
    }

    if (wi.z <= 1e-6f)
      return {};

    const V h = unit(wo_ + wi);
    const float wo_h = sat(dot(wo_, h));
    const float metal = sat(p_.metalness);
    const float wc = sat(p_.coat_weight);

    // 1. Sheen layer (Charlie / Estevez-Kulla)
    V f_sheen{};
    float t_sheen_diff = 1.f;
    float t_sheen_spec = 1.f;
    if (sheen_max_ > 0.f) {
      f_sheen = clamp01(p_.sheen_color) * (sat(p_.sheen_weight) * charlie_f_white(wo_, wi, p_.sheen_roughness));
      const float es_o = SheenEnergyLut::instance().directional(wo_.z, p_.sheen_roughness);
      const float es_i = SheenEnergyLut::instance().directional(wi.z, p_.sheen_roughness);
      const float es_a = SheenEnergyLut::instance().avg(p_.sheen_roughness);
      t_sheen_diff =
          ((1.f - sheen_max_ * es_o) * (1.f - sheen_max_ * es_i)) / max(1e-6f, 1.f - sheen_max_ * es_a);
      t_sheen_spec = min(1.f - sheen_max_ * es_o, 1.f - sheen_max_ * es_i);
    }

    // 2. Clearcoat layer (independent dielectric GGX lobe)
    V f_coat{};
    float t_coat_diff = 1.f;
    float t_coat_metal = 1.f;
    V c_tint(1.f);
    if (wc > 0.f) {
      const float D_c = ggx_D(h, coat_alpha_, coat_alpha_);
      const float G2_c = ggx_G2(wo_, wi, coat_alpha_, coat_alpha_);
      const float F_c = fresnel_schlick_scalar(wo_h, coat_f0_);
      f_coat = V(wc * F_c * D_c * G2_c / max(4.f * wo_.z * wi.z, 1e-8f));

      const float ec_o = GgxEnergyLut::instance().directional_dielectric(wo_.z, coat_eff_rough_, coat_f0_);
      const float ec_i = GgxEnergyLut::instance().directional_dielectric(wi.z, coat_eff_rough_, coat_f0_);
      const float ec_a = GgxEnergyLut::instance().avg_dielectric(coat_eff_rough_, coat_f0_);
      // Exact reciprocal layer coupling for diffuse base.
      t_coat_diff = ((1.f - wc * ec_o) * (1.f - wc * ec_i)) / max(1e-6f, 1.f - wc * ec_a);
      // Reciprocal exact directional internal-reflection coupling between clearcoat and metal base.
      if (has_coat_metal_) {
        const float rm_o = coat_metal_reflectance(wo_.z);
        const float rm_i = coat_metal_reflectance(wi.z);
        t_coat_metal =
            ((1.f - wc * ec_o) * (1.f - wc * ec_i)) / max(1e-6f, 1.f - wc * std::sqrt(max(0.f, rm_o * rm_i)));
      } else {
        t_coat_metal = t_coat_diff;
      }
      c_tint = coat_tint_atten(wo_.z, wi.z);
    }

    // 3. Base layer (independent roughness ax_, ay_ — never narrowed by clearcoat)
    const float D_b = ggx_D(h, ax_, ay_);
    const float G2_b = ggx_G2(wo_, wi, ax_, ay_);
    const float spec_geom = D_b * G2_b / max(4.f * wo_.z * wi.z, 1e-8f);

    // Pure transmissive rough dielectric reflection
    if (transmissive_) {
      const float F = fresnel_dielectric(wo_h, ext_ior_, max(1.f, p_.specular_ior));
      const V f_refl = V(F * spec_geom);
      return (f_sheen + f_coat * t_sheen_spec + f_refl * (t_sheen_spec * t_coat_metal) * c_tint) * wi.z;
    }

    // Metal lobe with Kulla-Conty / Turquin multiscattering compensation
    V f_metal{};
    if (metal > 0.f) {
      const V f0 = clamp01(p_.base_color);
      const V F_m = base_fresnel_metal(wo_h);
      const V f_ss = F_m * spec_geom;
      const float e_o = GgxEnergyLut::instance().directional_white(wo_.z, base_eff_rough_);
      const float e_i = GgxEnergyLut::instance().directional_white(wi.z, base_eff_rough_);
      const float e_a = GgxEnergyLut::instance().avg_white(base_eff_rough_);
      const V f_avg = f0 + (V(1.f) - f0) * (1.f / 21.f);
      const V denom_ms = vmax(V(1e-6f), V(1.f) - f_avg * (1.f - e_a));
      const V f_ms_tint = (f_avg * f_avg * e_a) / denom_ms;
      const float ms_geom = ((1.f - e_o) * (1.f - e_i)) / (pi * max(1e-6f, 1.f - e_a));
      const V f_ms = f_ms_tint;
      f_metal = f_ss + f_ms * ms_geom;
    }

    // Dielectric lobe (specular + optional thin-film + energy-conserving diffuse)
    V f_diel_spec{};
    V f_diel_diff{};
    if (metal < 1.f) {
      const V F_d = base_fresnel_dielectric(wo_h);
      f_diel_spec = F_d * spec_geom;
      const V rho_o = dielectric_rho(wo_.z);
      const V rho_i = dielectric_rho(wi.z);
      const V rho_a = dielectric_rho_avg();
      const V albedo = clamp01(p_.base_color) * sat(p_.base_weight);
      f_diel_diff =
          albedo * (((V(1.f) - rho_o) * (V(1.f) - rho_i)) / (pi * vmax(V(1e-6f), V(1.f) - rho_a)));
    }

    const V base_spec = mix(f_diel_spec, f_metal, metal);
    const V base_diff = f_diel_diff * (1.f - metal);

    const V total_f = f_sheen + f_coat * t_sheen_spec +
                      (base_spec * (t_sheen_spec * t_coat_metal) +
                       base_diff * (t_sheen_diff * t_coat_diff)) *
                          c_tint;
    return total_f * wi.z;
  }

public:
  // ext_ior is the IOR of the medium the ray is currently traveling through (from MediumStack).
  // normal must be oriented into the incident hemisphere (dot(normal, wo_world) > 0).
  BSDF(const Params &params, V normal, V tangent, V wo_world, float ext_ior = 1.f)
      : p_(params), n_(unit(normal)), ext_ior_(max(1.f, ext_ior)) {
    V t = tangent - n_ * dot(tangent, n_);
    if (dot(t, t) < 1e-6f)
      t = perp(n_);
    else
      t = unit(t);
    if (p_.specular_rotation != 0.f) {
      const float cr = std::cos(p_.specular_rotation);
      const float sr = std::sin(p_.specular_rotation);
      t = unit(t * cr + cross(n_, t) * sr);
    }
    t_ = t;
    b_ = cross(n_, t_);
    wo_ = to_local(unit(wo_world));
    wo_.z = max(wo_.z, 0.f);

    ggx_alpha(p_.specular_roughness, p_.specular_anisotropy, ax_, ay_);
    base_eff_rough_ = std::sqrt(std::sqrt(ax_ * ay_));

    const float cr = max(0.001f, sat(p_.coat_roughness));
    coat_alpha_ = max(1e-4f, cr * cr);
    coat_eff_rough_ = std::sqrt(coat_alpha_);
    coat_f0_ = ior_to_f0(ext_ior_, max(1.f, p_.coat_ior));

    base_ext_ior_ = mix(ext_ior_, max(1.f, p_.coat_ior), sat(p_.coat_weight));
    base_f0_d_ = ior_to_f0(base_ext_ior_, max(1.f, p_.specular_ior));
    sheen_max_ = sat(p_.sheen_weight) * max_comp(clamp01(p_.sheen_color));

    transmissive_ = (p_.transmission_weight > 0.f && p_.metalness < 1.f);
    delta_trans_ = transmissive_ && p_.specular_roughness < 0.005f && p_.coat_weight <= 0.f &&
                   p_.sheen_weight <= 0.f;

    init_thin_film_table();
    init_coat_metal_table();
    init_sampling_weights();
  }

  float ext_ior() const { return ext_ior_; }
  bool is_transmissive() const { return transmissive_; }
  bool is_delta() const { return delta_trans_; }

  EvalResult eval(V wi_world) const {
    const V wi = to_local(wi_world);
    const float pdf = eval_pdf_local(wi);
    if (pdf <= 0.f)
      return {};
    return {eval_value_local(wi), pdf};
  }

  float pdf(V wi_world) const { return eval_pdf_local(to_local(wi_world)); }

  SampleResult sample(float u_choice, float u1, float u2) const {
    if (wo_.z <= 1e-6f)
      return {};

    // Smooth dielectric delta reflection / refraction
    if (delta_trans_) {
      const float eta_i = ext_ior_;
      const float eta_t = max(1.f, p_.specular_ior);
      const float F = fresnel_dielectric(wo_.z, eta_i, eta_t);
      if (u_choice < F) {
        const V wi{-wo_.x, -wo_.y, wo_.z};
        return {to_world(wi), V(F), F, true, false};
      }
      V wt{};
      if (!refract_dir(wo_, V(0.f, 0.f, 1.f), eta_i / eta_t, wt)) {
        const V wi{-wo_.x, -wo_.y, wo_.z};
        return {to_world(wi), V(1.f), 1.f, true, false};
      }
      // When transmission_depth > 0, Beer-Lambert absorption already applies transmission_color.
      const V tint = p_.transmission_depth > 0.f
                         ? V(sat(p_.transmission_weight))
                         : clamp01(p_.transmission_color) * sat(p_.transmission_weight);
      return {to_world(wt), tint * (1.f - F), 1.f - F, true, true};
    }

    V wi{};
    bool transmitted = false;
    float c = u_choice;
    if (c < p_sheen_) {
      // Uniform upper hemisphere (avoids grazing variance spikes on Charlie sheen)
      const float z = sat(u1);
      const float r = std::sqrt(max(0.f, 1.f - z * z));
      const float phi = tau * u2;
      wi = {r * std::cos(phi), r * std::sin(phi), z};
    } else if ((c -= p_sheen_) < p_coat_) {
      const V h = ggx_sample_vndf(wo_, coat_alpha_, coat_alpha_, u1, u2);
      wi = reflect(-wo_, h);
    } else if ((c -= p_coat_) < p_spec_) {
      const V h = ggx_sample_vndf(wo_, ax_, ay_, u1, u2);
      wi = reflect(-wo_, h);
    } else if ((c -= p_spec_) < p_interface_) {
      const V h = ggx_sample_vndf(wo_, ax_, ay_, u1, u2);
      if (c < p_interface_ * interface_reflection(dot(wo_, h))) {
        wi = reflect(-wo_, h);
      } else {
        transmitted = refract_dir(wo_, h, ext_ior_ / max(1.f, p_.specular_ior), wi);
        // Total internal reflection leaves no refracted share, so only rounding lands here.
        if (!transmitted)
          return {};
      }
    } else {
      // Cosine-weighted upper hemisphere for diffuse base
      const float r = std::sqrt(sat(u1));
      const float phi = tau * u2;
      wi = {r * std::cos(phi), r * std::sin(phi), std::sqrt(max(0.f, 1.f - sat(u1)))};
    }

    if (!transmitted && wi.z <= 1e-6f)
      return {};
    if (transmitted && wi.z >= -1e-6f)
      return {};

    const float p = eval_pdf_local(wi);
    if (p <= 1e-12f)
      return {};
    return {to_world(wi), eval_value_local(wi), p, false, transmitted};
  }
};

} // namespace prisma::openpbr
