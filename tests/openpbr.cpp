#include <prisma/openpbr.hpp>
#include <prisma/openpbr_transport.hpp>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace prisma;
using namespace prisma::openpbr;

namespace {

constexpr bool near(float a, float b, float tol) { return std::abs(a - b) <= tol; }

V integrate_furnace(const Params &p, V wo, uint32_t samples) {
  const V n{0.f, 0.f, 1.f};
  const V t{1.f, 0.f, 0.f};
  const BSDF bsdf(p, n, t, wo, 1.f);
  double r = 0.0, g = 0.0, b = 0.0;
  Stream rng{0xC0FFEE12u};
  for (uint32_t i = 0; i < samples; ++i) {
    const float u0 = rng.next();
    const float u1 = rng.next();
    const float u2 = rng.next();
    const SampleResult sr = bsdf.sample(u0, u1, u2);
    if (sr.pdf > 0.f && !sr.is_transmission) {
      r += double(sr.value.x / sr.pdf);
      g += double(sr.value.y / sr.pdf);
      b += double(sr.value.z / sr.pdf);
    }
  }
  const double inv = 1.0 / double(samples);
  return {float(r * inv), float(g * inv), float(b * inv)};
}

// 1. White furnace test (< 0.02 max error) across all required closure combinations.
void test_white_furnace() {
  struct Case {
    const char *name;
    Params params;
    float max_err_tol;
  };

  auto make_base = []() {
    Params p;
    p.base_color = V(1.f);
    p.base_weight = 1.f;
    p.metalness = 0.f;
    p.specular_roughness = 0.5f;
    p.specular_ior = 1.5f;
    return p;
  };

  Params opaque_diel = make_base();

  Params rough_metal = make_base();
  rough_metal.metalness = 1.f;
  rough_metal.specular_roughness = 0.6f;

  Params coat_diffuse = make_base();
  coat_diffuse.specular_roughness = 0.65f;
  coat_diffuse.coat_weight = 1.f;
  coat_diffuse.coat_roughness = 0.08f;
  coat_diffuse.coat_ior = 1.5f;
  coat_diffuse.coat_color = V(1.f);

  Params coat_metal = make_base();
  coat_metal.metalness = 1.f;
  coat_metal.specular_roughness = 0.55f;
  coat_metal.coat_weight = 1.f;
  coat_metal.coat_roughness = 0.08f;
  coat_metal.coat_ior = 1.5f;
  coat_metal.coat_color = V(1.f);

  Params sheen = make_base();
  sheen.specular_roughness = 0.7f;
  sheen.sheen_weight = 1.f;
  sheen.sheen_roughness = 0.5f;
  sheen.sheen_color = V(1.f);

  Params thin_film = make_base();
  thin_film.specular_roughness = 0.35f;
  thin_film.specular_ior = 1.5f;
  thin_film.thin_film_weight = 1.f;
  thin_film.thin_film_thickness_nm = 420.f;
  thin_film.thin_film_ior = 1.4f;

  const Case cases[] = {
      {"opaque_dielectric", opaque_diel, 0.02f},
      {"rough_metal", rough_metal, 0.02f},
      {"clearcoat_over_diffuse", coat_diffuse, 0.02f},
      {"clearcoat_over_metal", coat_metal, 0.02f},
      {"sheen", sheen, 0.02f},
      {"thin_film", thin_film, 0.02f},
  };

  constexpr float cos_angles[] = {0.2f, 0.5f, 0.85f, 1.0f};
  constexpr uint32_t kSamples = 120000;
  float global_worst = 0.f;

  bool all_ok = true;
  std::cout << std::fixed << std::setprecision(5);
  for (const auto &c : cases) {
    float case_worst = 0.f;
    float worst_z = 0.f;
    V worst_e{};
    for (float z : cos_angles) {
      const V wo{std::sqrt(max(0.f, 1.f - z * z)), 0.f, z};
      const V e = integrate_furnace(c.params, wo, kSamples);
      const float err = max(std::abs(e.x - 1.f), max(std::abs(e.y - 1.f), std::abs(e.z - 1.f)));
      if (err > case_worst) {
        case_worst = err;
        worst_z = z;
        worst_e = e;
      }
      if (err >= c.max_err_tol)
        all_ok = false;
    }
    global_worst = max(global_worst, case_worst);
    std::cout << "FURNACE " << c.name << " max_err=" << case_worst << " (cos=" << worst_z << " E="
              << worst_e.x << "," << worst_e.y << "," << worst_e.z << ")" << std::endl;
  }
  assert(all_ok && global_worst < 0.02f);
  std::cout << "PASS white furnace (global max_err=" << global_worst << " < 0.02)\n";
}

// 2. Clearcoat MUST be an independent lobe and MUST NOT narrow the base specular roughness.
void test_clearcoat_layer_independence() {
  const V n{0.f, 0.f, 1.f};
  const V t{1.f, 0.f, 0.f};
  const V wo = unit({0.35f, 0.f, 0.93f});
  const V mirror = reflect(-wo, n);
  // Broad off-peak direction well outside a sharp coat lobe (rough=0.05) but inside base (rough=0.6).
  const V off_peak = unit(mirror + V(0.45f, 0.15f, 0.f));

  Params uncoated;
  uncoated.base_color = V(0.f);
  uncoated.metalness = 1.f;
  uncoated.base_color = V(0.8f);
  uncoated.specular_roughness = 0.6f;

  Params coated = uncoated;
  coated.coat_weight = 1.f;
  coated.coat_roughness = 0.04f;
  coated.coat_ior = 1.5f;
  coated.coat_color = V(1.f);

  const BSDF b_uncoated(uncoated, n, t, wo, 1.f);
  const BSDF b_coated(coated, n, t, wo, 1.f);

  const float e_uncoated_off = b_uncoated.eval(off_peak).value.x;
  const float e_coated_off = b_coated.eval(off_peak).value.x;
  const float e_uncoated_peak = b_uncoated.eval(mirror).value.x;
  const float e_coated_peak = b_coated.eval(mirror).value.x;

  // Sharp coat adds strong specular peak while preserving broad base lobe at off_peak.
  assert(e_coated_peak > e_uncoated_peak * 1.5f);
  assert(e_coated_off > e_uncoated_off * 0.85f);

  // Coat tint absorbs base layer energy without extinguishing coat highlight.
  Params tinted = coated;
  tinted.coat_color = {1.f, 0.1f, 0.1f};
  const BSDF b_tinted(tinted, n, t, wo, 1.f);
  const V ev_tinted_off = b_tinted.eval(off_peak).value;
  assert(ev_tinted_off.x > ev_tinted_off.y * 5.f);
  std::cout << "PASS clearcoat layer independence (peak " << e_uncoated_peak << "->" << e_coated_peak
            << ", off_peak " << e_uncoated_off << "->" << e_coated_off << ")\n";
}

// 3. Helmholtz reciprocity f(wi, wo) == f(wo, wi) and Monte Carlo PDF normalization integral == 1.0.
void test_reciprocity_and_pdf() {
  const V n{0.f, 0.f, 1.f};
  const V t{1.f, 0.f, 0.f};

  Params p;
  p.base_color = {0.72f, 0.45f, 0.28f};
  p.metalness = 0.25f;
  p.specular_roughness = 0.42f;
  p.specular_anisotropy = 0.55f;
  p.specular_rotation = 0.35f;
  p.coat_weight = 0.8f;
  p.coat_roughness = 0.12f;
  p.coat_ior = 1.55f;
  p.coat_color = {0.9f, 0.7f, 0.5f};
  p.sheen_weight = 0.6f;
  p.sheen_roughness = 0.45f;
  p.sheen_color = {0.95f, 0.85f, 0.75f};
  p.thin_film_weight = 0.7f;
  p.thin_film_thickness_nm = 380.f;
  p.thin_film_ior = 1.45f;

  Params metal_only = p;
  metal_only.metalness = 1.f;
  metal_only.sheen_weight = 0.f;
  metal_only.coat_weight = 0.f;
  metal_only.thin_film_weight = 0.f;

  const V pairs[][2] = {
      {unit({0.3f, 0.1f, 0.94f}), unit({-0.5f, 0.2f, 0.84f})},
      {unit({0.85f, 0.1f, 0.52f}), unit({-0.2f, 0.75f, 0.63f})},
      {unit({0.1f, 0.92f, 0.38f}), unit({0.4f, -0.3f, 0.86f})},
  };

  for (const Params &mat : {p, metal_only}) {
    for (const auto &pair : pairs) {
      const V wo = pair[0];
      const V wi = pair[1];
      const BSDF b1(mat, n, t, wo, 1.f);
      const BSDF b2(mat, n, t, wi, 1.f);
      const V f1 = b1.eval(wi).value / wi.z;
      const V f2 = b2.eval(wo).value / wo.z;
      const float scale = max(1.f, max(max_comp(f1), max_comp(f2)));
      assert(near(f1.x, f2.x, 1e-4f * scale));
      assert(near(f1.y, f2.y, 1e-4f * scale));
      assert(near(f1.z, f2.z, 1e-4f * scale));
    }
  }

  // Deterministic quasi-Monte Carlo integral of pdf(wi) over upper hemisphere == 1.0
  // (and full sphere for transmissive).
  constexpr int kPdfSamples = 400000;
  for (bool trans : {false, true}) {
    Params m = p;
    if (trans) {
      m.transmission_weight = 1.f;
      m.metalness = 0.f;
      m.specular_roughness = 0.4f;
      m.specular_anisotropy = 0.f;
      m.sheen_weight = 0.f;
      m.coat_weight = 0.f;
      m.thin_film_weight = 0.f;
    }
    const V wo = unit({0.4f, -0.2f, 0.89f});
    const BSDF bsdf(m, n, t, wo, 1.f);
    double integral = 0.0;
    const double area = trans ? (2.0 * double(tau)) : double(tau);
    for (int i = 0; i < kPdfSamples; ++i) {
      const float u1 = (float(i) + 0.5f) / float(kPdfSamples);
      const float u2 = fract(0.61803398875f * float(i) + 0.381966f);
      const float z = trans ? (1.f - 2.f * u1) : u1;
      const float r = std::sqrt(max(0.f, 1.f - z * z));
      const float phi = tau * u2;
      const V wi{r * std::cos(phi), r * std::sin(phi), z};
      integral += double(bsdf.pdf(wi));
    }
    const float pdf_int = float((integral / double(kPdfSamples)) * area);
    std::cout << "PDF integral (trans=" << trans << ") = " << pdf_int << std::endl;
    assert(near(pdf_int, 1.f, 0.01f));
  }

  // Verify prisma::scene::Material -> openpbr::Params bridge preserves all key fields.
  prisma::scene::Material sm;
  sm.base_color = {0.2f, 0.6f, 0.9f};
  sm.coat_weight = 0.75f;
  sm.coat_ior = 1.6f;
  sm.sheen_weight = 0.4f;
  sm.thin_film_weight = 0.8f;
  sm.thin_film_thickness_nm = 330.f;
  sm.transmission_priority = 4;
  sm.subsurface_weight = 0.5f;
  sm.subsurface_radius = 2.5f;
  const Params bridged = Params::from_material(sm);
  assert(bridged.coat_weight == 0.75f && bridged.coat_ior == 1.6f);
  assert(bridged.sheen_weight == 0.4f && bridged.thin_film_thickness_nm == 330.f);
  assert(bridged.transmission_priority == 4 && bridged.subsurface_radius == 2.5f);

  std::cout << "PASS Helmholtz reciprocity, PDF normalization and scene::Material bridge\n";
}

// 4. Thin-film iridescence chromatic shift vs thickness and grazing angle.
void test_thin_film() {
  // Soap bubble / thin dielectric film in air (n1=1, n2=1.5, n3=1)
  const V d0 = eval_thin_film(1.f, 1.f, 1.5f, 1.f, 0.f, false, V(0.04f));
  assert(max_comp(d0) < 1e-5f); // Destructive cancellation at zero thickness

  // Film matching substrate yields bare dielectric Fresnel independent of thickness.
  const float bare = fresnel_dielectric(0.8f, 1.f, 1.5f);
  const V matched = eval_thin_film(0.8f, 1.f, 1.5f, 1.5f, 470.f, false, V(0.04f));
  assert(near(matched.x, bare, 1e-4f) && near(matched.y, bare, 1e-4f) && near(matched.z, bare, 1e-4f));

  // Chromatic shift between two thicknesses at normal incidence (peak shifts red -> green).
  // For n1=1, n2=1.5, n3=1, exact Airy reflectance peaks at ((n2^2-1)/(n2^2+1))^2 = 0.148.
  const V t300 = eval_thin_film(1.f, 1.f, 1.5f, 1.f, 300.f, false, V(0.04f));
  const V t450 = eval_thin_film(1.f, 1.f, 1.5f, 1.f, 450.f, false, V(0.04f));
  assert(t300.x > t300.y && t300.x > t300.z + 0.08f); // Red-dominant near 300 nm
  assert(t450.y > t450.x && t450.y > t450.z + 0.08f); // Green-dominant near 450 nm
  assert(length(t300 - t450) > 0.08f);

  // Chromatic shift between normal and grazing angles at fixed thickness.
  const V normal = eval_thin_film(1.f, 1.f, 1.5f, 1.f, 320.f, false, V(0.04f));
  const V grazing = eval_thin_film(0.35f, 1.f, 1.5f, 1.f, 320.f, false, V(0.04f));
  assert(length(normal - grazing) > 0.08f);
  // Strict [0, 1] bounds across sweep.
  for (int d = 0; d <= 1000; d += 50) {
    for (float c : {0.05f, 0.25f, 0.5f, 0.75f, 1.0f}) {
      const V r = eval_thin_film(c, 1.f, 1.48f, 1.52f, float(d), false, V(0.04f));
      assert(r.x >= 0.f && r.x <= 1.f && r.y >= 0.f && r.y <= 1.f && r.z >= 0.f && r.z <= 1.f);
    }
  }
  std::cout << "PASS thin-film Airy interference (d=300: " << t300.x << "," << t300.y << "," << t300.z
            << " | d=450: " << t450.x << "," << t450.y << "," << t450.z << ")\n";
}

// 5. Nested dielectrics (liquid inside glass + overlapping air bubble) and Beer-Lambert absorption.
void test_nested_dielectrics() {
  Params glass_p;
  glass_p.transmission_weight = 1.f;
  glass_p.specular_ior = 1.5f;
  glass_p.transmission_priority = 1;
  glass_p.transmission_color = {0.8f, 0.95f, 1.f};
  glass_p.transmission_depth = 1.f;

  Params liquid_p;
  liquid_p.transmission_weight = 1.f;
  liquid_p.specular_ior = 1.33f;
  liquid_p.transmission_priority = 2;
  liquid_p.transmission_color = {0.9f, 0.25f, 0.1f};
  liquid_p.transmission_depth = 1.f;

  Params bubble_p;
  bubble_p.transmission_weight = 1.f;
  bubble_p.specular_ior = 1.0f;
  bubble_p.transmission_priority = 3;

  const MediumEntry glass = MediumEntry::from_material(1, glass_p);
  const MediumEntry liquid = MediumEntry::from_material(2, liquid_p);
  const MediumEntry bubble = MediumEntry::from_material(3, bubble_p);

  MediumStack st;
  // Enter glass (air -> glass)
  auto i1 = st.classify(glass, true);
  assert(!i1.is_null && near(i1.eta_i, 1.0f, 1e-5f) && near(i1.eta_t, 1.5f, 1e-5f));
  st.commit_transmission(glass, true);
  assert(near(st.active().ior, 1.5f, 1e-5f));

  // Enter liquid inside glass (glass -> liquid)
  auto i2 = st.classify(liquid, true);
  assert(!i2.is_null && near(i2.eta_i, 1.5f, 1e-5f) && near(i2.eta_t, 1.33f, 1e-5f));
  st.commit_transmission(liquid, true);
  assert(near(st.active().ior, 1.33f, 1e-5f));

  // Enter air bubble inside liquid (liquid -> air)
  auto i3 = st.classify(bubble, true);
  assert(!i3.is_null && near(i3.eta_i, 1.33f, 1e-5f) && near(i3.eta_t, 1.0f, 1e-5f));
  st.commit_transmission(bubble, true);
  assert(near(st.active().ior, 1.0f, 1e-5f));

  // Exit bubble (air -> liquid)
  auto i4 = st.classify(bubble, false);
  assert(!i4.is_null && near(i4.eta_i, 1.0f, 1e-5f) && near(i4.eta_t, 1.33f, 1e-5f));
  st.commit_transmission(bubble, false);

  // Overlapping lower-priority glass exit while still inside liquid MUST be null!
  auto i_null = st.classify(glass, false);
  assert(i_null.is_null && near(i_null.eta_i, 1.33f, 1e-5f) && near(i_null.eta_t, 1.33f, 1e-5f));
  st.commit_transmission(glass, false);
  assert(near(st.active().ior, 1.33f, 1e-5f));

  // Exit liquid -> air (since glass was already exited)
  auto i5 = st.classify(liquid, false);
  assert(!i5.is_null && near(i5.eta_i, 1.33f, 1e-5f) && near(i5.eta_t, 1.0f, 1e-5f));
  st.commit_transmission(liquid, false);
  assert(st.empty());

  // Verify end-to-end nested sphere Beer-Lambert attenuation in trace_path:
  // Outer glass sphere (r=2, prio=1, IOR=1.5), inner liquid sphere (r=1, prio=2, IOR=1.33).
  auto trace_nested = [&](Ray ray) -> PathHit {
    auto hit_sphere = [&](V c, float r, uint32_t id, const Params &mat) -> PathHit {
      PathHit h;
      const V oc = ray.o - c;
      const float b = dot(oc, ray.d);
      const float disc = b * b - (dot(oc, oc) - r * r);
      if (disc < 0.f)
        return h;
      const float sqd = std::sqrt(disc);
      float t = -b - sqd;
      if (t <= eps)
        t = -b + sqd;
      if (t <= eps)
        return h;
      h.hit = true;
      h.t = t;
      h.position = ray.at(t);
      h.geo_normal = unit(h.position - c);
      h.shading_normal = h.geo_normal;
      h.instance_id = id;
      h.material_id = id;
      h.material = mat;
      return h;
    };
    Params g = glass_p;
    g.specular_roughness = 0.0f;
    Params l = liquid_p;
    l.specular_roughness = 0.0f;
    PathHit h_outer = hit_sphere({0, 0, 0}, 2.f, 1, g);
    PathHit h_inner = hit_sphere({0, 0, 0}, 1.f, 2, l);
    if (!h_outer.hit)
      return h_inner;
    if (!h_inner.hit)
      return h_outer;
    return h_outer.t < h_inner.t ? h_outer : h_inner;
  };

  // Straight central ray passes air->glass(1m)->liquid(2m)->glass(1m)->air against a backlight.
  // Backlight isolates pure transmitted Beer-Lambert energy from front-surface Fresnel reflection.
  // Expected RGB ~ glass_color^2 * liquid_color^2 * Fresnel_T = (0.474, 0.0516, 0.0091).
  V avg_trans{};
  constexpr int kRays = 256;
  for (int i = 0; i < kRays; ++i) {
    SobolSampler sampler(77u, 0u, uint32_t(i), 0u);
    auto aov = trace_path(Ray{{0.f, 0.f, -5.f}, {0.f, 0.f, 1.f}}, 12, sampler, trace_nested,
                          [](V d) { return d.z > 0.f ? V(1.f) : V(0.f); });
    avg_trans += aov.beauty;
  }
  avg_trans = avg_trans / float(kRays);
  std::cout << "Nested Beer-Lambert trans=(" << avg_trans.x << "," << avg_trans.y << ","
            << avg_trans.z << ")" << std::endl;
  assert(avg_trans.x > avg_trans.y * 4.f && avg_trans.y > avg_trans.z * 2.f);
  assert(avg_trans.x > 0.35f && avg_trans.x < 0.65f);
  std::cout << "PASS nested dielectrics & Beer-Lambert (trans=" << avg_trans.x << "," << avg_trans.y
            << "," << avg_trans.z << ")\n";
}

// 6. Random-walk SSS on a backlit slab: positive transmission, depends on subsurface_radius & color.
void test_sss_backlit_slab() {
  struct SlabHit {
    bool hit = false;
    float t = 0.f;
    V p{};
    V n{};
  };
  constexpr float kThickness = 1.0f;
  // Slab occupies z in [0, kThickness]
  auto trace_slab = [](Ray r) -> SlabHit {
    SlabHit h;
    if (std::abs(r.d.z) < 1e-6f)
      return h;
    const float t0 = (0.f - r.o.z) / r.d.z;
    const float t1 = (kThickness - r.o.z) / r.d.z;
    float t = 1e15f;
    V n{};
    if (t0 > eps && t0 < t) {
      t = t0;
      n = {0.f, 0.f, -1.f};
    }
    if (t1 > eps && t1 < t) {
      t = t1;
      n = {0.f, 0.f, 1.f};
    }
    if (t < 1e14f) {
      h.hit = true;
      h.t = t;
      h.p = r.at(t);
      h.n = n;
    }
    return h;
  };

  auto measure_backlit = [&](V color, float radius, float g) -> V {
    const SssCoefficients sss = compute_sss_coefficients(color, radius, g);
    V sum{};
    constexpr int kWalks = 4096;
    for (int i = 0; i < kWalks; ++i) {
      SobolSampler sampler(9001u, 1u, uint32_t(i), 0u);
      const SssExit ex =
          random_walk_sss({0.f, 0.f, kThickness}, {0.f, 0.f, -1.f}, {0.f, 0.f, -1.f}, sss, sampler,
                          64, trace_slab);
      if (ex.exited && ex.position.z < 0.01f) {
        sum += ex.throughput;
      }
    }
    return sum / float(kWalks);
  };

  const V skin_color{0.95f, 0.35f, 0.2f};
  const V small_r = measure_backlit(skin_color, 0.2f, 0.3f);
  const V large_r = measure_backlit(skin_color, 1.5f, 0.3f);

  assert(small_r.x > 0.f && large_r.x > small_r.x * 2.f);
  assert(large_r.x > large_r.y && large_r.y > large_r.z);
  std::cout << "PASS SSS backlit slab (r=0.2: " << small_r.x << "," << small_r.y << "," << small_r.z
            << " | r=1.5: " << large_r.x << "," << large_r.y << "," << large_r.z << ")\n";
}

// 7. Linear HDR unclamped mode (max_sample_luminance=0) vs clamped mode (max_sample_luminance=10)
//    and exact bit-identical multi-thread determinism (1 worker vs 4 workers).
void test_hdr_and_determinism() {
  constexpr float kEmitterRadiance = 250.f;

  auto scene_trace = [&](Ray r) -> PathHit {
    PathHit h;
    if (r.d.z > 0.f) {
      h.hit = true;
      h.t = 3.f;
      h.position = r.at(3.f);
      h.geo_normal = {0.f, 0.f, -1.f};
      h.shading_normal = h.geo_normal;
      h.instance_id = 42;
      h.material_id = 7;
      h.material.emission_color = {1.f, 0.8f, 0.6f};
      h.material.emission_luminance = kEmitterRadiance;
      h.material.base_color = V(0.f);
    }
    return h;
  };

  // Unclamped HDR mode: max_sample_luminance = 0.f
  aov::FilmConfig cfg_hdr;
  cfg_hdr.width = 16;
  cfg_hdr.height = 16;
  cfg_hdr.target_spp = 8;
  cfg_hdr.max_sample_luminance = 0.f;
  cfg_hdr.aovs = aov::kDenoiseAovMask;

  const auto run_hdr = [&](uint32_t workers) {
    return render_film(cfg_hdr, workers, 12345u, [&](uint32_t x, uint32_t y, uint32_t, const SobolSampler &s) {
      const float fx = (float(x) + s.next(10)) / float(cfg_hdr.width) - 0.5f;
      const float fy = (float(y) + s.next(11)) / float(cfg_hdr.height) - 0.5f;
      return trace_path(Ray{{0.f, 0.f, 0.f}, unit({fx, fy, 1.f})}, 4, s, scene_trace,
                        [](V) { return V(0.f); });
    });
  };

  const aov::Film f1 = run_hdr(1);
  const aov::Film f4 = run_hdr(4);
  const V c0 = f1.beauty(0);
  assert(near(c0.x, 250.f, 1e-3f));
  assert(near(c0.y, 200.f, 1e-3f));
  assert(near(c0.z, 150.f, 1e-3f));
  assert(f1.instance_id(0) == 42u);

  // Bit-for-bit determinism: 1 worker vs 4 workers
  assert(std::memcmp(f1.raw_beauty().data(), f4.raw_beauty().data(),
                     f1.raw_beauty().size() * sizeof(V)) == 0);
  assert(std::memcmp(f1.raw_depth().data(), f4.raw_depth().data(),
                     f1.raw_depth().size() * sizeof(float)) == 0);
  assert(std::memcmp(f1.raw_instance_ids().data(), f4.raw_instance_ids().data(),
                     f1.raw_instance_ids().size() * sizeof(uint32_t)) == 0);

  // Explicit clamp mode: max_sample_luminance = 10.f
  aov::FilmConfig cfg_clamp = cfg_hdr;
  cfg_clamp.max_sample_luminance = 10.f;
  const aov::Film fc =
      render_film(cfg_clamp, 2, 12345u, [&](uint32_t x, uint32_t y, uint32_t, const SobolSampler &s) {
        const float fx = (float(x) + s.next(10)) / float(cfg_clamp.width) - 0.5f;
        const float fy = (float(y) + s.next(11)) / float(cfg_clamp.height) - 0.5f;
        return trace_path(Ray{{0.f, 0.f, 0.f}, unit({fx, fy, 1.f})}, 4, s, scene_trace,
                          [](V) { return V(0.f); });
      });
  const V cc = fc.beauty(0);
  assert(near(cc.x, 10.f, 1e-4f));
  assert(near(cc.y, 8.f, 1e-4f));
  assert(near(cc.z, 6.f, 1e-4f));

  // Verify Sobol determinism with complex multi-bounce paths & 1 vs 4 workers
  auto complex_scene = [](Ray r) -> PathHit {
    PathHit h;
    if (r.o.y < 10.f && r.d.y < 0.f) {
      h.hit = true;
      h.t = max(0.01f, (0.f - r.o.y) / r.d.y);
      h.position = r.at(h.t);
      h.geo_normal = {0.f, 1.f, 0.f};
      h.shading_normal = h.geo_normal;
      h.instance_id = 1;
      h.material_id = 1;
      h.material.base_color = {0.8f, 0.3f, 0.2f};
      h.material.specular_roughness = 0.4f;
      h.material.coat_weight = 0.9f;
      h.material.sheen_weight = 0.3f;
    }
    return h;
  };
  auto run_complex = [&](uint32_t workers) {
    return render_film(cfg_hdr, workers, 999u, [&](uint32_t x, uint32_t y, uint32_t, const SobolSampler &s) {
      const float fx = (float(x) + s.next(10)) / float(cfg_hdr.width) - 0.5f;
      const float fy = (float(y) + s.next(11)) / float(cfg_hdr.height) - 0.5f;
      return trace_path(Ray{{0.f, 2.f, 0.f}, unit({fx, -0.4f + fy, 1.f})}, 6, s, complex_scene,
                        [](V d) { return V(0.5f + 0.5f * max(0.f, d.y), 0.7f, 1.f) * 3.f; });
    });
  };
  const aov::Film c1 = run_complex(1);
  const aov::Film c4 = run_complex(4);
  assert(std::memcmp(c1.raw_beauty().data(), c4.raw_beauty().data(),
                     c1.raw_beauty().size() * sizeof(V)) == 0);

  // Verify Sobol supports > 256 samples without throwing.
  const SobolSampler high_s(1u, 2u, 512u, 3u);
  const float hv = high_s.next(5);
  assert(hv >= 0.f && hv < 1.f);

  std::cout << "PASS HDR unclamped (" << c0.x << "," << c0.y << "," << c0.z << "), clamped ("
            << cc.x << "," << cc.y << "," << cc.z << ") and 1v4 bit-identical determinism\n";
}

} // namespace

int main() {
  test_white_furnace();
  test_clearcoat_layer_independence();
  test_reciprocity_and_pdf();
  test_thin_film();
  test_nested_dielectrics();
  test_sss_backlit_slab();
  test_hdr_and_determinism();
  std::cout << "PASS all OpenPBR physical transport checks\n";
  return 0;
}
