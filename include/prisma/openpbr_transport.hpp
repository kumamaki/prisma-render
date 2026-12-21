#pragma once
#include "aov.hpp"
#include "openpbr.hpp"
#include <array>
#include <atomic>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace prisma::openpbr {

// ---------- Deterministic pixel-independent scrambled Sobol sampler ----------

// Generates Owen/hash-scrambled base-2 Sobol coordinates indexed purely by
// (seed, pixel_index, sample_index, bounce, dim). Produces bit-identical results
// regardless of thread count, scheduling order, or sample count (no 256-sample cap).
class SobolSampler {
  uint32_t seed_ = 0;
  uint32_t pixel_ = 0;
  uint32_t sample_ = 0;
  uint32_t bounce_ = 0;

  static constexpr int kDeg[15] = {1, 2, 3, 3, 4, 4, 5, 5, 5, 5, 5, 5, 6, 6, 6};
  static constexpr uint32_t kPoly[15] = {0, 1, 1, 2, 1, 4, 2, 4, 7, 11, 13, 14, 1, 13, 16};
  static constexpr uint32_t kInit[15][6] = {
      {1},                    // d=1
      {1, 3},                 // d=2
      {1, 3, 1},              // d=3
      {1, 1, 1},              // d=4
      {1, 1, 3, 3},           // d=5
      {1, 3, 5, 13},          // d=6
      {1, 1, 5, 5, 17},       // d=7
      {1, 1, 5, 5, 5},        // d=8
      {1, 1, 7, 11, 19},      // d=9
      {1, 1, 5, 1, 1},        // d=10
      {1, 1, 1, 3, 11},       // d=11
      {1, 3, 5, 5, 31},       // d=12
      {1, 3, 3, 9, 7, 49},    // d=13
      {1, 1, 1, 15, 21, 21},  // d=14
      {1, 3, 1, 13, 27, 49}   // d=15
  };

  // Direction numbers for 16 Sobol dimensions (degree <= 6 primitive polynomials).
  static constexpr uint32_t direction(int dim, int bit) {
    // Dimension 0 is the Van der Corput radical inverse in base 2.
    if (dim == 0)
      return 1u << (31 - bit);
    const int idx = (dim - 1) % 15;
    const int deg = kDeg[idx];
    uint32_t v[32]{};
    for (int k = 0; k < deg; ++k)
      v[k] = kInit[idx][k] << (31 - k);
    for (int k = deg; k <= bit; ++k) {
      uint32_t x = v[k - deg] ^ (v[k - deg] >> deg);
      for (int j = 1; j < deg; ++j) {
        if ((kPoly[idx] >> (deg - j - 1)) & 1u)
          x ^= v[k - j];
      }
      v[k] = x;
    }
    return v[bit];
  }

  static uint32_t sobol_raw(uint32_t index, int dim) {
    uint32_t out = 0;
    for (int bit = 0; bit < 32 && index != 0; ++bit, index >>= 1) {
      if (index & 1u)
        out ^= direction(dim, bit);
    }
    return out;
  }

  // Burley-style nested hash scramble preserving prefix stratification.
  static uint32_t hash_reverse_bits(uint32_t x) {
    x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
    x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
    x = ((x >> 4) & 0x0f0f0f0fu) | ((x & 0x0f0f0f0fu) << 4);
    x = ((x >> 8) & 0x00ff00ffu) | ((x & 0x00ff00ffu) << 8);
    return (x >> 16) | (x << 16);
  }

  static uint32_t owen_scramble(uint32_t x, uint32_t seed) {
    x = hash_reverse_bits(x);
    x ^= x * 0x3d20adeau;
    x += seed;
    x *= (seed >> 16) | 1u;
    x ^= x * 0x05526c56u;
    x ^= x * 0x53a22864u;
    return hash_reverse_bits(x);
  }

public:
  SobolSampler(uint32_t seed, uint32_t pixel_index, uint32_t sample_index, uint32_t bounce = 0)
      : seed_(seed), pixel_(pixel_index), sample_(sample_index), bounce_(bounce) {}

  SobolSampler for_bounce(uint32_t bounce) const {
    return SobolSampler(seed_, pixel_, sample_, bounce);
  }

  float next(uint32_t dim) const {
    const uint32_t stream_seed =
        hash32(seed_ ^ (pixel_ * 0x9e3779b9u) ^ (bounce_ * 0x85ebca6bu) ^ (dim * 0xc2b2ae35u));
    const uint32_t raw = sobol_raw(sample_, int(dim % 16u));
    const uint32_t scrambled = owen_scramble(raw, stream_seed);
    return u01(scrambled);
  }
};

// ---------- Homogeneous participating medium & nested dielectrics ----------

inline V beer_lambert(V sigma_a, float distance) {
  if (distance <= 0.f || (sigma_a.x <= 0.f && sigma_a.y <= 0.f && sigma_a.z <= 0.f))
    return V(1.f);
  return {std::exp(-max(0.f, sigma_a.x) * distance), std::exp(-max(0.f, sigma_a.y) * distance),
          std::exp(-max(0.f, sigma_a.z) * distance)};
}

struct MediumEntry {
  uint32_t material_id = 0; // 0 reserved for background air
  int32_t priority = std::numeric_limits<int32_t>::min();
  float ior = 1.f;
  V sigma_a{}; // Beer-Lambert absorption coefficient (1 / scene unit)
  V sigma_s{}; // Homogeneous scattering coefficient (1 / scene unit)
  float g = 0.f; // Henyey-Greenstein anisotropy in (-0.99, 0.99)

  V sigma_t() const { return sigma_a + sigma_s; }
  bool is_vacuum() const { return material_id == 0; }
  bool has_scattering() const { return sigma_s.x > 0.f || sigma_s.y > 0.f || sigma_s.z > 0.f; }

  V transmittance(float distance) const { return beer_lambert(sigma_t(), distance); }

  static MediumEntry air() { return MediumEntry{}; }

  static MediumEntry from_material(uint32_t mat_id, const Params &p) {
    MediumEntry e;
    e.material_id = mat_id;
    e.priority = p.transmission_priority;
    e.ior = max(1.f, p.specular_ior);
    if (p.transmission_depth > 0.f) {
      const V c = vmax(V(1e-4f), clamp01(p.transmission_color));
      const float inv_d = 1.f / p.transmission_depth;
      e.sigma_a = {-std::log(c.x) * inv_d, -std::log(c.y) * inv_d, -std::log(c.z) * inv_d};
      e.sigma_s = vmax(V(0.f), p.transmission_scatter) * inv_d;
      e.sigma_a = e.sigma_a - e.sigma_s;
      // transmission_color sets total extinction. When scattering alone exceeds it, OpenPBR
      // lifts all channels together so absorption stays physical and keeps its hue.
      const float lowest = min(e.sigma_a.x, min(e.sigma_a.y, e.sigma_a.z));
      if (lowest < 0.f)
        e.sigma_a += V(-lowest);
      e.g = std::clamp(p.transmission_scatter_anisotropy, -0.95f, 0.95f);
    }
    return e;
  }
};

// Henyey-Greenstein phase function (normalized to 1 over the full sphere).
inline float hg_phase(float cos_theta, float g) {
  g = std::clamp(g, -0.99f, 0.99f);
  const float denom = max(1e-6f, 1.f + g * g - 2.f * g * cos_theta);
  return (1.f - g * g) / (4.f * pi * denom * std::sqrt(denom));
}

inline V sample_hg(V dir, float g, float u1, float u2, float &pdf) {
  g = std::clamp(g, -0.99f, 0.99f);
  float cos_t = 0.f;
  if (std::abs(g) < 1e-3f) {
    cos_t = 1.f - 2.f * sat(u1);
  } else {
    const float sqr = (1.f - g * g) / (1.f - g + 2.f * g * sat(u1));
    cos_t = std::clamp((1.f + g * g - sqr * sqr) / (2.f * g), -1.f, 1.f);
  }
  const float sin_t = std::sqrt(max(0.f, 1.f - cos_t * cos_t));
  const float phi = tau * u2;
  const V w = unit(dir);
  const V u = perp(w);
  const V v = cross(w, u);
  pdf = hg_phase(cos_t, g);
  return unit(u * (sin_t * std::cos(phi)) + v * (sin_t * std::sin(phi)) + w * cos_t);
}

// Fixed-capacity priority-based nested dielectric stack (Schmidt & Budge / Cycles / PBRT).
// Supports air -> glass -> liquid -> air bubble transitions and suppresses overlapping
// lower-priority false interfaces without heap allocations.
class MediumStack {
public:
  static constexpr size_t kMaxEntries = 16;

private:
  std::array<MediumEntry, kMaxEntries> entries_{};
  size_t count_ = 0;

  // Returns index of highest-priority active entry, or kMaxEntries if stack is empty (air).
  // Ties break in favor of the most recently entered entry.
  size_t winner_index(size_t skip = kMaxEntries) const {
    size_t best = kMaxEntries;
    int32_t best_prio = std::numeric_limits<int32_t>::min();
    for (size_t i = 0; i < count_; ++i) {
      if (i == skip)
        continue;
      if (best == kMaxEntries || entries_[i].priority >= best_prio) {
        best = i;
        best_prio = entries_[i].priority;
      }
    }
    return best;
  }

  size_t find_material(uint32_t material_id) const {
    for (size_t i = count_; i > 0; --i) {
      if (entries_[i - 1].material_id == material_id)
        return i - 1;
    }
    return kMaxEntries;
  }

public:
  struct Interface {
    bool is_null = false; // True when hidden inside a higher-priority medium
    float eta_i = 1.f;
    float eta_t = 1.f;
    MediumEntry inside_active{};
    MediumEntry outside_active{};
  };

  size_t size() const { return count_; }
  bool empty() const { return count_ == 0; }
  void clear() { count_ = 0; }

  MediumEntry active() const {
    const size_t idx = winner_index();
    return idx == kMaxEntries ? MediumEntry::air() : entries_[idx];
  }

  // Classifies an interface hit WITHOUT mutating the stack.
  Interface classify(const MediumEntry &boundary, bool entering) const {
    Interface info;
    const size_t curr_idx = winner_index();
    const MediumEntry curr = curr_idx == kMaxEntries ? MediumEntry::air() : entries_[curr_idx];
    info.eta_i = curr.ior;
    info.outside_active = curr;

    if (entering) {
      // A newly entered medium wins if its priority >= current active priority.
      if (curr_idx != kMaxEntries && boundary.priority < curr.priority) {
        info.is_null = true;
        info.eta_t = curr.ior;
        info.inside_active = curr;
      } else {
        info.is_null = false;
        info.eta_t = boundary.ior;
        info.inside_active = boundary;
      }
      return info;
    }

    // Exiting: find the matching material entry in the stack.
    const size_t match = find_material(boundary.material_id);
    if (match == kMaxEntries) {
      // Unmatched exit (e.g. ray started inside geometry); treat as null to avoid inverted IOR.
      info.is_null = true;
      info.eta_t = curr.ior;
      info.inside_active = curr;
      return info;
    }
    if (match != curr_idx) {
      // Exiting a lower-priority medium buried inside a higher-priority one.
      info.is_null = true;
      info.eta_t = curr.ior;
      info.inside_active = curr;
      return info;
    }
    const size_t next_idx = winner_index(match);
    const MediumEntry next = next_idx == kMaxEntries ? MediumEntry::air() : entries_[next_idx];
    info.is_null = false;
    info.eta_t = next.ior;
    info.inside_active = next;
    return info;
  }

  // Mutates stack when a ray transmits across the boundary (never call on reflection).
  void commit_transmission(const MediumEntry &boundary, bool entering) {
    if (entering) {
      if (count_ < kMaxEntries)
        entries_[count_++] = boundary;
      return;
    }
    const size_t match = find_material(boundary.material_id);
    if (match == kMaxEntries)
      return;
    for (size_t i = match + 1; i < count_; ++i)
      entries_[i - 1] = entries_[i];
    --count_;
  }
};

// ---------- Subsurface scattering (random-walk with Henyey-Greenstein) ----------

struct SssCoefficients {
  V sigma_t{};
  V sigma_s{};
  float g = 0.f;
};

// Maps OpenPBR subsurface_color, subsurface_radius, and subsurface_anisotropy to
// physically valid extinction/scattering coefficients (sigma_s <= sigma_t).
inline SssCoefficients compute_sss_coefficients(V color, float radius, float anisotropy) {
  const V a = clamp01(color);
  const float r = max(1e-4f, radius);
  // Higher albedo penetrates farther (Burley/Cycles-inspired mapping); zero color absorbs immediately.
  const V mfp = vmax(V(1e-4f), (V(0.2f) + a * 0.8f) * r);
  const V sigma_t = V(1.f) / mfp;
  // Single-scattering albedo polynomial mapping diffuse color -> scattering probability.
  auto single_scatter = [](float c) {
    c = sat(c);
    return std::clamp(1.f - std::exp(-5.09406f * c + 2.61188f * c * c - 4.31805f * c * c * c), 0.f,
                      0.995f);
  };
  const V alpha{single_scatter(a.x), single_scatter(a.y), single_scatter(a.z)};
  return {sigma_t, sigma_t * alpha, std::clamp(anisotropy, -0.95f, 0.95f)};
}

struct SssExit {
  bool exited = false;
  V position{};
  V outward_normal{};
  V direction{};
  V throughput{}; // Accumulated RGB transmittance / scatter weight
  int steps = 0;
};

// Performs a deterministic random walk inside a closed volume.
// trace_fn(Ray r) -> Hit-like struct with fields { bool hit; float t; V p; V n; }
template <class TraceFn>
inline SssExit random_walk_sss(V entry_p, V inward_normal, V initial_dir, const SssCoefficients &sss,
                               const SobolSampler &base_sampler, int max_steps, TraceFn &&trace_fn) {
  SssExit out;
  V p = entry_p + unit(inward_normal) * (4.f * eps);
  V d = unit(initial_dir);
  V beta(1.f);

  for (int step = 0; step < max_steps; ++step) {
    out.steps = step + 1;
    const SobolSampler s = base_sampler.for_bounce(uint32_t(100 + step));
    const int ch = min(2, int(s.next(0) * 3.f));
    const float st_c = max(1e-6f, sss.sigma_t[ch]);
    const float u_dist = sat(s.next(1));
    const float t_sample = -std::log(max(1e-7f, 1.f - u_dist)) / st_c;

    const auto hit = trace_fn(Ray{p, d});
    if (!hit.hit) {
      // Escaped into open air without hitting an exit boundary.
      return out;
    }

    if (hit.t <= t_sample) {
      // Reached surface boundary: transmit exit weight using channel-MIS PDF.
      const V tr = beer_lambert(sss.sigma_t, hit.t);
      const float pdf = max(1e-12f, (tr.x + tr.y + tr.z) * (1.f / 3.f));
      beta = beta * (tr / pdf);
      out.exited = true;
      out.position = hit.p;
      out.outward_normal = dot(hit.n, d) > 0.f ? unit(hit.n) : unit(-hit.n);
      out.direction = d;
      out.throughput = beta;
      return out;
    }

    // Scatter inside volume at t_sample.
    const V tr = beer_lambert(sss.sigma_t, t_sample);
    const V pdf_vec = sss.sigma_t * tr;
    const float pdf = max(1e-12f, (pdf_vec.x + pdf_vec.y + pdf_vec.z) * (1.f / 3.f));
    beta = beta * ((tr * sss.sigma_s) / pdf);

    p = p + d * t_sample;
    float phase_pdf = 0.f;
    d = sample_hg(d, sss.g, s.next(2), s.next(3), phase_pdf);

    if (step >= 4) {
      const float q = std::clamp(max_comp(beta), 0.1f, 0.95f);
      if (s.next(4) >= q)
        return out;
      beta = beta / q;
    }
  }
  return out;
}

// ---------- Deterministic multi-threaded linear Film integration ----------

namespace detail {
template <class RowFn> inline void parallel_rows(uint32_t height, uint32_t workers, RowFn &&fn) {
  workers = max(1u, min(height, workers));
  if (workers == 1u) {
    for (uint32_t y = 0; y < height; ++y)
      fn(y);
    return;
  }
  std::atomic<uint32_t> next_row{0};
  std::exception_ptr failure;
  std::mutex err_mtx;
  auto work = [&] {
    try {
      for (;;) {
        const uint32_t y = next_row.fetch_add(1u, std::memory_order_relaxed);
        if (y >= height)
          break;
        fn(y);
      }
    } catch (...) {
      next_row.store(height, std::memory_order_relaxed);
      std::lock_guard<std::mutex> lock(err_mtx);
      if (!failure)
        failure = std::current_exception();
    }
  };
  std::vector<std::jthread> pool;
  pool.reserve(workers - 1u);
  for (uint32_t i = 1; i < workers; ++i)
    pool.emplace_back(work);
  work();
  for (auto &t : pool)
    t.join();
  if (failure)
    std::rethrow_exception(failure);
}
} // namespace detail

// Integrates a pixel shader into prisma::aov::Film with deterministic per-pixel Sobol samples.
// Respects FilmConfig::max_sample_luminance strictly:
//   <= 0.f : true linear HDR mode (NO clamp at 10.0)
//   >  0.f : explicit peak-channel clamp preserving chromaticity
// Thread-safe and bit-identical across any worker count.
template <class SampleFn>
inline prisma::aov::Film render_film(const prisma::aov::FilmConfig &cfg, uint32_t workers,
                                     uint32_t seed, SampleFn &&shade_sample) {
  if (!cfg.validate())
    throw std::invalid_argument("invalid FilmConfig for OpenPBR transport");
  prisma::aov::Film film(cfg);
  const uint32_t w = cfg.width;
  const uint32_t h = cfg.height;
  const uint32_t spp = cfg.target_spp;

  detail::parallel_rows(h, workers, [&](uint32_t y) {
    for (uint32_t x = 0; x < w; ++x) {
      const uint32_t idx = y * w + x;
      for (uint32_t s = 0; s < spp; ++s) {
        const SobolSampler sampler(seed, idx, s, 0u);
        const prisma::aov::AovSample aov = shade_sample(x, y, s, sampler);
        film.add_sample(size_t(idx), aov);
      }
    }
  });
  return film;
}

// ---------- Path-level helper integrating BSDF + MediumStack + Volume + HDR ----------

struct PathHit {
  bool hit = false;
  float t = 1e15f;
  V position{};
  V geo_normal{};
  V shading_normal{};
  V tangent{1.f, 0.f, 0.f};
  uint32_t instance_id = 0;
  uint32_t material_id = 0;
  Params material{};
};

// Generic OpenPBR path integrator supporting nested dielectrics, Beer-Lambert absorption,
// homogeneous volume scattering, clearcoat/sheen/thin-film BSDFs, and unclamped HDR radiance.
template <class SceneTrace, class EnvEval>
inline prisma::aov::AovSample trace_path(Ray ray, int max_bounces, const SobolSampler &root_sampler,
                                         SceneTrace &&scene_trace, EnvEval &&env_eval) {
  prisma::aov::AovSample aov;
  MediumStack media;
  V radiance{};
  V throughput(1.f);
  bool first_hit = true;

  for (int bounce = 0; bounce <= max_bounces; ++bounce) {
    const SobolSampler s = root_sampler.for_bounce(uint32_t(bounce));
    const PathHit h = scene_trace(ray);
    const MediumEntry active = media.active();

    // Homogeneous volume scattering step along the active medium segment.
    if (active.has_scattering() && bounce < max_bounces) {
      const int ch = min(2, int(s.next(0) * 3.f));
      const V st = active.sigma_t();
      const float st_c = max(1e-6f, st[ch]);
      const float t_max = h.hit ? h.t : 1e12f;
      const float t_m = -std::log(max(1e-7f, 1.f - sat(s.next(1)))) / st_c;
      if (t_m < t_max) {
        const V tr = beer_lambert(st, t_m);
        const V pdf_v = st * tr;
        const float pdf = max(1e-12f, (pdf_v.x + pdf_v.y + pdf_v.z) * (1.f / 3.f));
        throughput = throughput * ((tr * active.sigma_s) / pdf);
        float phase_pdf = 0.f;
        const V next_d = sample_hg(ray.d, active.g, s.next(2), s.next(3), phase_pdf);
        ray = {ray.at(t_m), next_d};
        continue;
      }
      if (h.hit) {
        const V tr = beer_lambert(st, h.t);
        const float pdf = max(1e-12f, (tr.x + tr.y + tr.z) * (1.f / 3.f));
        throughput = throughput * (tr / pdf);
      }
    } else if (h.hit) {
      // Deterministic Beer-Lambert attenuation when medium is purely absorbing.
      throughput = throughput * beer_lambert(active.sigma_a, h.t);
    }

    if (!h.hit) {
      radiance += throughput * env_eval(ray.d);
      break;
    }

    if (first_hit) {
      first_hit = false;
      aov.depth = h.t;
      aov.instance_id = h.instance_id;
      aov.geo_normal = h.geo_normal;
      aov.shading_normal = h.shading_normal;
      aov.albedo = h.material.base_color * h.material.base_weight;
    }

    // Add emission WITHOUT clamping (HDR radiance preserved).
    if (h.material.emission_luminance > 0.f) {
      radiance += throughput * (h.material.emission_color * h.material.emission_luminance);
    }

    if (bounce == max_bounces)
      break;

    const bool entering = dot(ray.d, h.geo_normal) < 0.f;
    V g = entering ? unit(h.geo_normal) : unit(-h.geo_normal);
    V n = dot(h.shading_normal, g) > 0.f ? unit(h.shading_normal) : g;
    if (dot(ray.d, n) >= 0.f)
      n = g;

    const bool is_dielectric_boundary =
        h.material.transmission_weight > 0.f && h.material.metalness < 1.f;
    MediumEntry boundary = MediumEntry::from_material(h.material_id, h.material);

    if (is_dielectric_boundary) {
      const MediumStack::Interface iface = media.classify(boundary, entering);
      if (iface.is_null) {
        // Hidden lower-priority boundary inside a higher-priority medium: pass straight through.
        media.commit_transmission(boundary, entering);
        ray = {h.position - g * (3.f * eps), ray.d};
        continue;
      }
      Params local_mat = h.material;
      local_mat.specular_ior = iface.eta_t;
      BSDF bsdf(local_mat, n, h.tangent, -ray.d, iface.eta_i);
      const SampleResult sr = bsdf.sample(s.next(4), s.next(5), s.next(6));
      if (sr.pdf <= 1e-12f)
        break;
      throughput = throughput * (sr.value / sr.pdf);
      if (sr.is_transmission) {
        media.commit_transmission(boundary, entering);
        ray = {h.position - g * (3.f * eps), sr.wi};
      } else {
        ray = {h.position + g * (3.f * eps), sr.wi};
      }
    } else {
      BSDF bsdf(h.material, n, h.tangent, -ray.d, active.ior);
      const SampleResult sr = bsdf.sample(s.next(4), s.next(5), s.next(6));
      if (sr.pdf <= 1e-12f)
        break;
      throughput = throughput * (sr.value / sr.pdf);
      ray = {h.position + g * (3.f * eps), sr.wi};
    }

    if (bounce >= 3) {
      const float survive = std::clamp(max_comp(throughput), 0.1f, 0.95f);
      if (s.next(7) >= survive)
        break;
      throughput = throughput / survive;
    }
  }

  aov.beauty = radiance;
  return aov;
}

} // namespace prisma::openpbr
