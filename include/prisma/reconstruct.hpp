#pragma once
#include "aov.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#if defined(PRISMA_ENABLE_OIDN) && __has_include(<OpenImageDenoise/oidn.h>)
#include <OpenImageDenoise/oidn.h>
#define PRISMA_HAS_OIDN_API 1
#else
#define PRISMA_HAS_OIDN_API 0
#endif

namespace prisma::reconstruct {

inline float luma(V c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }

// Flat AOV snapshot for spatial A-Trous filtering, temporal reprojection, and OIDN bridging.
// Motion vector convention: forward screen-space displacement in pixels (curr_xy - prev_xy),
// so the previous frame coordinate for pixel (x, y) is (x - motion.x, y - motion.y).
struct FrameBuffers {
  uint32_t width = 0;
  uint32_t height = 0;
  std::vector<V> beauty;
  std::vector<V> albedo;
  std::vector<V> normal;
  std::vector<V> geo_normal;
  std::vector<float> depth;
  std::vector<aov::Vec2f> motion;
  std::vector<uint32_t> instance_id;
  std::vector<uint32_t> samples;
  std::vector<float> variance;

  size_t pixel_count() const { return size_t(width) * size_t(height); }

  bool has_albedo() const { return albedo.size() == pixel_count(); }
  bool has_normal() const { return normal.size() == pixel_count(); }
  bool has_geo_normal() const { return geo_normal.size() == pixel_count(); }
  bool has_depth() const { return depth.size() == pixel_count(); }
  bool has_motion() const { return motion.size() == pixel_count(); }
  bool has_instance_id() const { return instance_id.size() == pixel_count(); }
  bool has_samples() const { return samples.size() == pixel_count(); }
  bool has_variance() const { return variance.size() == pixel_count(); }

  bool validate() const {
    if (width < 1 || height < 1)
      return false;
    const size_t n = pixel_count();
    if (beauty.size() != n)
      return false;
    if (!albedo.empty() && albedo.size() != n)
      return false;
    if (!normal.empty() && normal.size() != n)
      return false;
    if (!geo_normal.empty() && geo_normal.size() != n)
      return false;
    if (!depth.empty() && depth.size() != n)
      return false;
    if (!motion.empty() && motion.size() != n)
      return false;
    if (!instance_id.empty() && instance_id.size() != n)
      return false;
    if (!samples.empty() && samples.size() != n)
      return false;
    if (!variance.empty() && variance.size() != n)
      return false;
    return true;
  }
};

inline FrameBuffers extract_frame(const aov::Film &film, bool apply_exposure = false) {
  FrameBuffers fb;
  fb.width = film.width();
  fb.height = film.height();
  const size_t n = film.pixel_count();
  fb.beauty = film.resolve_beauty(apply_exposure);
  if (film.has(aov::Aov::Albedo)) {
    fb.albedo.resize(n);
    for (size_t i = 0; i < n; ++i)
      fb.albedo[i] = film.albedo(i);
  }
  if (film.has(aov::Aov::ShadingNormal)) {
    fb.normal.resize(n);
    for (size_t i = 0; i < n; ++i)
      fb.normal[i] = film.shading_normal(i);
  }
  if (film.has(aov::Aov::GeoNormal)) {
    fb.geo_normal.resize(n);
    for (size_t i = 0; i < n; ++i)
      fb.geo_normal[i] = film.geo_normal(i);
  }
  if (film.has(aov::Aov::Depth)) {
    fb.depth.resize(n);
    for (size_t i = 0; i < n; ++i)
      fb.depth[i] = film.depth(i);
  }
  if (film.has(aov::Aov::MotionVector)) {
    fb.motion.resize(n);
    for (size_t i = 0; i < n; ++i)
      fb.motion[i] = film.motion_vector(i);
  }
  if (film.has(aov::Aov::InstanceId)) {
    fb.instance_id.resize(n);
    for (size_t i = 0; i < n; ++i)
      fb.instance_id[i] = film.instance_id(i);
  }
  if (film.has(aov::Aov::SampleCount)) {
    fb.samples.resize(n);
    for (size_t i = 0; i < n; ++i)
      fb.samples[i] = film.sample_count(i);
  }
  if (film.has(aov::Aov::Variance)) {
    fb.variance.resize(n);
    for (size_t i = 0; i < n; ++i)
      fb.variance[i] = film.variance(i);
  }
  return fb;
}

namespace detail {

template <class RowFn> inline void parallel_rows(uint32_t height, int workers, RowFn &&fn) {
  const int w = std::max(1, std::min(workers, int(height)));
  if (w == 1 || height <= 1) {
    for (uint32_t y = 0; y < height; ++y)
      fn(y);
    return;
  }
  std::atomic<uint32_t> next_row{0};
  std::exception_ptr failure;
  std::mutex err_mutex;
  auto worker = [&] {
    try {
      for (uint32_t y; (y = next_row.fetch_add(1, std::memory_order_relaxed)) < height;)
        fn(y);
    } catch (...) {
      next_row.store(height, std::memory_order_relaxed);
      std::lock_guard<std::mutex> lock(err_mutex);
      if (!failure)
        failure = std::current_exception();
    }
  };
  std::vector<std::jthread> pool;
  pool.reserve(size_t(w - 1));
  for (int i = 1; i < w; ++i)
    pool.emplace_back(worker);
  worker();
  for (auto &t : pool)
    t.join();
  if (failure)
    std::rethrow_exception(failure);
}

inline V safe_normalize(V n) {
  const float len = length(n);
  return len > 1e-6f ? (n / len) : V{0.f, 0.f, 0.f};
}

inline float normal_weight(V a, V b, float sigma_normal) {
  const float la = length(a);
  const float lb = length(b);
  if (la <= 1e-6f && lb <= 1e-6f)
    return 1.f;
  if (la <= 1e-6f || lb <= 1e-6f)
    return 0.f;
  const float nd = sat(dot(a / la, b / lb));
  return std::pow(nd, sigma_normal);
}

inline float depth_weight(float za, float zb, float grad_z, float step, float sigma_depth) {
  const bool sky_a = za <= 0.f;
  const bool sky_b = zb <= 0.f;
  if (sky_a && sky_b)
    return 1.f;
  if (sky_a != sky_b)
    return 0.f;
  const float denom = 1e-4f + sigma_depth * (0.015f * std::max(za, zb) + grad_z * step);
  return std::exp(-std::abs(za - zb) / denom);
}

inline std::vector<float> prefilter_variance_3x3(const FrameBuffers &fb,
                                                  const std::vector<float> &src_var,
                                                  bool respect_instance_id, float sigma_normal,
                                                  float sigma_depth, int workers) {
  const uint32_t w = fb.width;
  const uint32_t h = fb.height;
  const bool has_id = respect_instance_id && fb.has_instance_id();
  const bool has_n = fb.has_normal();
  const bool has_z = fb.has_depth();
  static constexpr float kGauss[3] = {1.f, 2.f, 1.f};

  std::vector<float> out(fb.pixel_count(), 0.f);
  parallel_rows(h, workers, [&](uint32_t y) {
    for (uint32_t x = 0; x < w; ++x) {
      const size_t i = size_t(y) * w + x;
      float sum = 0.f;
      float wsum = 0.f;
      for (int dy = -1; dy <= 1; ++dy) {
        const int ny = int(y) + dy;
        if (ny < 0 || ny >= int(h))
          continue;
        for (int dx = -1; dx <= 1; ++dx) {
          const int nx = int(x) + dx;
          if (nx < 0 || nx >= int(w))
            continue;
          const size_t j = size_t(ny) * w + size_t(nx);
          if (has_id && fb.instance_id[i] != fb.instance_id[j])
            continue;
          float weight = kGauss[dx + 1] * kGauss[dy + 1];
          if (has_n)
            weight *= normal_weight(fb.normal[i], fb.normal[j], std::min(sigma_normal, 32.f));
          if (has_z)
            weight *= depth_weight(fb.depth[i], fb.depth[j], 0.0f, 1.0f, sigma_depth * 2.0f);
          sum += weight * std::max(0.f, src_var[j]);
          wsum += weight;
        }
      }
      out[i] = wsum > 1e-8f ? (sum / wsum) : std::max(0.f, src_var[i]);
    }
  });
  return out;
}

inline std::vector<float> estimate_spatial_variance(const std::vector<V> &color, uint32_t w,
                                                    uint32_t h,
                                                    const std::vector<uint32_t> &instance_id) {
  const bool has_id = instance_id.size() == size_t(w) * size_t(h);
  std::vector<float> var(size_t(w) * size_t(h), 0.f);
  for (uint32_t y = 0; y < h; ++y) {
    for (uint32_t x = 0; x < w; ++x) {
      const size_t i = size_t(y) * w + x;
      float m1 = 0.f, m2 = 0.f, cnt = 0.f;
      for (int dy = -1; dy <= 1; ++dy) {
        const int ny = int(y) + dy;
        if (ny < 0 || ny >= int(h))
          continue;
        for (int dx = -1; dx <= 1; ++dx) {
          const int nx = int(x) + dx;
          if (nx < 0 || nx >= int(w))
            continue;
          const size_t j = size_t(ny) * w + size_t(nx);
          if (has_id && instance_id[i] != instance_id[j])
            continue;
          const float lum = luma(color[j]);
          m1 += lum;
          m2 += lum * lum;
          cnt += 1.f;
        }
      }
      if (cnt >= 2.f) {
        const float mean = m1 / cnt;
        var[i] = std::max(0.f, m2 / cnt - mean * mean);
      }
    }
  }
  return var;
}

inline V safe_demodulate(V color, V albedo, float eps = 1e-3f) {
  return {albedo.x > eps ? color.x / albedo.x : color.x,
          albedo.y > eps ? color.y / albedo.y : color.y,
          albedo.z > eps ? color.z / albedo.z : color.z};
}

inline V safe_remodulate(V irr, V albedo, float eps = 1e-3f) {
  return {albedo.x > eps ? irr.x * albedo.x : irr.x,
          albedo.y > eps ? irr.y * albedo.y : irr.y,
          albedo.z > eps ? irr.z * albedo.z : irr.z};
}

inline bool is_safe_path(const std::string &p) {
  return !p.empty() && p.find('\0') == std::string::npos;
}

} // namespace detail

// ---------- 1. Adaptive Sampling Controller ----------

struct AdaptiveConfig {
  uint32_t min_adaptive_spp = 8;
  uint32_t target_spp = 64;
  // Relative standard error threshold: sqrt(var / n) / max(luma, luma_floor).
  // <= 0 disables early stopping and runs target_spp uniformly.
  float adaptive_threshold = 0.02f;
  float luma_floor = 0.02f;
  uint32_t batch_spp = 4;
  // 0 = per-pixel stopping; > 0 = tile_size x tile_size shared stopping.
  uint32_t tile_size = 0;
  bool neighbor_dilation = true;
  int workers = 1;

  static AdaptiveConfig from_film_config(const aov::FilmConfig &cfg, uint32_t batch = 4,
                                         float floor_val = 0.02f, uint32_t tile = 0) {
    AdaptiveConfig out;
    out.min_adaptive_spp = cfg.min_adaptive_spp;
    out.target_spp = cfg.target_spp;
    out.adaptive_threshold = cfg.adaptive_threshold;
    out.luma_floor = floor_val;
    out.batch_spp = std::max(1u, batch);
    out.tile_size = tile;
    return out;
  }

  bool validate() const {
    if (target_spp < 1 || batch_spp < 1)
      return false;
    if (!std::isfinite(adaptive_threshold) || adaptive_threshold < 0.f)
      return false;
    if (!std::isfinite(luma_floor) || luma_floor <= 0.f)
      return false;
    if (adaptive_threshold > 0.f && min_adaptive_spp > target_spp)
      return false;
    return true;
  }
};

struct AdaptiveStats {
  uint64_t total_samples = 0;
  uint64_t uniform_budget = 0;
  uint64_t saved_samples = 0;
  double savings_ratio = 0.0;
  uint32_t converged_early_pixels = 0;
  uint32_t saturated_pixels = 0;
  float mean_rse = 0.f;
  float max_rse = 0.f;
};

class AdaptiveController {
  AdaptiveConfig config_{};

public:
  AdaptiveController() = default;

  explicit AdaptiveController(const AdaptiveConfig &cfg) : config_(cfg) {
    if (!config_.validate())
      throw std::invalid_argument("invalid AdaptiveConfig");
  }

  const AdaptiveConfig &config() const { return config_; }

  static float relative_std_error(float variance, uint32_t n, float mean_luma, float luma_floor) {
    if (n < 2)
      return std::numeric_limits<float>::infinity();
    const float safe_var = std::max(0.f, variance);
    const float std_err = std::sqrt(safe_var / float(n));
    return std_err / std::max(std::max(0.f, mean_luma), luma_floor);
  }

  float pixel_rse(const aov::Film &film, size_t index) const {
    return relative_std_error(film.variance(index), film.sample_count(index),
                              luma(film.beauty(index)), config_.luma_floor);
  }

  bool pixel_needs_more(const aov::Film &film, size_t index) const {
    const uint32_t n = film.sample_count(index);
    if (n >= config_.target_spp)
      return false;
    if (config_.adaptive_threshold <= 0.f)
      return true;
    if (n < config_.min_adaptive_spp)
      return true;
    return pixel_rse(film, index) > config_.adaptive_threshold;
  }

  std::vector<uint8_t> build_active_mask(const aov::Film &film) const {
    const uint32_t w = film.width();
    const uint32_t h = film.height();
    const size_t n = film.pixel_count();
    std::vector<uint8_t> active(n, 0u);

    for (size_t i = 0; i < n; ++i)
      active[i] = pixel_needs_more(film, i) ? 1u : 0u;

    if (config_.tile_size > 1 && config_.adaptive_threshold > 0.f) {
      const uint32_t ts = config_.tile_size;
      for (uint32_t ty = 0; ty < h; ty += ts) {
        const uint32_t y_end = std::min(h, ty + ts);
        for (uint32_t tx = 0; tx < w; tx += ts) {
          const uint32_t x_end = std::min(w, tx + ts);
          bool tile_active = false;
          for (uint32_t y = ty; y < y_end && !tile_active; ++y) {
            for (uint32_t x = tx; x < x_end; ++x) {
              if (active[size_t(y) * w + x]) {
                tile_active = true;
                break;
              }
            }
          }
          if (tile_active) {
            for (uint32_t y = ty; y < y_end; ++y) {
              for (uint32_t x = tx; x < x_end; ++x) {
                const size_t idx = size_t(y) * w + x;
                if (film.sample_count(idx) < config_.target_spp)
                  active[idx] = 1u;
              }
            }
          }
        }
      }
    }

    if (config_.neighbor_dilation && config_.adaptive_threshold > 0.f) {
      std::vector<uint8_t> dilated = active;
      for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
          const size_t i = size_t(y) * w + x;
          if (!active[i])
            continue;
          const auto mark = [&](uint32_t nx, uint32_t ny) {
            const size_t j = size_t(ny) * w + nx;
            if (film.sample_count(j) < config_.target_spp)
              dilated[j] = 1u;
          };
          if (x > 0)
            mark(x - 1, y);
          if (x + 1 < w)
            mark(x + 1, y);
          if (y > 0)
            mark(x, y - 1);
          if (y + 1 < h)
            mark(x, y + 1);
        }
      }
      active.swap(dilated);
    }

    return active;
  }

  // shade(uint32_t x, uint32_t y, uint32_t sample_index) -> prisma::aov::AovSample.
  // Because each pixel advances its own sample_index deterministically and rows are disjoint,
  // results are bit-identical regardless of thread count.
  template <class ShadeFn> AdaptiveStats run(aov::Film &film, ShadeFn &&shade) const {
    if (config_.adaptive_threshold > 0.f && !film.has(aov::Aov::Variance))
      throw std::invalid_argument("AdaptiveController requires Aov::Variance on Film");

    const uint32_t w = film.width();
    const uint32_t h = film.height();
    const size_t n = film.pixel_count();

    // Pilot pass (or full uniform pass if adaptive_threshold == 0).
    const uint32_t pilot =
        config_.adaptive_threshold > 0.f ? config_.min_adaptive_spp : config_.target_spp;
    detail::parallel_rows(h, config_.workers, [&](uint32_t y) {
      for (uint32_t x = 0; x < w; ++x) {
        const size_t idx = size_t(y) * w + x;
        while (film.sample_count(idx) < pilot) {
          const uint32_t sidx = film.sample_count(idx);
          film.add_sample(idx, shade(x, y, sidx));
        }
      }
    });

    // Adaptive refinement iterations.
    if (config_.adaptive_threshold > 0.f) {
      while (true) {
        const std::vector<uint8_t> active = build_active_mask(film);
        bool any_active = false;
        for (uint8_t flag : active) {
          if (flag) {
            any_active = true;
            break;
          }
        }
        if (!any_active)
          break;
        detail::parallel_rows(h, config_.workers, [&](uint32_t y) {
          for (uint32_t x = 0; x < w; ++x) {
            const size_t idx = size_t(y) * w + x;
            if (!active[idx])
              continue;
            const uint32_t cur = film.sample_count(idx);
            const uint32_t goal = std::min(config_.target_spp, cur + config_.batch_spp);
            for (uint32_t sidx = cur; sidx < goal; ++sidx)
              film.add_sample(idx, shade(x, y, sidx));
          }
        });
      }
    }

    AdaptiveStats stats;
    stats.uniform_budget = uint64_t(n) * uint64_t(config_.target_spp);
    double rse_sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const uint32_t cnt = film.sample_count(i);
      stats.total_samples += uint64_t(cnt);
      if (cnt < config_.target_spp)
        ++stats.converged_early_pixels;
      else
        ++stats.saturated_pixels;
      if (film.has(aov::Aov::Variance)) {
        const float r = pixel_rse(film, i);
        if (std::isfinite(r)) {
          rse_sum += double(r);
          stats.max_rse = std::max(stats.max_rse, r);
        }
      }
    }
    stats.saved_samples =
        stats.uniform_budget > stats.total_samples ? (stats.uniform_budget - stats.total_samples) : 0;
    stats.savings_ratio = stats.uniform_budget > 0
                              ? double(stats.saved_samples) / double(stats.uniform_budget)
                              : 0.0;
    stats.mean_rse = n > 0 ? float(rse_sum / double(n)) : 0.f;
    return stats;
  }
};

// ---------- 2. Guided A-Trous Spatial Denoiser ----------

struct AtrousConfig {
  int iterations = 4; // steps: 1, 2, 4, 8 for 4 iterations (valid range 1..6)
  float sigma_color = 4.0f;
  float sigma_color_min = 0.01f;
  float sigma_albedo = 0.12f;
  float sigma_normal = 128.0f;
  float sigma_depth = 1.0f;
  bool respect_instance_id = true;
  bool demodulate_albedo = false;
  bool use_variance_prefilter = true;
  int workers = 1;

  bool validate() const {
    return iterations >= 1 && iterations <= 6 && sigma_color > 0.f && sigma_color_min > 0.f &&
           sigma_albedo > 0.f && sigma_normal > 0.f && sigma_depth > 0.f;
  }
};

inline std::vector<V> denoise_atrous(const FrameBuffers &fb, const AtrousConfig &cfg = {}) {
  if (!fb.validate())
    throw std::invalid_argument("invalid FrameBuffers passed to denoise_atrous");
  if (!cfg.validate())
    throw std::invalid_argument("invalid AtrousConfig");

  const uint32_t w = fb.width;
  const uint32_t h = fb.height;
  const size_t n = fb.pixel_count();
  const bool has_albedo = fb.has_albedo();
  const bool has_normal = fb.has_normal();
  const bool has_depth = fb.has_depth();
  const bool has_id = cfg.respect_instance_id && fb.has_instance_id();
  const bool demod = cfg.demodulate_albedo && has_albedo;

  constexpr float kAlbedoEps = 1e-3f;
  std::vector<V> curr(n);
  for (size_t i = 0; i < n; ++i) {
    curr[i] = demod ? detail::safe_demodulate(fb.beauty[i], fb.albedo[i], kAlbedoEps)
                    : fb.beauty[i];
  }

  std::vector<float> var =
      fb.has_variance() ? fb.variance : detail::estimate_spatial_variance(curr, w, h, fb.instance_id);
  if (demod) {
    for (size_t i = 0; i < n; ++i) {
      const float al = std::max(kAlbedoEps, luma(fb.albedo[i]));
      var[i] = std::max(0.f, var[i]) / (al * al);
    }
  }

  // Estimate screen-space depth gradient for slope-tolerant depth edge stopping.
  std::vector<float> depth_grad(n, 0.f);
  if (has_depth) {
    for (uint32_t y = 0; y < h; ++y) {
      for (uint32_t x = 0; x < w; ++x) {
        const size_t i = size_t(y) * w + x;
        const float zc = fb.depth[i];
        float gx = 0.f, gy = 0.f;
        if (x + 1 < w && fb.depth[i + 1] > 0.f && zc > 0.f)
          gx = std::abs(fb.depth[i + 1] - zc);
        else if (x > 0 && fb.depth[i - 1] > 0.f && zc > 0.f)
          gx = std::abs(zc - fb.depth[i - 1]);
        if (y + 1 < h && fb.depth[i + w] > 0.f && zc > 0.f)
          gy = std::abs(fb.depth[i + w] - zc);
        else if (y > 0 && fb.depth[i - w] > 0.f && zc > 0.f)
          gy = std::abs(zc - fb.depth[i - w]);
        depth_grad[i] = std::max(gx, gy);
      }
    }
  }

  static constexpr float kKernel[5] = {1.f / 16.f, 4.f / 16.f, 6.f / 16.f, 4.f / 16.f, 1.f / 16.f};
  std::vector<V> next_color(n);
  std::vector<float> next_var(n);

  for (int iter = 0; iter < cfg.iterations; ++iter) {
    const int step = 1 << iter;
    const std::vector<float> guide_var =
        cfg.use_variance_prefilter
            ? detail::prefilter_variance_3x3(fb, var, cfg.respect_instance_id, cfg.sigma_normal,
                                             cfg.sigma_depth, cfg.workers)
            : var;

    detail::parallel_rows(h, cfg.workers, [&](uint32_t y) {
      for (uint32_t x = 0; x < w; ++x) {
        const size_t i = size_t(y) * w + x;
        const V c_p = curr[i];
        const float l_p = luma(c_p);
        const float phi_l = cfg.sigma_color * std::sqrt(std::max(0.f, guide_var[i])) +
                            cfg.sigma_color_min;
        const V a_p = has_albedo ? fb.albedo[i] : V{};
        const V n_p = has_normal ? fb.normal[i] : V{};
        const float z_p = has_depth ? fb.depth[i] : 0.f;
        const float gz = depth_grad[i];
        const uint32_t id_p = has_id ? fb.instance_id[i] : 0u;

        V sum_c{};
        float sum_v = 0.f;
        float sum_w = 0.f;

        for (int ky = -2; ky <= 2; ++ky) {
          const int qy = int(y) + ky * step;
          if (qy < 0 || qy >= int(h))
            continue;
          for (int kx = -2; kx <= 2; ++kx) {
            const int qx = int(x) + kx * step;
            if (qx < 0 || qx >= int(w))
              continue;
            const size_t j = size_t(qy) * w + size_t(qx);
            if (kx == 0 && ky == 0) {
              const float wk = kKernel[2] * kKernel[2];
              sum_c += c_p * wk;
              sum_v += wk * wk * std::max(0.f, var[i]);
              sum_w += wk;
              continue;
            }
            if (has_id && fb.instance_id[j] != id_p)
              continue;
            float weight = kKernel[kx + 2] * kKernel[ky + 2];
            if (has_normal)
              weight *= detail::normal_weight(n_p, fb.normal[j], cfg.sigma_normal);
            if (weight <= 1e-7f)
              continue;
            if (has_depth)
              weight *= detail::depth_weight(z_p, fb.depth[j], gz, float(step), cfg.sigma_depth);
            if (weight <= 1e-7f)
              continue;
            if (has_albedo && !demod) {
              const float da = length(a_p - fb.albedo[j]) / (1e-4f + cfg.sigma_albedo);
              weight *= std::exp(-da * da);
            }
            const float dl = std::abs(l_p - luma(curr[j])) / phi_l;
            weight *= std::exp(-dl);
            if (weight <= 1e-7f)
              continue;

            sum_c += curr[j] * weight;
            sum_v += weight * weight * std::max(0.f, var[j]);
            sum_w += weight;
          }
        }

        if (sum_w > 1e-8f) {
          next_color[i] = sum_c / sum_w;
          next_var[i] = sum_v / (sum_w * sum_w);
        } else {
          next_color[i] = c_p;
          next_var[i] = var[i];
        }
      }
    });

    curr.swap(next_color);
    var.swap(next_var);
  }

  if (demod) {
    for (size_t i = 0; i < n; ++i)
      curr[i] = detail::safe_remodulate(curr[i], fb.albedo[i], kAlbedoEps);
  }

  return curr;
}

// ---------- 3. SVGF-style Temporal Reprojection & Accumulation ----------

struct TemporalConfig {
  float alpha_min = 0.08f;            // steady-state exponential blend factor
  float max_history = 16.0f;          // maximum effective temporal sample count
  float depth_rel_threshold = 0.05f;  // disocclusion threshold on relative depth difference
  float normal_cos_threshold = 0.85f; // disocclusion threshold on dot(prev_n, curr_n) (~31.8 deg)
  float clamp_sigma = 1.75f;          // 3x3 neighborhood clamp radius (mean +/- k * sigma)
  float clamp_min_margin = 0.005f;    // small absolute margin to avoid flat-region clipping
  bool clamp_neighborhood = true;
  bool demodulate_albedo = true; // accumulate in irradiance domain when albedo AOV is present
  bool reject_luminance_outlier = true; // reset history on strong moving-shadow/light shifts
  float outlier_sigma = 3.5f;           // std-dev threshold using Welford variance AOV
  bool reject_instance_id = true;
  bool reject_depth = true;
  bool reject_normal = true;
  bool reset_on_resize = true;

  bool validate() const {
    return alpha_min > 0.f && alpha_min <= 1.f && max_history >= 1.f &&
           depth_rel_threshold > 0.f && normal_cos_threshold >= -1.f &&
           normal_cos_threshold <= 1.f && clamp_sigma >= 0.f && clamp_min_margin >= 0.f &&
           outlier_sigma > 0.f;
  }
};

struct TemporalStats {
  uint32_t valid_pixels = 0;
  uint32_t rejected_oob = 0;
  uint32_t rejected_id = 0;
  uint32_t rejected_depth = 0;
  uint32_t rejected_normal = 0;
  uint32_t clamped_pixels = 0;
  float mean_history = 0.f;
};

class TemporalAccumulator {
  TemporalConfig config_{};
  uint32_t width_ = 0;
  uint32_t height_ = 0;
  bool has_history_ = false;
  bool prev_demod_ = false;
  std::vector<V> prev_color_;
  std::vector<float> prev_m1_;
  std::vector<float> prev_m2_;
  std::vector<float> prev_history_;
  std::vector<float> prev_depth_;
  std::vector<V> prev_normal_;
  std::vector<uint32_t> prev_id_;

  bool tap_valid(size_t p_idx, size_t c_idx, const FrameBuffers &curr, bool has_id, bool has_depth,
                 bool has_normal, uint32_t &fail_id, uint32_t &fail_depth,
                 uint32_t &fail_normal) const {
    if (has_id && prev_id_.size() == prev_color_.size() &&
        prev_id_[p_idx] != curr.instance_id[c_idx]) {
      ++fail_id;
      return false;
    }
    if (has_depth && prev_depth_.size() == prev_color_.size()) {
      const float zp = prev_depth_[p_idx];
      const float zc = curr.depth[c_idx];
      const bool sky_p = zp <= 0.f;
      const bool sky_c = zc <= 0.f;
      if (sky_p != sky_c) {
        ++fail_depth;
        return false;
      }
      if (!sky_c) {
        const float rel = std::abs(zp - zc) / std::max(std::max(zp, zc), 1e-4f);
        if (rel > config_.depth_rel_threshold) {
          ++fail_depth;
          return false;
        }
      }
    }
    if (has_normal && prev_normal_.size() == prev_color_.size()) {
      const float lp = length(prev_normal_[p_idx]);
      const float lc = length(curr.normal[c_idx]);
      if ((lp <= 1e-6f) != (lc <= 1e-6f)) {
        ++fail_normal;
        return false;
      }
      if (lp > 1e-6f && lc > 1e-6f) {
        const float cos_a = dot(prev_normal_[p_idx] / lp, curr.normal[c_idx] / lc);
        if (cos_a < config_.normal_cos_threshold) {
          ++fail_normal;
          return false;
        }
      }
    }
    return true;
  }

public:
  TemporalAccumulator() = default;

  explicit TemporalAccumulator(const TemporalConfig &cfg) : config_(cfg) {
    if (!config_.validate())
      throw std::invalid_argument("invalid TemporalConfig");
  }

  const TemporalConfig &config() const { return config_; }
  bool has_history() const { return has_history_; }

  void reset() {
    has_history_ = false;
    prev_demod_ = false;
    width_ = height_ = 0;
    prev_color_.clear();
    prev_m1_.clear();
    prev_m2_.clear();
    prev_history_.clear();
    prev_depth_.clear();
    prev_normal_.clear();
    prev_id_.clear();
  }

  // Reproject and accumulate curr against previous state.
  // Returns a FrameBuffers carrying temporally accumulated beauty + updated variance,
  // ready to feed directly into denoise_atrous().
  FrameBuffers accumulate(const FrameBuffers &curr, TemporalStats *out_stats = nullptr) {
    if (!curr.validate())
      throw std::invalid_argument("invalid FrameBuffers passed to TemporalAccumulator");

    const uint32_t w = curr.width;
    const uint32_t h = curr.height;
    const size_t n = curr.pixel_count();
    const bool demod = config_.demodulate_albedo && curr.has_albedo();
    constexpr float kAlbedoEps = 1e-3f;

    if (has_history_ && (width_ != w || height_ != h || prev_demod_ != demod)) {
      if (config_.reset_on_resize)
        reset();
      else
        throw std::invalid_argument("TemporalAccumulator frame dimensions or demod mode changed");
    }

    // Build working signal in irradiance space when demodulating albedo (prevents texture smear
    // across bilinear reprojection taps), or directly in linear beauty space otherwise.
    std::vector<V> work_curr(n);
    std::vector<float> spatial_var;
    for (size_t i = 0; i < n; ++i) {
      work_curr[i] = demod ? detail::safe_demodulate(curr.beauty[i], curr.albedo[i], kAlbedoEps)
                           : curr.beauty[i];
    }
    if (curr.has_variance()) {
      spatial_var = curr.variance;
      if (demod) {
        for (size_t i = 0; i < n; ++i) {
          const float al = std::max(kAlbedoEps, luma(curr.albedo[i]));
          spatial_var[i] = std::max(0.f, spatial_var[i]) / (al * al);
        }
      }
    } else {
      spatial_var = detail::estimate_spatial_variance(work_curr, w, h, curr.instance_id);
    }

    FrameBuffers out = curr;
    out.variance.assign(n, 0.f);
    TemporalStats stats;

    if (!has_history_) {
      out.variance = curr.has_variance()
                         ? curr.variance
                         : detail::estimate_spatial_variance(curr.beauty, w, h, curr.instance_id);
      prev_color_ = work_curr;
      prev_m1_.resize(n);
      prev_m2_.resize(n);
      prev_history_.assign(n, 1.f);
      for (size_t i = 0; i < n; ++i) {
        const float lum = luma(work_curr[i]);
        prev_m1_[i] = lum;
        prev_m2_[i] = lum * lum;
      }
      prev_depth_ = curr.depth;
      prev_normal_ = curr.normal;
      prev_id_ = curr.instance_id;
      width_ = w;
      height_ = h;
      prev_demod_ = demod;
      has_history_ = true;
      stats.mean_history = 1.f;
      if (out_stats)
        *out_stats = stats;
      return out;
    }

    const bool has_mv = curr.has_motion();
    const bool has_id = config_.reject_instance_id && curr.has_instance_id();
    const bool has_depth = config_.reject_depth && curr.has_depth();
    const bool has_normal = config_.reject_normal && curr.has_normal();

    std::vector<V> new_color(n);
    std::vector<float> new_m1(n, 0.f);
    std::vector<float> new_m2(n, 0.f);
    std::vector<float> new_hist(n, 1.f);
    double hist_sum = 0.0;

    for (uint32_t y = 0; y < h; ++y) {
      for (uint32_t x = 0; x < w; ++x) {
        const size_t i = size_t(y) * w + x;
        const V c_curr = work_curr[i];
        const float lum_curr = luma(c_curr);

        const float mvx = has_mv ? curr.motion[i].x : 0.f;
        const float mvy = has_mv ? curr.motion[i].y : 0.f;
        const float px = float(x) - mvx;
        const float py = float(y) - mvy;

        bool valid = std::isfinite(px) && std::isfinite(py) && px >= 0.f &&
                     px <= float(w - 1) && py >= 0.f && py <= float(h - 1);

        V hist_c{};
        float hist_m1 = 0.f;
        float hist_m2 = 0.f;
        float hist_len = 0.f;

        if (!valid) {
          ++stats.rejected_oob;
        } else {
          const int x0 = int(std::floor(px));
          const int y0 = int(std::floor(py));
          const int x1 = std::min(x0 + 1, int(w - 1));
          const int y1 = std::min(y0 + 1, int(h - 1));
          const float fx = px - float(x0);
          const float fy = py - float(y0);

          const int tx[4] = {x0, x1, x0, x1};
          const int ty[4] = {y0, y0, y1, y1};
          const float tw[4] = {(1.f - fx) * (1.f - fy), fx * (1.f - fy), (1.f - fx) * fy, fx * fy};

          uint32_t fail_id = 0, fail_depth = 0, fail_normal = 0;
          float wsum = 0.f;
          for (int k = 0; k < 4; ++k) {
            if (tw[k] <= 1e-6f)
              continue;
            const size_t p_idx = size_t(ty[k]) * w + size_t(tx[k]);
            if (!tap_valid(p_idx, i, curr, has_id, has_depth, has_normal, fail_id, fail_depth,
                           fail_normal))
              continue;
            hist_c += prev_color_[p_idx] * tw[k];
            hist_m1 += prev_m1_[p_idx] * tw[k];
            hist_m2 += prev_m2_[p_idx] * tw[k];
            hist_len += prev_history_[p_idx] * tw[k];
            wsum += tw[k];
          }

          if (wsum > 1e-6f) {
            const float inv = 1.f / wsum;
            hist_c *= inv;
            hist_m1 *= inv;
            hist_m2 *= inv;
            hist_len *= inv;
          } else {
            valid = false;
            if (fail_id > 0)
              ++stats.rejected_id;
            else if (fail_depth > 0)
              ++stats.rejected_depth;
            else if (fail_normal > 0)
              ++stats.rejected_normal;
          }
        }

        if (!valid) {
          new_color[i] = c_curr;
          new_m1[i] = lum_curr;
          new_m2[i] = lum_curr * lum_curr;
          new_hist[i] = 1.f;
          out.variance[i] = spatial_var[i];
          hist_sum += 1.0;
          continue;
        }

        ++stats.valid_pixels;

        // Statistical check against per-pixel MC variance detects moving shadows / light shifts
        // that keep identical instance_id, depth, and normal (where 3x3 clamp boxes widen).
        if (config_.reject_luminance_outlier && curr.has_variance()) {
          const float spp_inv =
              curr.has_samples() && curr.samples[i] > 0u ? (1.f / float(curr.samples[i])) : 1.f;
          const float mc_std = std::sqrt(std::max(0.f, spatial_var[i]) * spp_inv);
          const float diff_lum = std::abs(luma(hist_c) - lum_curr);
          const float thresh =
              std::max(config_.outlier_sigma * mc_std, 0.12f * std::max(luma(hist_c), lum_curr));
          if (diff_lum > thresh && diff_lum > 0.05f) {
            new_color[i] = c_curr;
            new_m1[i] = lum_curr;
            new_m2[i] = lum_curr * lum_curr;
            new_hist[i] = 1.f;
            out.variance[i] = spatial_var[i];
            ++stats.clamped_pixels;
            hist_sum += 1.0;
            continue;
          }
        }

        if (config_.clamp_neighborhood) {
          V mean{};
          V m2{};
          float cnt = 0.f;
          for (int dy = -1; dy <= 1; ++dy) {
            const int ny = int(y) + dy;
            if (ny < 0 || ny >= int(h))
              continue;
            for (int dx = -1; dx <= 1; ++dx) {
              const int nx = int(x) + dx;
              if (nx < 0 || nx >= int(w))
                continue;
              const size_t j = size_t(ny) * w + size_t(nx);
              if (has_id && curr.instance_id[j] != curr.instance_id[i])
                continue;
              const V nc = work_curr[j];
              mean += nc;
              m2 += nc * nc;
              cnt += 1.f;
            }
          }
          if (cnt >= 1.f) {
            mean = mean / cnt;
            const V var_rgb = vmax(m2 / cnt - mean * mean, V(0.f));
            const V sigma{std::sqrt(var_rgb.x), std::sqrt(var_rgb.y), std::sqrt(var_rgb.z)};
            const V margin = sigma * config_.clamp_sigma + V(config_.clamp_min_margin);
            const V lo = vmax(mean - margin, V(0.f));
            const V hi = mean + margin;
            const V clamped{std::clamp(hist_c.x, lo.x, hi.x), std::clamp(hist_c.y, lo.y, hi.y),
                            std::clamp(hist_c.z, lo.z, hi.z)};
            const float clamp_dist = length(clamped - hist_c);
            if (clamp_dist > 1e-6f) {
              ++stats.clamped_pixels;
              // Detect real moving-shadow / lighting transitions (far outside the 3x3 noise box)
              // vs mild single-frame spikes, resetting history faster only on large shifts.
              const float rel_shift = clamp_dist / (0.04f + length(mean));
              if (rel_shift > 0.15f)
                hist_len = 0.f;
              else
                hist_len = std::min(hist_len, std::max(2.f, config_.max_history * 0.25f));
            }
            hist_c = clamped;
          }
        }

        const float updated_hist = std::min(hist_len + 1.f, config_.max_history);
        const float alpha = (hist_len <= 0.f) ? 1.f : std::max(config_.alpha_min, 1.f / updated_hist);
        new_color[i] = mix(hist_c, c_curr, alpha);
        new_m1[i] = mix(hist_m1, lum_curr, alpha);
        new_m2[i] = mix(hist_m2, lum_curr * lum_curr, alpha);
        new_hist[i] = updated_hist;
        hist_sum += double(updated_hist);

        const float temporal_var = std::max(0.f, new_m2[i] - new_m1[i] * new_m1[i]);
        // Short histories blend spatial variance so disocclusions still get filtered cleanly.
        const float spatial_blend = updated_hist < 4.f ? (1.f - updated_hist * 0.25f) : 0.f;
        out.variance[i] = mix(temporal_var, std::max(temporal_var, spatial_var[i]), spatial_blend);
      }
    }

    if (demod) {
      out.beauty.resize(n);
      for (size_t i = 0; i < n; ++i) {
        out.beauty[i] = detail::safe_remodulate(new_color[i], curr.albedo[i], kAlbedoEps);
        const float al = std::max(kAlbedoEps, luma(curr.albedo[i]));
        out.variance[i] *= (al * al);
      }
    } else {
      out.beauty = new_color;
    }
    prev_color_.swap(new_color);
    prev_m1_.swap(new_m1);
    prev_m2_.swap(new_m2);
    prev_history_.swap(new_hist);
    prev_depth_ = curr.depth;
    prev_normal_ = curr.normal;
    prev_id_ = curr.instance_id;

    stats.mean_history = n > 0 ? float(hist_sum / double(n)) : 0.f;
    if (out_stats)
      *out_stats = stats;
    return out;
  }
};

// ---------- 4. Optional OpenImageDenoise (OIDN) Bridge ----------

enum class DenoiseBackend { Atrous = 0, OidnCli = 1, OidnApi = 2 };

struct OidnConfig {
  bool prefer_oidn = true;
  bool fallback_to_atrous = true;
  bool hdr = true;
  std::string cli_path; // empty = search PATH for "oidnDenoise"
};

struct OidnProbe {
  bool api_compiled = PRISMA_HAS_OIDN_API != 0;
  bool cli_found = false;
  std::string cli_resolved_path;
  std::string message;
};

struct DenoiseResult {
  std::vector<V> color;
  DenoiseBackend backend_used = DenoiseBackend::Atrous;
  bool oidn_available = false;
  bool fell_back = false;
  std::string status_message;
};

namespace pfm {

inline void write_pfm(const std::string &path, uint32_t width, uint32_t height,
                      const std::vector<V> &rgb) {
  if (width < 1 || height < 1 || rgb.size() != size_t(width) * size_t(height))
    throw std::invalid_argument("invalid PFM dimensions");
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out)
    throw std::runtime_error("cannot open PFM for writing: " + path);
  // Little-endian RGB PFM header (-1.0). Rows stored bottom-to-top per PFM convention.
  out << "PF\n" << width << " " << height << "\n-1.0\n";
  std::vector<float> row(size_t(width) * 3u);
  for (uint32_t ry = 0; ry < height; ++ry) {
    const uint32_t y = height - 1u - ry;
    for (uint32_t x = 0; x < width; ++x) {
      const V c = rgb[size_t(y) * width + x];
      if (!std::isfinite(c.x + c.y + c.z))
        throw std::runtime_error("non-finite pixel in PFM write");
      row[size_t(x) * 3u + 0u] = c.x;
      row[size_t(x) * 3u + 1u] = c.y;
      row[size_t(x) * 3u + 2u] = c.z;
    }
    out.write(reinterpret_cast<const char *>(row.data()),
              static_cast<std::streamsize>(row.size() * sizeof(float)));
  }
  out.close();
  if (!out)
    throw std::runtime_error("failed writing PFM: " + path);
}

inline std::vector<V> read_pfm(const std::string &path, uint32_t expected_w, uint32_t expected_h) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot open PFM for reading: " + path);
  std::string magic;
  uint32_t w = 0, h = 0;
  float scale = 0.f;
  if (!(in >> magic >> w >> h >> scale))
    throw std::runtime_error("invalid PFM header: " + path);
  if (magic != "PF" || w != expected_w || h != expected_h || !std::isfinite(scale) ||
      scale == 0.f)
    throw std::runtime_error("PFM format or dimension mismatch: " + path);
  in.get(); // single whitespace separator after scale
  const bool swap_endian = scale > 0.f;
  std::vector<V> out(size_t(w) * size_t(h));
  std::vector<float> row(size_t(w) * 3u);
  for (uint32_t ry = 0; ry < h; ++ry) {
    in.read(reinterpret_cast<char *>(row.data()),
            static_cast<std::streamsize>(row.size() * sizeof(float)));
    if (!in)
      throw std::runtime_error("truncated PFM data: " + path);
    const uint32_t y = h - 1u - ry;
    for (uint32_t x = 0; x < w; ++x) {
      auto read_f = [&](size_t idx) {
        float v = row[idx];
        if (swap_endian) {
          uint32_t u = 0;
          std::memcpy(&u, &v, sizeof(u));
          u = ((u & 0x000000FFu) << 24) | ((u & 0x0000FF00u) << 8) | ((u & 0x00FF0000u) >> 8) |
              ((u & 0xFF000000u) >> 24);
          std::memcpy(&v, &u, sizeof(v));
        }
        return v;
      };
      const V c{read_f(size_t(x) * 3u + 0u), read_f(size_t(x) * 3u + 1u),
                read_f(size_t(x) * 3u + 2u)};
      if (!std::isfinite(c.x + c.y + c.z))
        throw std::runtime_error("non-finite pixel in PFM read");
      out[size_t(y) * w + x] = c;
    }
  }
  return out;
}

} // namespace pfm

class OidnBridge {
  static std::string find_executable_in_path(const std::string &name) {
#if defined(__unix__) || defined(__APPLE__)
    const char *env_path = std::getenv("PATH");
    if (!env_path || name.empty())
      return {};
    std::stringstream ss(env_path);
    std::string dir;
    while (std::getline(ss, dir, ':')) {
      if (dir.empty())
        dir = ".";
      std::filesystem::path candidate = std::filesystem::path(dir) / name;
      std::error_code ec;
      if (std::filesystem::is_regular_file(candidate, ec) &&
          ::access(candidate.c_str(), X_OK) == 0) {
        return candidate.string();
      }
    }
#else
    (void)name;
#endif
    return {};
  }

  static bool is_executable(const std::string &path) {
#if defined(__unix__) || defined(__APPLE__)
    std::error_code ec;
    return detail::is_safe_path(path) && std::filesystem::is_regular_file(path, ec) &&
           ::access(path.c_str(), X_OK) == 0;
#else
    (void)path;
    return false;
#endif
  }

  static bool run_cli(const std::string &exe, const std::vector<std::string> &args) {
#if defined(__unix__) || defined(__APPLE__)
    std::vector<char *> argv;
    argv.reserve(args.size() + 2);
    argv.push_back(const_cast<char *>(exe.c_str()));
    for (const auto &a : args)
      argv.push_back(const_cast<char *>(a.c_str()));
    argv.push_back(nullptr);

    pid_t pid = ::fork();
    if (pid < 0)
      return false;
    if (pid == 0) {
      int devnull = ::open("/dev/null", O_WRONLY);
      if (devnull >= 0) {
        ::dup2(devnull, STDOUT_FILENO);
        ::dup2(devnull, STDERR_FILENO);
        ::close(devnull);
      }
      ::execv(exe.c_str(), argv.data());
      ::_exit(127);
    }
    int status = 0;
    if (::waitpid(pid, &status, 0) < 0)
      return false;
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
#else
    (void)exe;
    (void)args;
    return false;
#endif
  }

  static bool try_oidn_cli(const std::string &exe, const FrameBuffers &fb, const OidnConfig &cfg,
                           std::vector<V> &out, std::string &err_msg) {
    namespace fs = std::filesystem;
    const std::string unique =
        "prisma-oidn-" + std::to_string(uint64_t(std::hash<std::thread::id>{}(
                             std::this_thread::get_id()))) +
        "-" + std::to_string(uint64_t(reinterpret_cast<uintptr_t>(&fb)));
    const fs::path tmp_dir = fs::temp_directory_path() / unique;
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);
    if (ec) {
      err_msg = "failed creating temp directory for OIDN CLI";
      return false;
    }

    auto cleanup = [&] {
      std::error_code cec;
      fs::remove_all(tmp_dir, cec);
    };

    try {
      const fs::path hdr_in = tmp_dir / "color.pfm";
      const fs::path hdr_out = tmp_dir / "out.pfm";
      const fs::path alb_in = tmp_dir / "albedo.pfm";
      const fs::path nrm_in = tmp_dir / "normal.pfm";

      pfm::write_pfm(hdr_in.string(), fb.width, fb.height, fb.beauty);
      std::vector<std::string> args = {cfg.hdr ? "--hdr" : "--ldr", hdr_in.string()};
      if (fb.has_albedo()) {
        pfm::write_pfm(alb_in.string(), fb.width, fb.height, fb.albedo);
        args.emplace_back("--alb");
        args.emplace_back(alb_in.string());
      }
      if (fb.has_normal()) {
        pfm::write_pfm(nrm_in.string(), fb.width, fb.height, fb.normal);
        args.emplace_back("--nrm");
        args.emplace_back(nrm_in.string());
      }
      args.emplace_back("-o");
      args.emplace_back(hdr_out.string());

      if (!run_cli(exe, args)) {
        err_msg = "oidnDenoise CLI failed or returned non-zero";
        cleanup();
        return false;
      }
      out = pfm::read_pfm(hdr_out.string(), fb.width, fb.height);
      cleanup();
      return true;
    } catch (const std::exception &e) {
      err_msg = std::string("OIDN CLI bridge error: ") + e.what();
      cleanup();
      return false;
    }
  }

#if PRISMA_HAS_OIDN_API
  static bool try_oidn_api(const FrameBuffers &fb, const OidnConfig &cfg, std::vector<V> &out,
                           std::string &err_msg) {
    OIDNDevice device = oidnNewDevice(OIDN_DEVICE_TYPE_DEFAULT);
    if (!device) {
      err_msg = "oidnNewDevice failed";
      return false;
    }
    oidnCommitDevice(device);
    const size_t n = fb.pixel_count();
    std::vector<float> color(n * 3u);
    for (size_t i = 0; i < n; ++i) {
      color[3u * i + 0u] = fb.beauty[i].x;
      color[3u * i + 1u] = fb.beauty[i].y;
      color[3u * i + 2u] = fb.beauty[i].z;
    }
    std::vector<float> albedo, normal;
    OIDNFilter filter = oidnNewFilter(device, "RT");
    oidnSetSharedFilterImage(filter, "color", color.data(), OIDN_FORMAT_FLOAT3, fb.width, fb.height,
                             0, 0, 0);
    if (fb.has_albedo()) {
      albedo.resize(n * 3u);
      for (size_t i = 0; i < n; ++i) {
        albedo[3u * i + 0u] = fb.albedo[i].x;
        albedo[3u * i + 1u] = fb.albedo[i].y;
        albedo[3u * i + 2u] = fb.albedo[i].z;
      }
      oidnSetSharedFilterImage(filter, "albedo", albedo.data(), OIDN_FORMAT_FLOAT3, fb.width,
                               fb.height, 0, 0, 0);
    }
    if (fb.has_normal()) {
      normal.resize(n * 3u);
      for (size_t i = 0; i < n; ++i) {
        normal[3u * i + 0u] = fb.normal[i].x;
        normal[3u * i + 1u] = fb.normal[i].y;
        normal[3u * i + 2u] = fb.normal[i].z;
      }
      oidnSetSharedFilterImage(filter, "normal", normal.data(), OIDN_FORMAT_FLOAT3, fb.width,
                               fb.height, 0, 0, 0);
    }
    std::vector<float> dst(n * 3u);
    oidnSetSharedFilterImage(filter, "output", dst.data(), OIDN_FORMAT_FLOAT3, fb.width, fb.height,
                             0, 0, 0);
    oidnSetFilterBool(filter, "hdr", cfg.hdr);
    oidnCommitFilter(filter);
    oidnExecuteFilter(filter);
    const char *oidn_err = nullptr;
    const bool ok = oidnGetDeviceError(device, &oidn_err) == OIDN_ERROR_NONE;
    if (!ok)
      err_msg = oidn_err ? oidn_err : "OIDN API execution failed";
    oidnReleaseFilter(filter);
    oidnReleaseDevice(device);
    if (!ok)
      return false;
    out.resize(n);
    for (size_t i = 0; i < n; ++i)
      out[i] = {dst[3u * i + 0u], dst[3u * i + 1u], dst[3u * i + 2u]};
    return true;
  }
#endif

public:
  static OidnProbe probe(const OidnConfig &cfg = {}) {
    OidnProbe info;
    if (!cfg.cli_path.empty()) {
      if (is_executable(cfg.cli_path)) {
        info.cli_found = true;
        info.cli_resolved_path = cfg.cli_path;
      } else {
        info.message = "configured oidnDenoise cli_path not executable: " + cfg.cli_path;
        return info;
      }
    } else {
      const std::string resolved = find_executable_in_path("oidnDenoise");
      if (!resolved.empty()) {
        info.cli_found = true;
        info.cli_resolved_path = resolved;
      }
    }
    if (info.api_compiled)
      info.message = "OIDN C API compiled in";
    else if (info.cli_found)
      info.message = "oidnDenoise CLI found at " + info.cli_resolved_path;
    else
      info.message = "OIDN unavailable (no C API compiled and oidnDenoise not found in PATH)";
    return info;
  }

  static DenoiseResult denoise(const FrameBuffers &fb, const AtrousConfig &atrous_cfg = {},
                               const OidnConfig &oidn_cfg = {}) {
    if (!fb.validate())
      throw std::invalid_argument("invalid FrameBuffers passed to OidnBridge::denoise");

    DenoiseResult res;
    if (!oidn_cfg.prefer_oidn) {
      res.color = denoise_atrous(fb, atrous_cfg);
      res.backend_used = DenoiseBackend::Atrous;
      res.status_message = "OIDN disabled by config; used built-in A-Trous denoiser";
      return res;
    }

    const OidnProbe info = probe(oidn_cfg);
    res.oidn_available = info.api_compiled || info.cli_found;
    std::string oidn_err;

#if PRISMA_HAS_OIDN_API
    if (try_oidn_api(fb, oidn_cfg, res.color, oidn_err)) {
      res.backend_used = DenoiseBackend::OidnApi;
      res.status_message = "denoised with OpenImageDenoise C API";
      return res;
    }
#endif

    if (info.cli_found) {
      if (try_oidn_cli(info.cli_resolved_path, fb, oidn_cfg, res.color, oidn_err)) {
        res.backend_used = DenoiseBackend::OidnCli;
        res.status_message = "denoised with oidnDenoise CLI (" + info.cli_resolved_path + ")";
        return res;
      }
    } else {
      oidn_err = info.message;
    }

    if (!oidn_cfg.fallback_to_atrous)
      throw std::runtime_error("OIDN unavailable or failed without fallback: " + oidn_err);

    res.color = denoise_atrous(fb, atrous_cfg);
    res.backend_used = DenoiseBackend::Atrous;
    res.fell_back = true;
    res.status_message = "fallback to built-in A-Trous denoiser: " + oidn_err;
    return res;
  }
};

} // namespace prisma::reconstruct
