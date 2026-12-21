#pragma once
#include "math.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace prisma::aov {

// Arbitrary Output Variables supported by Prisma Film and progressive accumulators.
enum class Aov : uint32_t {
  Beauty = 0,
  Albedo = 1,
  ShadingNormal = 2,
  GeoNormal = 3,
  Depth = 4,
  MotionVector = 5,
  InstanceId = 6,
  SampleCount = 7,
  Variance = 8,
  Count = 9
};

using AovMask = uint32_t;

constexpr AovMask aovBit(Aov a) { return 1u << static_cast<uint32_t>(a); }
constexpr bool hasAov(AovMask mask, Aov a) { return (mask & aovBit(a)) != 0u; }

constexpr AovMask kDefaultAovMask = aovBit(Aov::Beauty);
constexpr AovMask kAllAovMask = (1u << static_cast<uint32_t>(Aov::Count)) - 1u;
constexpr AovMask kDenoiseAovMask = aovBit(Aov::Beauty) | aovBit(Aov::Albedo) |
                                    aovBit(Aov::ShadingNormal) | aovBit(Aov::Depth) |
                                    aovBit(Aov::MotionVector) | aovBit(Aov::InstanceId) |
                                    aovBit(Aov::SampleCount) | aovBit(Aov::Variance);

struct Vec2f {
  float x = 0.f;
  float y = 0.f;
};

struct FilmConfig {
  uint32_t width = 512;
  uint32_t height = 512;
  uint32_t target_spp = 16;
  float exposure_ev = 0.f;
  // <= 0.f disables sample luminance clamping (true linear HDR mode).
  // > 0.f caps per-sample peak intensity while preserving chromaticity.
  float max_sample_luminance = 0.f;
  // <= 0.f disables adaptive sampling and takes target_spp everywhere.
  float adaptive_threshold = 0.f;
  uint32_t min_adaptive_spp = 8;
  AovMask aovs = kDefaultAovMask;
  bool denoise = false;

  bool validate() const {
    if (width < 1 || width > 8192 || height < 1 || height > 8192)
      return false;
    if (target_spp < 1 || target_spp > 65536)
      return false;
    if (!std::isfinite(exposure_ev) || !std::isfinite(max_sample_luminance) ||
        !std::isfinite(adaptive_threshold))
      return false;
    if (adaptive_threshold < 0.f)
      return false;
    if (adaptive_threshold > 0.f && min_adaptive_spp > target_spp)
      return false;
    return true;
  }

  V clamp_sample(V c) const {
    if (max_sample_luminance <= 0.f)
      return c;
    float peak = max(c.x, max(c.y, c.z));
    if (peak <= max_sample_luminance || peak <= 0.f)
      return c;
    return c * (max_sample_luminance / peak);
  }
};

struct AovSample {
  V beauty{};
  V albedo{};
  V shading_normal{};
  V geo_normal{};
  float depth = 0.f;
  Vec2f motion_vector{};
  uint32_t instance_id = 0; // 0 == kInvalidId (background / miss)
};

// Progressive linear film buffer storing only the channels requested by FilmConfig::aovs.
// Uses Welford's online algorithm per pixel for numerically stable luminance variance.
class Film {
  FilmConfig config_{};
  std::vector<V> beauty_;
  std::vector<V> albedo_;
  std::vector<V> shading_normal_;
  std::vector<V> geo_normal_;
  std::vector<float> depth_;
  std::vector<Vec2f> motion_;
  std::vector<uint32_t> instance_id_;
  std::vector<uint32_t> sample_count_;
  std::vector<float> luma_mean_;
  std::vector<float> luma_m2_;

  static float luminance(V c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; }

  static bool finite(V v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

  size_t check_index(size_t index) const {
    if (index >= pixel_count())
      throw std::out_of_range("film pixel index out of range");
    return index;
  }

  size_t check_xy(uint32_t x, uint32_t y) const {
    if (x >= config_.width || y >= config_.height)
      throw std::out_of_range("film pixel coordinate out of range");
    return size_t(y) * config_.width + x;
  }

  void allocate() {
    const size_t n = pixel_count();
    beauty_.assign(has(Aov::Beauty) ? n : 0, V{});
    albedo_.assign(has(Aov::Albedo) ? n : 0, V{});
    shading_normal_.assign(has(Aov::ShadingNormal) ? n : 0, V{});
    geo_normal_.assign(has(Aov::GeoNormal) ? n : 0, V{});
    depth_.assign(has(Aov::Depth) ? n : 0, 0.f);
    motion_.assign(has(Aov::MotionVector) ? n : 0, Vec2f{});
    instance_id_.assign(has(Aov::InstanceId) ? n : 0, 0u);
    // Track per-pixel sample count whenever any AOV needs averaging or first-hit tracking.
    const bool need_counts = has(Aov::SampleCount) || has(Aov::Beauty) || has(Aov::Albedo) ||
                             has(Aov::ShadingNormal) || has(Aov::GeoNormal) || has(Aov::Depth) ||
                             has(Aov::MotionVector) || has(Aov::InstanceId) || has(Aov::Variance);
    sample_count_.assign(need_counts ? n : 0, 0u);
    luma_mean_.assign(has(Aov::Variance) ? n : 0, 0.f);
    luma_m2_.assign(has(Aov::Variance) ? n : 0, 0.f);
  }

public:
  Film() = default;

  explicit Film(const FilmConfig &cfg) { resize(cfg); }

  void resize(const FilmConfig &cfg) {
    if (!cfg.validate())
      throw std::invalid_argument("invalid FilmConfig");
    config_ = cfg;
    allocate();
  }

  void clear() { allocate(); }

  const FilmConfig &config() const { return config_; }
  uint32_t width() const { return config_.width; }
  uint32_t height() const { return config_.height; }
  size_t pixel_count() const { return size_t(config_.width) * config_.height; }
  bool has(Aov a) const { return hasAov(config_.aovs, a); }

  void add_sample(uint32_t x, uint32_t y, const AovSample &s) { add_sample(check_xy(x, y), s); }

  void add_sample(size_t index, const AovSample &s) {
    check_index(index);
    // Validate every enabled channel before mutating sample_count_ or any pixel buffer.
    if (!finite(s.beauty))
      throw std::runtime_error("non-finite beauty sample");
    if (has(Aov::Albedo) && !finite(s.albedo))
      throw std::runtime_error("non-finite albedo sample");
    if (has(Aov::ShadingNormal) && !finite(s.shading_normal))
      throw std::runtime_error("non-finite shading normal sample");
    if (has(Aov::GeoNormal) && !finite(s.geo_normal))
      throw std::runtime_error("non-finite geometric normal sample");
    if (has(Aov::Depth) && !std::isfinite(s.depth))
      throw std::runtime_error("non-finite depth sample");
    if (has(Aov::MotionVector) &&
        (!std::isfinite(s.motion_vector.x) || !std::isfinite(s.motion_vector.y)))
      throw std::runtime_error("non-finite motion vector sample");

    const V b = config_.clamp_sample(s.beauty);

    uint32_t prev_n = 0;
    uint32_t next_n = 1;
    if (!sample_count_.empty()) {
      prev_n = sample_count_[index];
      next_n = prev_n + 1;
      sample_count_[index] = next_n;
    }

    if (has(Aov::Beauty))
      beauty_[index] += b;
    if (has(Aov::Albedo))
      albedo_[index] += s.albedo;
    if (has(Aov::ShadingNormal))
      shading_normal_[index] += s.shading_normal;
    if (has(Aov::GeoNormal))
      geo_normal_[index] += s.geo_normal;
    if (has(Aov::Depth))
      depth_[index] += s.depth;
    if (has(Aov::MotionVector)) {
      motion_[index].x += s.motion_vector.x;
      motion_[index].y += s.motion_vector.y;
    }
    // Instance ID uses the first sample deterministically (or latest if overwriting miss).
    if (has(Aov::InstanceId) && (prev_n == 0 || instance_id_[index] == 0))
      instance_id_[index] = s.instance_id;

    if (has(Aov::Variance)) {
      const float lum = luminance(b);
      const float delta = lum - luma_mean_[index];
      luma_mean_[index] += delta / float(next_n);
      const float delta2 = lum - luma_mean_[index];
      luma_m2_[index] += delta * delta2;
    }
  }

  uint32_t sample_count(size_t index) const {
    check_index(index);
    return sample_count_.empty() ? 0u : sample_count_[index];
  }

  V beauty(size_t index) const {
    check_index(index);
    if (!has(Aov::Beauty) || sample_count_[index] == 0)
      return {};
    return beauty_[index] / float(sample_count_[index]);
  }

  V albedo(size_t index) const {
    check_index(index);
    if (!has(Aov::Albedo) || sample_count_[index] == 0)
      return {};
    return albedo_[index] / float(sample_count_[index]);
  }

  V shading_normal(size_t index) const {
    check_index(index);
    if (!has(Aov::ShadingNormal) || sample_count_[index] == 0)
      return {};
    return shading_normal_[index] / float(sample_count_[index]);
  }

  V geo_normal(size_t index) const {
    check_index(index);
    if (!has(Aov::GeoNormal) || sample_count_[index] == 0)
      return {};
    return geo_normal_[index] / float(sample_count_[index]);
  }

  float depth(size_t index) const {
    check_index(index);
    if (!has(Aov::Depth) || sample_count_[index] == 0)
      return 0.f;
    return depth_[index] / float(sample_count_[index]);
  }

  Vec2f motion_vector(size_t index) const {
    check_index(index);
    if (!has(Aov::MotionVector) || sample_count_[index] == 0)
      return {};
    const float inv = 1.f / float(sample_count_[index]);
    return {motion_[index].x * inv, motion_[index].y * inv};
  }

  uint32_t instance_id(size_t index) const {
    check_index(index);
    return has(Aov::InstanceId) ? instance_id_[index] : 0u;
  }

  // Unbiased sample variance of beauty luminance (0 if fewer than 2 samples).
  float variance(size_t index) const {
    check_index(index);
    if (!has(Aov::Variance) || sample_count_[index] < 2)
      return 0.f;
    return luma_m2_[index] / float(sample_count_[index] - 1);
  }

  // Resolve full linear beauty buffer (exposure-scaled when requested).
  std::vector<V> resolve_beauty(bool apply_exposure = false) const {
    const size_t n = pixel_count();
    std::vector<V> out(n);
    if (!has(Aov::Beauty))
      return out;
    const float gain = apply_exposure ? std::exp2(config_.exposure_ev) : 1.f;
    for (size_t i = 0; i < n; ++i) {
      if (sample_count_[i] > 0)
        out[i] = beauty_[i] * (gain / float(sample_count_[i]));
    }
    return out;
  }

  // Raw storage views for GPU upload / serialization without extra copies.
  const std::vector<V> &raw_beauty() const { return beauty_; }
  const std::vector<uint32_t> &raw_sample_counts() const { return sample_count_; }
  const std::vector<uint32_t> &raw_instance_ids() const { return instance_id_; }
  const std::vector<float> &raw_depth() const { return depth_; }
  const std::vector<Vec2f> &raw_motion() const { return motion_; }
};

} // namespace prisma::aov
