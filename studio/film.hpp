#pragma once
#include "develop.hpp"
#include <prisma/oidn.hpp>
#include <optional>

namespace workbench {
// One photographic frame. Samples accumulate over one or more poses (shutter
// slices), optionally stopping early where the pixel is already clean, and are
// then denoised once. A plain render is one slice of every sample.
class Film {
  int next = 0, width = 0, spp = 0, count = 0;
  std::array<float, 6> recipe{};
  bool raw = false;
  std::vector<V> sum;
  std::vector<float> moment; // sum of squared luminance
  std::vector<int> taken;
  std::vector<PhotoSet::Features> features;

  template <class Pick>
  void expose(int from, int to, int stride, int workers, const PhotoSet &set, const Lens &lens,
              const Vapor &vapor, Pick pick) {
    prisma::detail::parallelRows(width, workers, [&](int y) {
      for (int x = 0; x < width; ++x) {
        const int i = y * width + x;
        if (!pick(i))
          continue;
        const uint32_t pixel = hash32(uint32_t(i));
        V total = sum[i];
        for (int j = from; j < to; j += stride) {
          const Samples s = set.samples({pixel, j}, x, y, spp);
          auto ray = lens.ray((x + s.at(0)) / width, (y + s.at(1)) / width, s);
          V L = set.trace(ray, s, vapor, features.empty() ? nullptr : &features[i]);
          if (!std::isfinite(L.x + L.y + L.z))
            throw std::runtime_error("non-finite radiance");
          L = vmin(L, 10);
          total += L;
          moment[i] += sq(photo::luma(L));
          ++taken[i];
        }
        sum[i] = total;
      }
    });
  }
  float variance(int i) const {
    const int n = taken[i];
    return max(0.f, moment[i] / n - sq(photo::luma(sum[i] / float(n)))) / max(n - 1, 1);
  }
  // Double the samples only where the standard error, relative to the square
  // root of the exposed value, is still visible in a 3 x 3 neighbourhood.
  void adapt(int workers, const PhotoSet &set, const Lens &lens, const Vapor &vapor) {
    std::vector<unsigned char> active(sum.size(), 1);
    int done = 0;
    for (int until = min(16, spp);; until = min(2 * until, spp)) {
      expose(done, until, 1, workers, set, lens, vapor, [&](int i) { return active[i] != 0; });
      done = until;
      if (done == spp)
        return;
      std::vector<unsigned char> noisy(sum.size());
      prisma::detail::parallelRows(width, workers, [&](int y) {
        for (int x = 0; x < width; ++x) {
          float error = 0, light = 0;
          int n = 0;
          for (int v = max(0, y - 1); v <= min(width - 1, y + 1); ++v)
            for (int u = max(0, x - 1); u <= min(width - 1, x + 1); ++u, ++n) {
              const int j = v * width + u;
              error += variance(j);
              light += photo::luma(sum[j]) / taken[j];
            }
          error = sqrtf(error / n) * set.exposure;
          light = light / n * set.exposure;
          noisy[y * width + x] = error > set.noise * sqrtf(light + .001f);
        }
      });
      bool any = false;
      for (int y = 0; y < width; ++y)
        for (int x = 0; x < width; ++x) {
          bool keep = false;
          for (int v = max(0, y - 1); v <= min(width - 1, y + 1); ++v)
            for (int u = max(0, x - 1); u <= min(width - 1, x + 1); ++u)
              keep |= noisy[v * width + u] != 0;
          // A pixel that stopped stays stopped: its samples must stay a prefix.
          any |= active[y * width + x] = active[y * width + x] && keep;
        }
      if (!any)
        return;
    }
  }

public:
  // The caller discards this object on any worker error or after delivery.
  // Return no frame until all slices have contributed.
  std::optional<Frame> add(int index, int slices, int w, int samples, int workers, bool linear,
                           const PhotoSet &set, const Lens &lens, const Lens &guide,
                           const Vapor &vapor) {
    if (slices < 1 || samples < 1 || samples > 256 || samples % slices || w < 1 ||
        index >= slices || index != next)
      throw std::invalid_argument("invalid shutter slice order or dimensions");
    if (set.noise > 0 && slices > 1)
      throw std::invalid_argument("noise needs a single shutter slice");
    const std::array<float, 6> asked{set.exposure,      float(set.denoise), float(set.neural),
                                     float(set.detail), float(set.blue),    float(set.seed)};
    if (next == 0) {
      width = w;
      spp = samples;
      count = slices;
      recipe = asked;
      raw = linear;
      sum.resize(size_t(w) * w);
      moment.resize(sum.size());
      taken.resize(sum.size());
      if (!raw && (set.neural || (set.denoise && set.detail)))
        features.resize(sum.size());
      if (!raw && set.neural)
        Oidn::shared(); // fail before the render, not after it
    } else if (width != w || spp != samples || count != slices || raw != linear || recipe != asked)
      throw std::invalid_argument("mismatched shutter slice settings");
    if (set.noise > 0)
      adapt(workers, set, lens, vapor);
    else
      expose(index, spp, count, workers, set, lens, vapor, [](int) { return true; });
    if (++next != count)
      return std::nullopt;
    return resolve(workers, set, guide);
  }
  // Resolve sums made elsewhere: RGB plus squared luminance per pixel.
  Frame adopt(const std::vector<std::array<float, 4>> &sums, int w, int samples, bool linear,
              int workers, const PhotoSet &set, const Lens &guide) {
    width = w;
    spp = samples;
    raw = linear;
    for (const auto &p : sums) {
      if (!std::isfinite(p[0] + p[1] + p[2] + p[3]))
        throw std::runtime_error("non-finite Photoreal output");
      sum.push_back({p[0], p[1], p[2]});
      moment.push_back(p[3]);
      taken.push_back(samples);
    }
    return resolve(workers, set, guide);
  }

private:
  Frame resolve(int workers, const PhotoSet &set, const Lens &guide) {
    Frame frame{std::move(sum)};
    std::vector<float> spread(set.denoise && !raw && !set.neural ? taken.size() : 0);
    std::vector<V> albedo, normal;
    for (size_t i = 0; i < taken.size(); ++i) {
      const float n = float(taken[i]);
      frame.samples += taken[i];
      frame.linear[i] = frame.linear[i] / n;
      if (!spread.empty())
        spread[i] = max(0.f, moment[i] / taken[i] - sq(photo::luma(frame.linear[i]))) /
                    max(taken[i] - 1, 1);
      if (!features.empty()) {
        albedo.push_back(vmin(features[i].albedo / n, 1));
        normal.push_back(features[i].normal / n);
      }
    }
    if (raw)
      return frame;
    if (set.neural)
      Oidn::shared().filter(frame.linear, albedo, normal, width, width, workers);
    else if (set.denoise && spp > 1)
      Develop(width).filter(frame.linear, spread, albedo, workers, set, guide);
    return frame;
  }
};
} // namespace workbench
