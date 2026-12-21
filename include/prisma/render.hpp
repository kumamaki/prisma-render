#pragma once
#include "studio.hpp"
#include <atomic>
#include <exception>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#if defined(__linux__)
#include <sched.h>
#endif

namespace prisma {
inline unsigned char printChannel(float x) {
  // Toe and shoulder in scene-linear light; transform to sRGB once.
  x = max(x, 0.f);
  if (x > .56f)
    x = 1 - .44f * expf(-((x - .56f) / .44f));
  float srgb = x < .0031308f ? 12.92f * x : 1.055f * powf(x, 1 / 2.4f) - .055f;
  return std::clamp(int(255 * srgb + .5f), 0, 255);
}
inline void save(const std::vector<V> &linear, int w, int h, const std::string &path) {
  if (w < 1 || h < 1 || w > 8192 || h > 8192 || size_t(w * h) != linear.size())
    throw std::invalid_argument("invalid framebuffer size");
  for (V c : linear)
    if (!std::isfinite(c.x + c.y + c.z))
      throw std::invalid_argument("non-finite framebuffer");
  std::ofstream out(path, std::ios::binary);
  out << "P6\n" << w << " " << h << "\n255\n";
  std::vector<char> row(3 * w);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      V c = linear[y * w + x];
      row[3 * x] = char(printChannel(c.x));
      row[3 * x + 1] = char(printChannel(c.y));
      row[3 * x + 2] = char(printChannel(c.z));
    }
    out.write(row.data(), row.size());
  }
  out.close();
  if (!out)
    throw std::runtime_error("cannot write " + path);
}

// A portable default for offline examples. Explicit worker counts win.
inline int defaultWorkers() {
#if defined(__linux__) && defined(CPU_COUNT)
  cpu_set_t allowed;
  int workers = sched_getaffinity(0, sizeof(allowed), &allowed) == 0
                    ? std::clamp(CPU_COUNT(&allowed), 1, 128)
                    : int(std::clamp(std::thread::hardware_concurrency(), 1u, 128u));
  // A container can see the host's CPUs yet be limited to a few cores.
  // On cgroup v2 respect both the job's quota and tighter parent quotas.
  std::ifstream membership("/proc/self/cgroup");
  std::string path;
  while (std::getline(membership, path) && !path.starts_with("0::/")) {
  }
  path = path.starts_with("0::/") ? path.substr(3) : "/";
  if (path.find("..") != std::string::npos)
    path = "/";
  for (;;) {
    std::ifstream cpu("/sys/fs/cgroup" + path + "/cpu.max");
    uint64_t quota, period;
    if (cpu >> quota >> period && quota && period)
      workers = int(min<uint64_t>(workers, 1 + (quota - 1) / period));
    if (path == "/")
      break;
    path.resize(max<size_t>(1, path.rfind('/')));
  }
  return workers;
#else
  return int(std::clamp(std::thread::hardware_concurrency(), 1u, 128u));
#endif
}

struct Frame {
  std::vector<V> linear;
  uint64_t samples = 0;
};

struct FrameRGBA {
  std::vector<V> linear;
  std::vector<float> alpha;
  uint64_t samples = 0;
};

// Write straight-alpha 8-bit RGBA P7 PAM (convertable to PNG/WebP via magick or cwebp).
inline void savePAM(const std::vector<V> &linear, const std::vector<float> &alpha, int w, int h,
                    const std::string &path, unsigned char (*tone)(float) = printChannel) {
  if (w < 1 || h < 1 || w > 8192 || h > 8192 || size_t(w * h) != linear.size() ||
      alpha.size() != linear.size())
    throw std::invalid_argument("invalid RGBA framebuffer size");
  std::ofstream out(path, std::ios::binary);
  out << "P7\nWIDTH " << w << "\nHEIGHT " << h
      << "\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n";
  std::vector<char> row(4 * w);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      int i = y * w + x;
      V c = linear[i];
      float a = sat(alpha[i]);
      if (!std::isfinite(c.x + c.y + c.z + a))
        throw std::invalid_argument("non-finite RGBA framebuffer");
      row[4 * x] = char(tone(c.x));
      row[4 * x + 1] = char(tone(c.y));
      row[4 * x + 2] = char(tone(c.z));
      row[4 * x + 3] = char(int(255 * a + .5f));
    }
    out.write(row.data(), row.size());
  }
  out.close();
  if (!out)
    throw std::runtime_error("cannot write " + path);
}

namespace detail {
template <class Row> void parallelRows(int width, int workers, Row draw) {
  std::atomic<int> row = 0;
  std::exception_ptr failure;
  std::mutex errorLock;
  auto work = [&] {
    try {
      for (int y; (y = row++) < width;)
        draw(y);
    } catch (...) {
      row = width;
      std::lock_guard lock(errorLock);
      if (!failure)
        failure = std::current_exception();
    }
  };
  std::vector<std::jthread> pool;
  for (int i = 1; i < min(width, workers); i++)
    pool.emplace_back(work);
  work();
  for (auto &t : pool)
    t.join();
  if (failure)
    std::rethrow_exception(failure);
}
} // namespace detail

// The shader must be thread-safe. Each pixel has a fixed sample sequence, even
// when other pixels exit early. A zero tolerance always takes the full budget.
template <class Shader>
Frame integrate(int width, int spp, int workers, Shader shade, float tolerance = 0,
                uint32_t seed = 0) {
  if (width < 1 || width > 8192 || spp < 1 || spp > 4096 || workers < 1 || workers > 128 ||
      !(tolerance >= 0 && tolerance <= 1))
    throw std::out_of_range("outside render limits");
  int size = width * width;
  Frame result{std::vector<V>(size)};
  constexpr int pilot = 8;
  const bool adaptive = tolerance > 0 && spp > pilot;
  std::vector<unsigned char> edges(adaptive ? size : 0);
  auto contrast = [&](V delta, V mean) {
    V span = delta / (V(.04f) + vmax(mean, 0));
    return max(span.x, max(span.y, span.z)) > tolerance;
  };
  auto sample = [&](int x, int y, uint32_t pixel, int step) {
    V c = shade(x, y, Samples{pixel, step});
    if (!std::isfinite(c.x + c.y + c.z))
      throw std::runtime_error("non-finite radiance");
    return vmin(c, 10);
  };
  int first = adaptive ? pilot : spp;
  detail::parallelRows(width, workers, [&](int y) {
    for (int x = 0; x < width; ++x) {
      int index = y * width + x;
      uint32_t pixel = hash32(uint32_t(index) ^ seed);
      V sum, low(10), high(-1.e30f);
      for (int j = 0; j < first; ++j) {
        V c = sample(x, y, pixel, j);
        sum += c;
        if (adaptive) {
          low = vmin(low, c);
          high = vmax(high, c);
        }
      }
      result.linear[index] = sum / float(first);
      if (adaptive)
        edges[index] = contrast(high - low, result.linear[index]);
    }
  });
  result.samples = uint64_t(size) * first;
  if (!adaptive)
    return result;

  // A fine line can fall between every pilot ray in one pixel. Rescue both
  // sides of a contrast boundary before any worker modifies the pilot image.
  auto mark = [&](int a, int b) {
    V u = result.linear[a], v = result.linear[b];
    if (contrast(vmax(u, v) - vmin(u, v), (u + v) * .5f))
      edges[a] = edges[b] = 1;
  };
  for (int i = 0; i < size; ++i) {
    if (i % width)
      mark(i, i - 1);
    if (i >= width)
      mark(i, i - width);
  }
  detail::parallelRows(width, workers, [&](int y) {
    for (int x = 0; x < width; ++x) {
      int index = y * width + x;
      if (!edges[index])
        continue;
      V sum = result.linear[index] * pilot;
      uint32_t pixel = hash32(uint32_t(index) ^ seed);
      for (int j = pilot; j < spp; ++j)
        sum += sample(x, y, pixel, j);
      result.linear[index] = sum / float(spp);
    }
  });
  result.samples += uint64_t(std::count(edges.begin(), edges.end(), 1)) * (spp - pilot);
  return result;
}

// Rectangular integration. Shade returns V (linear radiance) for integrateRect,
// or any struct with .rgb (V) and .alpha (float) for integrateRectRGBA.
template <class Shader>
Frame integrateRect(int width, int height, int spp, int workers, Shader shade, uint32_t seed = 0) {
  if (width < 1 || width > 8192 || height < 1 || height > 8192 || spp < 1 || spp > 4096 ||
      workers < 1 || workers > 128)
    throw std::out_of_range("outside render limits");
  size_t size = size_t(width) * height;
  Frame result{std::vector<V>(size), uint64_t(size) * spp};
  detail::parallelRows(height, workers, [&](int y) {
    for (int x = 0; x < width; ++x) {
      size_t index = size_t(y) * width + x;
      uint32_t pixel = hash32(uint32_t(index) ^ seed);
      V sum;
      for (int j = 0; j < spp; ++j) {
        V c = shade(x, y, Samples{pixel, j});
        if (!std::isfinite(c.x + c.y + c.z))
          throw std::runtime_error("non-finite radiance");
        sum += vmin(c, 10);
      }
      result.linear[index] = sum / float(spp);
    }
  });
  return result;
}

template <class Shader>
FrameRGBA integrateRectRGBA(int width, int height, int spp, int workers, Shader shade,
                            uint32_t seed = 0) {
  if (width < 1 || width > 8192 || height < 1 || height > 8192 || spp < 1 || spp > 4096 ||
      workers < 1 || workers > 128)
    throw std::out_of_range("outside render limits");
  size_t size = size_t(width) * height;
  FrameRGBA result{std::vector<V>(size), std::vector<float>(size), uint64_t(size) * spp};
  detail::parallelRows(height, workers, [&](int y) {
    for (int x = 0; x < width; ++x) {
      size_t index = size_t(y) * width + x;
      uint32_t pixel = hash32(uint32_t(index) ^ seed);
      V sum;
      float alphaSum = 0;
      for (int j = 0; j < spp; ++j) {
        auto s = shade(x, y, Samples{pixel, j});
        if (!std::isfinite(s.rgb.x + s.rgb.y + s.rgb.z + s.alpha))
          throw std::runtime_error("non-finite RGBA radiance");
        float a = sat(s.alpha);
        // Premultiply during pixel averaging so transparent sky never darkens
        // or dilutes silhouette edges when unpremultiplied.
        sum += vmin(s.rgb, 10) * a;
        alphaSum += a;
      }
      float a = alphaSum / float(spp);
      result.alpha[index] = a;
      result.linear[index] = a > 1e-5f ? sum / alphaSum : V(0);
    }
  });
  return result;
}

// Orthographic square frame. Build the mesh before constructing the studio.
inline void render(const Mesh &scene, const Studio &studio, V bg, float span, int width, int spp,
                   int workers, const std::string &path) {
  if (!(span > 0 && std::isfinite(span)))
    throw std::invalid_argument("invalid camera span");
  const float scale = span / max(width, 1);
  auto result = integrate(width, spp, workers, [&](int x, int y, const Samples &s) {
    Ray r{{(x + s.at(0) - width * .5f) * scale, (width * .5f - y - s.at(1)) * scale, 5},
          {0, 0, -1}};
    return studio.trace(r, scene.trace(r), s, bg);
  });
  save(result.linear, width, width, path);
}
} // namespace prisma
