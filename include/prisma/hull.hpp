#pragma once
#include "sculpt.hpp"
#include <string>

namespace prisma::sculpt {
// Orthogonal foreground masks. Top row first, tightly cropped. An image viewed
// from +Z has X to the right; one from +X has -Z to the right.
struct Silhouette {
  std::vector<std::string> rows;
  void validate() const {
    check(rows.size() >= 2 && rows.size() <= 4096 && rows[0].size() >= 2 && rows[0].size() <= 4096,
          "invalid silhouette dimensions");
    bool active = false;
    for (const auto &row : rows) {
      check(row.size() == rows[0].size() && row.find_first_not_of("01") == std::string::npos,
            "expected rectangular binary silhouette");
      active |= row.find('1') != std::string::npos;
    }
    check(active, "empty silhouette");
  }

private:
  friend Mesh visualHull(V, const Silhouette &, const Silhouette &, int, bool);
  // Bilinear sampling with one implicit, empty pixel on every boundary.
  float coverage(float u, float v, const std::vector<float> &depth = {}) const {
    int w = int(rows[0].size()), h = int(rows.size());
    float x = u * w - .5f, y = (1 - v) * h - .5f;
    int i = int(floorf(x)), j = int(floorf(y));
    auto at = [&](int a, int b) {
      if (a < 0 || a >= w || b < 0 || b >= h || rows[b][a] != '1')
        return 0.f;
      return depth.empty() ? 1.f : depth[b * w + a];
    };
    return mix(mix(at(i, j), at(i + 1, j), x - i), mix(at(i, j + 1), at(i + 1, j + 1), x - i),
               y - j);
  }

public:
  // Lift each inscribed disk of a single mask into a sphere. Its envelope
  // assigns less thickness to a narrow handle than to a broad body. Two
  // separable squared-distance passes avoid a 3D search per foreground pixel.
  std::vector<float> inflate() const {
    validate();
    int w = int(rows[0].size()) + 2, h = int(rows.size()) + 2;
    std::vector<float> f(w * h), tmp(w * h);
    auto transform = [&] {
      // The minimum of f(q) + squared distance, one dimension at a time.
      // Keep the lower envelope of parabolas by their first intersection.
      auto line = [&](int start, int step, int n) {
        std::array<int, 194> sites{};
        std::array<float, 194> starts{};
        auto value = [&](int i) { return f[start + i * step]; };
        int top = 0;
        starts[0] = -1.e20f;
        for (int q = 1; q < n; ++q) {
          float t;
          for (;;) {
            int j = sites[top];
            t = (value(q) + q * q - value(j) - j * j) / (2 * (q - j));
            if (!top || t > starts[top])
              break;
            --top;
          }
          sites[++top] = q;
          starts[top] = t;
        }
        for (int i = 0, k = 0; i < n; i++) {
          while (k < top && starts[k + 1] < i)
            ++k;
          int j = sites[k];
          tmp[start + i * step] = value(j) + (i - j) * (i - j);
        }
      };
      for (int y = 0; y < h; y++)
        line(y * w, 1, w);
      f.swap(tmp);
      for (int x = 0; x < w; x++)
        line(x, w, h);
      f.swap(tmp);
    };
    for (int y = 1; y < h - 1; y++)
      for (int x = 1; x < w - 1; x++)
        if (rows[y - 1][x - 1] == '1')
          f[y * w + x] = 1.e6f;
    transform();
    // Minimize distance squared minus radius squared to find the highest
    // sphere per sample. The zero padding bounds every inscribed disk.
    for (auto &v : f)
      v = -sq(max(0.f, sqrtf(v) - .5f));
    transform();
    std::vector<float> data;
    float peak = .5f;
    for (int y = 1; y < h - 1; y++)
      for (int x = 1; x < w - 1; x++) {
        data.push_back(sqrtf(max(0.f, -f[y * w + x])));
        peak = max(peak, data.back());
      }
    for (auto &v : data)
      v /= peak;
    return data;
  }
};

// This is a visual hull, not stereo reconstruction. Never fill a hole simply
// because it lies between the leftmost and rightmost occupied pixels.
inline Mesh visualHull(V size, const Silhouette &front, const Silhouette &side, int resolution,
                       bool inflate = false) {
  front.validate();
  check(!inflate || side.rows.empty(), "inflation requires a single mask");
  auto depth = inflate ? front.inflate() : std::vector<float>{};
  if (!side.rows.empty())
    side.validate();
  for (int k = 0; k < 3; ++k)
    check(size[k] >= .1f && size[k] <= 1e6f, "invalid hull extent");
  V low(-size.x / 2, 0, -size.z / 2);
  Grid grid({low, low + size}, resolution, 1);
  grid.sample([&](V p) {
    V q = (p - low) / size;
    float a = .5f - front.coverage(q.x, q.y);
    float b = side.rows.empty() ? abs(q.z - .5f) - .5f : .5f - side.coverage(1 - q.z, q.y);
    if (inflate)
      b = abs(2 * q.z - 1) - front.coverage(q.x, q.y, depth);
    return max(a, b);
  });
  auto m = grid.surface();
  // Preserve scale exactly despite quantization of the surface grid.
  Box bounds;
  for (auto &v : m.points)
    bounds.add(v.p);
  V span = bounds.hi - bounds.lo;
  check(min({span.x, span.y, span.z}) > 0, "flat visual hull");
  for (auto &v : m.points)
    v.p = low + (v.p - bounds.lo) / span * size;
  normals(m);
  return m;
}
} // namespace prisma::sculpt
