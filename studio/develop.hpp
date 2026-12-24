#pragma once
#include "photo.hpp"

namespace workbench {
// Edge-stopping filter with an independent pinhole guide. Filtering is optional and never applied
// to linear EXR.
struct Develop {
  struct Guide {
    V normal;
    float distance = 0, variance = 0;
    int object = -1;
  };
  int w;
  std::vector<Guide> guides;
  explicit Develop(int width) : w(width), guides(w * w) {}
  // `spread` is the variance of each pixel mean. With `albedo`, light is
  // filtered apart from surface colour, so printed and veined detail survives.
  void filter(std::vector<V> &colors, const std::vector<float> &spread, std::vector<V> albedo,
              int workers, const PhotoSet &set, const Lens &pinhole) {
    for (size_t i = 0; i < albedo.size(); ++i) {
      albedo[i] = vmax(albedo[i], .02f);
      colors[i] = colors[i] / albedo[i];
    }
    detail::parallelRows(w, workers, [&](int y) {
      for (int x = 0; x < w; ++x) {
        int i = y * w + x;
        auto &a = guides[i];
        Ray ray = pinhole.ray((x + .5f) / w, (y + .5f) / w, {0, 0});
        V ground;
        auto h = set.scene.trace(*set.world, ray, set.plane(ray, &ground), 0);
        a.distance = h.t;
        if (h.id >= 0) {
          a.object = set.world->object(h);
          a.normal = set.world->sample(h).n;
        } else if (h.t < 1e14f)
          a.normal = ground;
        else
          a.normal = {0, 0, 1};
        a.variance = albedo.empty() ? spread[i] : spread[i] / sq(photo::luma(albedo[i]));
      }
    });
    std::vector<V> buffer(colors.size());
    for (int step : {1, 2, 4}) {
      detail::parallelRows(w, workers, [&](int y) {
        for (int x = 0; x < w; ++x) {
          int i = y * w + x;
          const auto &a = guides[i];
          V sum = colors[i];
          float total = 1;
          for (int v = -2; v <= 2; ++v)
            for (int u = -2; u <= 2; ++u) {
              int X = x + u * step, Y = y + v * step;
              if ((!u && !v) || X < 0 || X >= w || Y < 0 || Y >= w)
                continue;
              int j = Y * w + X;
              const auto &b = guides[j];
              if (a.object != b.object)
                continue;
              float normal = sat(dot(a.normal, b.normal));
              float z = abs(a.distance - b.distance) / (.005f + .018f * a.distance * step);
              V delta = colors[i] - colors[j];
              float sigma = (a.variance + b.variance) * 3.f / step +
                            sq(.002f + .014f * photo::luma(colors[i]));
              float weight = expf(-.55f * (u * u + v * v) - 12 * (1 - normal) - sq(z) -
                                  dot(delta, delta) / (3 * sigma));
              sum += colors[j] * weight;
              total += weight;
            }
          buffer[i] = sum / total;
        }
      });
      colors.swap(buffer);
    }
    for (size_t i = 0; i < albedo.size(); ++i)
      colors[i] = colors[i] * albedo[i];
  }
};
} // namespace workbench
