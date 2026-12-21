#pragma once
#include "photo.hpp"

namespace workbench {
// Per-pixel second moment from the same ray samples, plus an independent
// pinhole guide. Filtering is optional and never applied to linear EXR.
struct Develop {
  struct Guide {
    V normal, albedo{1};
    float distance = 0, variance = 0;
    int object = -1;
    bool demodulate = false, sharp = false;
  };
  int w, h;
  std::vector<Guide> guides;
  explicit Develop(int width) : w(width), h(width), guides(size_t(w) * h) {}
  Develop(int width, int height) : w(width), h(height), guides(size_t(w) * h) {}
  void add(int x, int y, V radiance) {
    guides[size_t(y) * w + x].variance += sq(photo::luma(vmin(radiance, 10)));
  }
  void buildGuides(const std::vector<V> &colors, int spp, int workers, const PhotoSet &set,
                   const Lens &pinhole) {
    detail::parallelRows(h, workers, [&](int y) {
      for (int x = 0; x < w; ++x) {
        size_t i = size_t(y) * w + x;
        auto &a = guides[i];
        Ray ray = pinhole.ray((x + .5f) / w, (y + .5f) / h, {0, 0});
        V ground;
        auto hit = set.mesh->trace(ray, visible, set.plane(ray, &ground));
        a.distance = hit.t;
        a.albedo = V(1);
        a.demodulate = false;
        a.sharp = false;
        if (hit.id >= 0) {
          auto v = set.mesh->sample(hit);
          int objId = int(v.attr.x + .5f);
          a.object = objId;
          a.normal = v.n;
          const auto &obj = set.scene.objects[objId];
          Ink m = set.scene.palette[obj.ink];
          if (m.ior > 1) {
            a.sharp = true;
          } else {
            V n = v.n;
            set.textures[obj.ink].apply(m, n, v.local, obj.axes);
            bool emissive = m.emission.x > 0 || m.emission.y > 0 || m.emission.z > 0;
            if (!emissive && m.metal < .5f && m.rough > .35f) {
              a.demodulate = true;
              a.albedo = vmax(m.color, V(.04f));
            }
          }
        } else if (hit.t < 1e14f) {
          a.object = -2;
          a.normal = ground;
        } else {
          a.object = -1;
          a.normal = {0, 0, 1};
        }
        a.variance = max(0.f, a.variance / spp - sq(photo::luma(colors[i]))) / max(spp - 1, 1);
      }
    });
  }
  void filter(Frame &frame, int spp, int workers, const PhotoSet &set, const Lens &pinhole) {
    auto &colors = frame.linear;
    buildGuides(colors, spp, workers, set, pinhole);
    for (size_t i = 0; i < colors.size(); ++i)
      if (guides[i].demodulate)
        colors[i] = colors[i] / guides[i].albedo;
    std::vector<V> buffer(colors.size());
    for (int step : {1, 2, 4}) {
      detail::parallelRows(h, workers, [&](int y) {
        for (int x = 0; x < w; ++x) {
          size_t i = size_t(y) * w + x;
          const auto &a = guides[i];
          if (a.sharp) {
            buffer[i] = colors[i];
            continue;
          }
          V sum = colors[i];
          float total = 1;
          for (int v = -2; v <= 2; ++v)
            for (int u = -2; u <= 2; ++u) {
              int X = x + u * step, Y = y + v * step;
              if ((!u && !v) || X < 0 || X >= w || Y < 0 || Y >= h)
                continue;
              size_t j = size_t(Y) * w + X;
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
    for (size_t i = 0; i < colors.size(); ++i)
      if (guides[i].demodulate)
        colors[i] = colors[i] * guides[i].albedo;
  }
  void filterRGBA(FrameRGBA &frame, int spp, int workers, const PhotoSet &set,
                  const Lens &pinhole) {
    auto &colors = frame.linear;
    auto &alpha = frame.alpha;
    buildGuides(colors, spp, workers, set, pinhole);
    for (size_t i = 0; i < colors.size(); ++i)
      if (guides[i].demodulate)
        colors[i] = colors[i] / guides[i].albedo;
    std::vector<V> bufRgb(colors.size());
    std::vector<float> bufAlpha(alpha.size());
    for (int step : {1, 2, 4}) {
      detail::parallelRows(h, workers, [&](int y) {
        for (int x = 0; x < w; ++x) {
          size_t i = size_t(y) * w + x;
          const auto &a = guides[i];
          // Never filter sky, sharp glass, or partially-covered silhouette edge pixels
          // (where some subpixel samples hit geometry and others hit floor/sky).
          bool isEdge = (a.object < 0 && photo::luma(colors[i]) > 1e-4f) ||
                        (a.object >= 0 && alpha[i] < .999f);
          if (a.object == -1 || a.sharp || isEdge) {
            bufRgb[i] = colors[i];
            bufAlpha[i] = alpha[i];
            continue;
          }
          V sumRgb = colors[i];
          float sumA = alpha[i], total = 1;
          for (int v = -2; v <= 2; ++v)
            for (int u = -2; u <= 2; ++u) {
              int X = x + u * step, Y = y + v * step;
              if ((!u && !v) || X < 0 || X >= w || Y < 0 || Y >= h)
                continue;
              size_t j = size_t(Y) * w + X;
              const auto &b = guides[j];
              bool bEdge = (b.object < 0 && photo::luma(colors[j]) > 1e-4f) ||
                           (b.object >= 0 && alpha[j] < .999f);
              if (a.object != b.object || b.sharp || bEdge)
                continue;
              float normal = sat(dot(a.normal, b.normal));
              float z = abs(a.distance - b.distance) / (.005f + .018f * a.distance * step);
              float weight = expf(-.55f * (u * u + v * v) - 12 * (1 - normal) - sq(z));
              if (a.object >= 0) {
                V delta = colors[i] - colors[j];
                float sigma = (a.variance + b.variance) * 3.f / step +
                              sq(.002f + .014f * photo::luma(colors[i]));
                weight *= expf(-dot(delta, delta) / (3 * sigma));
              } else {
                float da = alpha[i] - alpha[j];
                weight *= expf(-sq(da) / .018f);
              }
              sumRgb += colors[j] * weight;
              sumA += alpha[j] * weight;
              total += weight;
            }
          bufRgb[i] = a.object >= 0 ? sumRgb / total : colors[i];
          bufAlpha[i] = a.object >= 0 ? alpha[i] : sumA / total;
        }
      });
      colors.swap(bufRgb);
      alpha.swap(bufAlpha);
    }
    for (size_t i = 0; i < colors.size(); ++i)
      if (guides[i].demodulate)
        colors[i] = colors[i] * guides[i].albedo;
  }
};
} // namespace workbench
