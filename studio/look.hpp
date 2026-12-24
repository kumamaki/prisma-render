#pragma once
#include <prisma/photoreal.hpp>
#include <prisma/render.hpp>

namespace workbench {
using namespace prisma;
// Scene-linear light to display bytes. Curve 0 is the original per-channel
// ACES fit. AgX (Troy Sobotka; polynomial by Benjamin Wrensch, MIT) desaturates
// highlights like film. Neutral is the Khronos PBR Neutral operator, made so
// product colours below the shoulder match their sRGB values.
struct Look {
  enum Curve { Aces, AgX, Punchy, Neutral };
  int curve = Aces;
  float exposure = 1, glare = 0;

  static float encode(float x) {
    x = sat(x);
    return x < .0031308f ? 12.92f * x : 1.055f * powf(x, 1 / 2.4f) - .055f;
  }
  static V agx(V c, bool punchy) {
    V m{.842479062253094f * c.x + .0784335999999992f * c.y + .0792237451477643f * c.z,
        .0423282422610123f * c.x + .878468636469772f * c.y + .0791661274605434f * c.z,
        .0423756549057051f * c.x + .0784336f * c.y + .879142973793104f * c.z};
    auto sigmoid = [](float v) {
      float x = sat((log2f(max(v, 1e-10f)) + 12.47393f) / (4.026069f + 12.47393f));
      float a = x * x, b = a * a;
      return 15.5f * b * a - 40.14f * b * x + 31.96f * b - 6.868f * a * x + .4298f * a +
             .1191f * x - .00232f;
    };
    m = {sigmoid(m.x), sigmoid(m.y), sigmoid(m.z)};
    if (punchy) {
      auto power = [](float v) { return powf(max(v, 0.f), 1.35f); };
      m = {power(m.x), power(m.y), power(m.z)};
      float grey = photo::luma(m);
      m = V(grey) + (m - V(grey)) * 1.4f;
    }
    return {1.19687900512017f * m.x - .0980208811401368f * m.y - .0990297440797205f * m.z,
            -.0528968517574562f * m.x + 1.15190312990417f * m.y - .0989611768448433f * m.z,
            -.0529716355144438f * m.x - .0980434501171241f * m.y + 1.15107367264116f * m.z};
  }
  static V neutral(V c) {
    constexpr float start = .8f - .04f, d = 1 - start;
    float x = min(c.x, min(c.y, c.z));
    c = c - V(x < .08f ? x - 6.25f * x * x : .04f);
    float peak = max(c.x, max(c.y, c.z));
    if (peak >= start) {
      float next = 1 - d * d / (peak + d - start);
      c *= next / peak;
      c = mix(c, V(next), 1 - 1 / (.15f * (peak - next) + 1));
    }
    return {encode(c.x), encode(c.y), encode(c.z)};
  }
  // Light scattered inside the lens: an energy-preserving sum of wide blurs,
  // each computed at a coarser scale with a tent filter.
  void scatter(std::vector<V> &image, int w) const {
    struct Level {
      int w;
      std::vector<V> pixels;
    };
    auto fetch = [](const Level &l, int x, int y) {
      return l.pixels[size_t(std::clamp(y, 0, l.w - 1)) * l.w + std::clamp(x, 0, l.w - 1)];
    };
    std::vector<Level> levels{{w, image}};
    while (levels.back().w > 8 && levels.size() < 8) {
      const Level &fine = levels.back();
      Level coarse{(fine.w + 1) / 2, {}};
      constexpr float k[] = {.125f, .375f, .375f, .125f};
      for (int y = 0; y < coarse.w; ++y)
        for (int x = 0; x < coarse.w; ++x) {
          V total;
          for (int v = 0; v < 4; ++v)
            for (int u = 0; u < 4; ++u)
              total += fetch(fine, 2 * x + u - 1, 2 * y + v - 1) * (k[u] * k[v]);
          coarse.pixels.push_back(total);
        }
      levels.push_back(std::move(coarse));
    }
    if (levels.size() < 2)
      return;
    auto up = [&](const Level &l, int x, int y) {
      float u = x * .5f - .25f, v = y * .5f - .25f;
      int i = int(floorf(u)), j = int(floorf(v));
      u -= i;
      v -= j;
      return mix(mix(fetch(l, i, j), fetch(l, i + 1, j), u),
                 mix(fetch(l, i, j + 1), fetch(l, i + 1, j + 1), u), v);
    };
    // Walk back up, adding each scale with equal weight.
    Level halo = levels.back();
    int added = 1;
    for (int l = int(levels.size()) - 2; l >= 0; --l) {
      Level finer{levels[l].w, {}};
      for (int y = 0; y < finer.w; ++y)
        for (int x = 0; x < finer.w; ++x)
          finer.pixels.push_back(up(halo, x, y) +
                                 (l ? levels[l].pixels[size_t(y) * finer.w + x] : V()));
      added += l > 0;
      halo = std::move(finer);
    }
    for (size_t i = 0; i < image.size(); ++i)
      image[i] = mix(image[i], halo.pixels[i] / float(added), glare);
  }
  std::vector<char> develop(std::vector<V> image, int w) const {
    if (glare > 0)
      scatter(image, w);
    std::vector<char> data;
    data.reserve(image.size() * 3);
    for (V v : image) {
      if (curve == Aces) {
        for (int k = 0; k < 3; k++)
          data.push_back(char(photo::film(v[k] * exposure)));
        continue;
      }
      v = vmax(v * exposure, 0);
      v = curve == Neutral ? neutral(v) : agx(v, curve == Punchy);
      for (int k = 0; k < 3; k++)
        data.push_back(char(static_cast<unsigned char>(255 * sat(v[k]) + .5f)));
    }
    return data;
  }
};
} // namespace workbench
