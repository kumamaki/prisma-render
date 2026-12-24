#pragma once
#include "scene.hpp"
#include <prisma/photoreal.hpp>
#include <filesystem>

namespace workbench {
inline std::string assetPath(Reader &reader) { return decodePath(reader.read<std::string>()); }

struct Map {
  int w = 0, h = 0;
  bool color = false;
  Image image;
  Map(const std::string &path, bool color)
      : color(color), image(path, 0, std::filesystem::file_size(path)) {
    w = image.w;
    h = image.h;
  }
  V texel(int i) const {
    const auto *p = &image.texels[size_t(i) * 4];
    return color ? V{Image::linear(p[0]), Image::linear(p[1]), Image::linear(p[2])}
                 : V{p[0] / 255.f, p[1] / 255.f, p[2] / 255.f};
  }
  V sample(float u, float v) const {
    float x = fract(u) * w - .5f, y = fract(v) * h - .5f;
    int i = (int(floorf(x)) + w) % w, j = (int(floorf(y)) + h) % h;
    auto row = [&](int r) { return mix(texel(r * w + i), texel(r * w + (i + 1) % w), fract(x)); };
    return mix(row(j), row((j + 1) % h), fract(y));
  }
};
struct Maps {
  std::map<std::pair<std::string, bool>, Map> cache;
  const Map *load(Reader &r, bool color = false) {
    auto path = assetPath(r);
    return path.empty() ? nullptr
                        : &cache.try_emplace({path, color}, path, color).first->second;
  }
};

struct Texture {
  enum Pattern { Plain, Wood, Brushed, Glaze, Foam, Liquid, Weave, Peel };
  int pattern;
  V u, v, axis;
  float scale, amount;
  const Map *color, *roughness, *normal, *height;
  Texture(Reader &r, Maps &maps) : pattern(r.count(Peel)) {
    int plane = r.count(2);
    u = plane == 2 ? V(0, 1, 0) : V(1, 0, 0);
    v = plane == 0 ? V(0, 1, 0) : V(0, 0, 1);
    axis = plane == 1 ? V(0, 1, 0) : cross(u, v);
    scale = r.number();
    amount = r.number();
    if (scale < .01f)
      throw std::invalid_argument("invalid texture scale");
    color = maps.load(r, true);
    roughness = maps.load(r);
    normal = maps.load(r);
    height = maps.load(r);
  }
  V texel(const Map &map, V p) const {
    return map.sample(.5f + dot(p, u) / scale, .5f - dot(p, v) / scale);
  }
  V offset(V p) const { return axis * (amount * (texel(*height, p).x - .5f)); }
  void apply(Ink &m, V &n, V p, const Basis &axes) const {
    if (color)
      m.color = m.color * texel(*color, p);
    if (roughness)
      m.rough = texel(*roughness, p).x;
    if (normal) {
      V q = texel(*normal, p) * 2 - V(1);
      V a = axes(u), t = unit(a - n * dot(a, n));
      if (dot(t, t) > .99f) {
        V b = cross(n, t);
        if (dot(b, axes(v)) < 0)
          b = -b;
        n = unit(t * q.x + b * q.y + n * max(.01f, q.z));
      }
    }
    V bump;
    if (pattern == Wood) {
      // A board sawn beside the pith: growth rings a few millimetres apart, each
      // darkening towards its edge, with long fibres and fine open pores along Y.
      V q = p * (50 / scale);
      float drift = noise(q * V(.03f, .006f, .03f));
      float ring = (length(V(q.x + 74, 0, q.z + 41)) + .035f * q.y + 4.2f * drift +
                    .5f * noise(q * V(.16f, .016f, .16f))) / 3.1f;
      float age = ring - floorf(ring), year = noise(V(floorf(ring) * .73f, 5, 9));
      float late = ease(.12f, .90f, age) * (1 - ease(.93f, 1, age));
      float fibre = noise(q * V(1.3f, .022f, 1.3f)) + .5f * noise(q * V(4.1f, .07f, 4.1f));
      auto pore = field(q * V(3.6f, .11f, 3.6f));
      float open = ease(.30f, .72f, pore.value);
      m.color *= std::clamp(1.06f + .16f * drift + .15f * fibre - (.30f + .16f * year) * late -
                                .34f * open,
                            .2f, 1.6f);
      m.rough += .05f * open - .03f * late;
      bump = pore.grad * V(.018f, .001f, .018f);
    } else if (pattern == Brushed) {
      float grain = noise(p * V(.03f, 9, 9));
      float dull = noise(p * .26f);
      m.rough += .045f * grain + .024f * dull;
      bump = field(p * V(.11f, 10, 10)).grad * V(.0001f, .0022f, .0022f);
    } else if (pattern == Glaze) {
      auto f = field(p * 1.6f);
      bump = f.grad * .006f;
      m.rough += f.value * .02f;
    } else if (pattern == Foam) {
      float r = length(V(p.x, 0, p.z));
      V q = turn(p, .85f * expf(-r * .08f) + .22f * noise(p * .13f));
      auto fine = field(p * 7.5f);
      float mottling = .50f * noise(q * .26f) + .24f * noise(q * .67f) + .13f * noise(p * 2.3f) +
                       .11f * fine.value;
      float edge = ease(22, 26, r), center = 1 - ease(1, 4, r);
      float hue = sat(.56f + .70f * mottling - .42f * edge - .6f * center);
      m.color = m.color * mix(V(.24f, .11f, .05f), V(1.25f, 1.56f, 1.3f), hue);
      m.rough = mix(.14f, .42f, hue);
      bump = fine.grad * .031f + field(q * .88f).grad * .034f;
    } else if (pattern == Liquid) {
      auto f = field(p * V(2.9f, .38f, 2.9f));
      bump = f.grad * .042f;
      m.color *= 1 + .53f * f.value;
    } else if (pattern == Weave) {
      float x = tau * dot(u, p) / scale, y = tau * dot(v, p) / scale;
      float warp = cosf(x), weft = cosf(y);
      float over = .5f + .5f * warp * weft;
      float thread = mix(cosf(2 * x), cosf(2 * y), over);
      m.color *= .85f + .13f * thread + .055f * noise(p * 3);
      m.rough += .06f * thread;
      bump = u * (.19f * (1 - over) * sinf(2 * x)) + v * (.19f * over * sinf(2 * y));
    } else if (pattern == Peel) {
      auto pores = field(p * 3.1f);
      float mottling = noise(p * .54f);
      m.color *= 1 + .23f * mottling + .085f * pores.value;
      m.rough += .095f * pores.value;
      bump = pores.grad * .042f;
    }
    m.color = vmin(m.color, 1);
    m.rough = sat(m.rough);
    n = unit(n + axes(bump));
  }
};
inline Ink floorInk(V p, V color, float rough, bool marble, V &n) {
  if (marble) {
    V q = p * 1.45f;
    float vein = q.x + .61f * q.z + .67f * noise(q) + .28f * noise(q * 3.6f) +
                 .09f * noise(q * 11) + .024f * noise(q * 48);
    float line = abs(fract(vein * .36f) - .5f);
    color *= 1 - .32f * bell(line / .032f) - .32f * bell(line / .006f) + .09f * noise(q * 2) +
             .03f * noise(q * 28);
    n = unit(n + field(q * 57).grad * .004f);
  }
  return {vmin(color, 1), 0, rough, 1, 0, 0, 0};
}
} // namespace workbench
