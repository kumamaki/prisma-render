#pragma once
#include "scene.hpp"
#include <prisma/photoreal.hpp>

namespace workbench {
inline std::string assetPath(Reader &reader) {
  auto s = reader.read<std::string>();
  if (s == "-")
    return {};
  if (s.size() % 2 || s.size() > 16384)
    throw std::invalid_argument("invalid path");
  auto digit = [](char c) -> int {
    if (c >= '0' && c <= '9')
      return c - '0';
    if (c >= 'a' && c <= 'f')
      return c - 'a' + 10;
    throw std::invalid_argument("invalid path encoding");
  };
  std::string path;
  for (size_t i = 0; i < s.size(); i += 2) {
    char c = char(digit(s[i]) * 16 + digit(s[i + 1]));
    if (!c)
      throw std::invalid_argument("invalid path");
    path.push_back(c);
  }
  return path;
}

struct Map {
  int w = 0, h = 0;
  std::vector<V> texels;
  Map(const std::string &path, bool color, size_t &budget) {
    std::ifstream file(path, std::ios::binary);
    std::string magic;
    int limit = 0;
    if (!(file >> magic >> w >> h >> limit) || magic != "P6" || w < 1 || h < 1 || w > 4096 ||
        h > 4096 || limit != 255 || file.get() != '\n' || size_t(w * h) > budget)
      throw std::runtime_error("expected P6 RGB8 texture within budget");
    budget -= w * h;
    texels.reserve(w * h);
    auto channel = [&]() {
      int byte = file.get();
      if (byte < 0)
        throw std::runtime_error("short texture");
      float x = byte / 255.f;
      return !color ? x : x <= .04045f ? x / 12.92f : powf((x + .055f) / 1.055f, 2.4f);
    };
    for (int i = 0; i < w * h; ++i)
      texels.push_back({channel(), channel(), channel()});
  }
  V sample(float u, float v) const {
    float x = fract(u) * w - .5f, y = fract(v) * h - .5f;
    int i = (int(floorf(x)) + w) % w, j = (int(floorf(y)) + h) % h;
    auto row = [&](int r) { return mix(texels[r * w + i], texels[r * w + (i + 1) % w], fract(x)); };
    return mix(row(j), row((j + 1) % h), fract(y));
  }
};
struct Maps {
  size_t budget = 16 * 1024 * 1024;
  std::map<std::pair<std::string, bool>, Map> cache;
  const Map *load(Reader &r, bool color = false) {
    auto path = assetPath(r);
    return path.empty() ? nullptr
                        : &cache.try_emplace({path, color}, path, color, budget).first->second;
  }
};

struct Texture {
  enum Pattern { Plain, Wood, Brushed, Glaze, Foam, Liquid, Concrete };
  int pattern;
  V u, v, axis;
  float scale, amount;
  const Map *color, *roughness, *normal, *height;
  Texture(Reader &r, Maps &maps) : pattern(r.count(Concrete)) {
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
      float warp = noise(p * V(.085f, .014f, .085f));
      float ring = length(V(p.x + 6, 0, p.z + 2)) + .95f * warp + .3f * noise(p * .17f);
      float stripe = .5f + .5f * cosf(5.7f * ring);
      auto pore = field(p * V(6, .36f, 6));
      float grain = noise(p * V(1.5f, .037f, 1.5f));
      m.color *= std::clamp(1 + .52f * grain + .34f * warp - .38f * sq(stripe) -
                                .56f * ease(.25f, .74f, pore.value),
                            .18f, 1.8f);
      m.rough += .06f * grain + .06f * pore.value;
      bump = pore.grad * V(.023f, .002f, .023f);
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
    } else if (pattern == Concrete) {
      // Cast architectural concrete: broad trowel mottle, fine mineral aggregate,
      // and sparse formwork micro-pinholes.
      float broad = noise(p * .18f) * .6f + noise(p * .52f) * .4f;
      auto aggregate = field(p * 3.8f);
      auto fine = field(p * 11.5f);
      float pore = smooth(.58f, .86f, noise(p * 2.7f + V(9.1f, -3.4f, 5.7f)));
      m.color *= std::clamp(1.f + .095f * broad + .042f * aggregate.value - .14f * pore, .68f, 1.18f);
      m.rough += .06f + .05f * aggregate.value + .07f * pore;
      bump = aggregate.grad * .014f + fine.grad * .009f;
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
  return {vmin(color, 1), 0, rough, 1, 0, 0, 0, {}};
}
} // namespace workbench
