#pragma once
#include "textures.hpp"
#include <bit>

namespace workbench {
// Mirror PhotoSet::displace in local millimetres. Keep original points for
// texture lookup while using displaced geometry for tangents and bounds.
inline Mesh displaced(const Mesh &source, const Texture &tex) {
  Mesh result;
  result.points = source.points;
  result.faces = source.faces;
  for (auto &v : result.points) {
    v.p += tex.offset(v.p);
    v.n = {};
  }
  for (auto face : result.faces) {
    auto &a = result.points[face.a], &b = result.points[face.b], &c = result.points[face.c];
    V g = cross(b.p - a.p, c.p - a.p);
    if (dot(g, g) < 1.e-18f)
      throw std::invalid_argument("displacement collapsed a face");
    a.n += g;
    b.n += g;
    c.n += g;
  }
  for (auto &v : result.points) {
    v.n = unit(v.n);
    if (dot(v.n, v.n) < .99f)
      throw std::invalid_argument("invalid displaced normal");
  }
  return result;
}

// One padded micro-chart per triangle. Vertex order and chart order must match
// the unindexed glTF primitives emitted by portable.py.
inline std::vector<char> bake(const Scene &scene, Reader &r) {
  int tile = r.count(64), side = r.count(4096);
  if (tile < 6 || side < tile || side % tile)
    throw std::invalid_argument("invalid bake dimensions");
  Maps maps;
  Texture tex(r, maps);
  int count = r.count(int(scene.objects.size()));
  size_t plane = size_t(side) * side * 3;
  std::vector<char> out(plane * 3);
  auto byte = [](float v) { return char(int(sat(v) * 255 + .5f)); };
  auto srgb = [](float v) {
    return v <= .0031308f ? 12.92f * v : 1.055f * powf(v, 1.f / 2.4f) - .055f;
  };
  int chart = 0;
  for (int i = 0; i < count; ++i) {
    const auto &obj = scene.objects[r.count(int(scene.objects.size()) - 1)];
    Mesh relief;
    if (tex.height)
      relief = displaced(*obj.shape, tex);
    const auto &m = tex.height ? relief : *obj.shape;
    for (auto face : m.faces) {
      int x0 = chart % (side / tile) * tile, y0 = chart / (side / tile) * tile;
      if (y0 >= side)
        throw std::invalid_argument("atlas overflow");
      ++chart;
      auto &a = m.points[face.a], &b = m.points[face.b], &c = m.points[face.c];
      V du = b.p - a.p, dv = c.p - a.p;
      auto tangent = [&](V n) {
        V t = du - n * dot(n, du);
        return length(t) > 1.e-6f ? unit(t) : perp(n);
      };
      auto sign = [&](V n, V t) { return dot(cross(n, t), dv) < 0 ? -1.f : 1.f; };
      for (auto v : {a, b, c}) {
        V t = tangent(v.n);
        for (float f : {t.x, t.y, t.z, sign(v.n, t)}) {
          auto word = std::bit_cast<std::array<char, 4>>(f);
          out.insert(out.end(), word.begin(), word.end());
        }
      }
      for (int y = 0; y < tile; ++y)
        for (int x = 0; x < tile; ++x) {
          float u = max(0.f, float(x - 1) / (tile - 3)), v = max(0.f, float(y - 1) / (tile - 3));
          float total = max(1.f, u + v);
          u /= total;
          v /= total;
          V n = unit(a.n * (1 - u - v) + b.n * u + c.n * v);
          V t = tangent(n), bit = cross(n, t) * sign(n, t), bumped = n;
          Ink ink = scene.palette[obj.ink];
          const auto &points = obj.shape->points;
          V local = tex.height ? points[face.a].p * (1 - u - v) + points[face.b].p * u +
                                     points[face.c].p * v
                               : a.p + du * u + dv * v;
          tex.apply(ink, bumped, local, Basis{});
          size_t j = 3 * ((y0 + y) * side + x0 + x);
          V normal{dot(bumped, t), dot(bumped, bit), dot(bumped, n)};
          for (int k = 0; k < 3; ++k) {
            out[j + k] = byte(srgb(ink.color[k]));
            out[plane + j + k] = k == 1 ? byte(ink.rough) : char(255);
            out[2 * plane + j + k] = byte(.5f + .5f * normal[k]);
          }
        }
    }
  }
  r.end();
  return out;
}
} // namespace workbench
