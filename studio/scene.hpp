#pragma once
#include <prisma/geometry.hpp>
#include <prisma/optics.hpp>
#include <prisma/render.hpp>
#include <map>
#include <memory>
#include <sstream>

namespace workbench {
using namespace prisma;
struct Ink {
  V color;
  float metal, rough, ior, grain, coat, anisotropy;
  V emission{};
};
struct Instance {
  std::shared_ptr<const Mesh> shape;
  V pos;
  Basis axes;
  int ink;
};
struct Reader {
  std::istringstream input;
  explicit Reader(const std::string &s) : input(s) {}
  template <class T> T read() {
    T x;
    if (!(input >> x))
      throw std::invalid_argument("missing or invalid field");
    return x;
  }
  int count(int max = 256) {
    int x = read<int>();
    if (x < 0 || x > max)
      throw std::invalid_argument("count " + std::to_string(x) + " outside 0.." +
                                  std::to_string(max));
    return x;
  }
  float number() {
    float x = read<float>();
    if (!(abs(x) <= 100000))
      throw std::invalid_argument("number out of range");
    return x;
  }
  V vec() { return {number(), number(), number()}; }
  void end() {
    input >> std::ws;
    if (!input.eof())
      throw std::invalid_argument("trailing fields");
  }
};

// Private, numeric interchange with the Python front end. Never evaluate scene text.
inline Mesh makeShape(Reader &r, bool allowMirror = true) {
  namespace g = prisma::geometry;
  auto kind = r.read<std::string>();
  int sides = r.count();
  if (kind == "mirror" && allowMirror)
    return g::mirror(makeShape(r, false), sides);
  if (kind == "indexed") {
    int n = r.count(98304), f = r.count(32768);
    if (n < 3 || f < 1)
      throw std::invalid_argument("empty indexed mesh");
    std::vector<V> points(n);
    for (auto &p : points)
      p = r.vec();
    Mesh m;
    for (int i = 0; i < f; i++) {
      V a = points[r.count(n - 1)], b = points[r.count(n - 1)], c = points[r.count(n - 1)];
      V normal = unit(cross(b - a, c - a));
      if (dot(normal, normal) < .99f)
        throw std::invalid_argument("degenerate boolean face");
      int start = m.put({a, normal});
      m.put({b, normal});
      m.put({c, normal});
      m.face(start, start + 1, start + 2, Solid);
    }
    if (int(m.faces.size()) != f)
      throw std::invalid_argument("degenerate boolean face");
    return m;
  }
  if (kind == "box") {
    V size = r.vec();
    float corner = r.number(), bevel = r.number();
    return g::box(size, corner, bevel, sides);
  }
  if (kind == "cylinder") {
    float radius = r.number(), height = r.number(), bevel = r.number();
    return g::cylinder(radius, height, bevel, sides);
  }
  if (kind == "sphere")
    return g::sphere(r.number(), sides);
  if (kind == "torus") {
    float radius = r.number(), tube = r.number();
    return g::torus(radius, tube, sides, r.count());
  }
  if (kind == "plate") {
    int nx = r.count(), nz = r.count();
    float pitch = r.number(), height = r.number(), radius = r.number();
    return g::drilledPlate(nx, nz, pitch, height, radius, sides);
  }
  if (kind == "lathe") {
    std::vector<g::Section> profile(r.count());
    for (auto &s : profile)
      s = {r.number(), r.number()};
    bool closed = r.count(1), smooth = r.count(1);
    return g::lathe(profile, sides, closed, smooth);
  }
  if (kind == "sweep" || kind == "extrude") {
    float size = r.number();
    std::vector<V> path(r.count());
    for (auto &p : path)
      p = r.vec();
    if (kind == "sweep")
      return g::sweep(path, size, sides);
    return g::extrude(path, size);
  }
  throw std::invalid_argument("unknown primitive");
}

inline bool compatible(const Mesh &a, const Mesh &b) {
  if (&a == &b)
    return true;
  if (a.points.size() != b.points.size() || a.faces.size() != b.faces.size())
    return false;
  for (size_t i = 0; i < a.faces.size(); i++) {
    auto x = a.faces[i], y = b.faces[i];
    if (x.a != y.a || x.b != y.b || x.c != y.c)
      return false;
  }
  return true;
}
inline bool equal(V a, V b) { return a.x == b.x && a.y == b.y && a.z == b.z; }

struct Scene {
  Mesh mesh;
  std::vector<Ink> palette;
  std::vector<Instance> objects;
  std::map<std::string, std::shared_ptr<const Mesh>> cache;
  std::string update(Reader &r) {
    // Parse and validate everything before touching the live scene. Retain only
    // shapes referenced by this revision, even in an indefinite editing session.
    std::vector<Ink> materials(r.count());
    if (materials.empty())
      throw std::invalid_argument("empty palette");
    for (auto &m : materials)
      m = {r.vec(),    r.number(), r.number(), r.number(),
           r.number(), r.number(), r.number(), r.vec()};
    std::vector<Instance> next(r.count(2048));
    if (next.empty())
      throw std::invalid_argument("no parts");
    decltype(cache) used;
    size_t vertices = 0, triangles = 0;
    bool rebuild = next.size() != objects.size();
    for (size_t i = 0; i < next.size(); i++) {
      auto &obj = next[i];
      obj.ink = r.count(int(materials.size()) - 1);
      obj.pos = r.vec();
      obj.axes = {r.vec(), r.vec(), r.vec()};
      std::string key;
      if (!std::getline(r.input, key, ';'))
        throw std::invalid_argument("missing shape");
      auto &ptr = used[key];
      if (!ptr) {
        if (auto it = cache.find(key); it != cache.end())
          ptr = it->second;
        else {
          Reader fields(key);
          Mesh shape;
          try {
            shape = makeShape(fields);
            fields.end();
          } catch (const std::invalid_argument &error) {
            throw std::invalid_argument("part " + std::to_string(i) + " (" +
                                        key.substr(1, key.find(' ', 1) - 1) + "): " + error.what());
          }
          if (shape.faces.empty())
            throw std::invalid_argument("empty primitive");
          ptr = std::make_shared<Mesh>(std::move(shape));
        }
      }
      obj.shape = ptr;
      vertices += ptr->points.size();
      triangles += ptr->faces.size();
      if (vertices > 1500000 || triangles > 1000000)
        throw std::invalid_argument("scene exceeds mesh budget");
      if (!rebuild && !compatible(*objects[i].shape, *ptr))
        rebuild = true;
    }
    r.end();
    Mesh fresh;
    Mesh &dest = rebuild ? fresh : mesh;
    if (rebuild) {
      dest.points.resize(vertices, Vertex({}));
      dest.faces.reserve(triangles);
    }
    int offset = 0;
    bool refit = false;
    for (size_t i = 0; i < next.size(); i++) {
      const auto &o = next[i];
      const auto &shape = *o.shape;
      if (rebuild) {
        for (auto f : shape.faces)
          dest.faces.push_back({offset + f.a, offset + f.b, offset + f.c, Solid});
      } else {
        const auto &prev = objects[i];
        if (o.shape == prev.shape && equal(prev.pos, o.pos) && equal(prev.axes.x, o.axes.x) &&
            equal(prev.axes.y, o.axes.y) && equal(prev.axes.z, o.axes.z)) {
          offset += int(shape.points.size());
          continue;
        }
        refit = true;
      }
      // Store instance index, not material or face order: build() reorders faces.
      for (const auto &v : shape.points)
        dest.points[offset++] =
            Vertex((o.axes(v.p) + o.pos) * .01f, o.axes(v.n), v.p, V(float(i), 0, 0));
    }
    if (rebuild) {
      fresh.build();
      mesh = std::move(fresh);
    } else if (refit)
      mesh.refit();
    cache.swap(used);
    palette.swap(materials);
    objects.swap(next);
    return rebuild ? "build" : refit ? "refit" : "reuse";
  }
};
} // namespace workbench
