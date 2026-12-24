#pragma once
#include <iostream>
#include <prisma/geometry.hpp>
#include "simulation.hpp"
#include <prisma/hull.hpp>
#include <prisma/optics.hpp>
#include <prisma/render.hpp>
#include "image.hpp"
#include "world.hpp"
#include <cstring>
#include <map>
#include <memory>
#include <sstream>

namespace workbench {
using namespace prisma;
struct Ink {
  V color;
  float metal, rough, ior, grain, coat, anisotropy;
};
// What an imported material adds to its Ink. Coordinates come from the mesh.
struct Skin {
  enum Alpha { Opaque, Mask, Blend };
  Sampler color, surface, normal, glow; // surface: roughness in G, metal in B
  V emission;
  int alpha = Opaque;
  float cutoff = .5f, opacity = 1, bump = 1;
  bool lit = false; // emission is not zero
  // Fraction of light the surface stops at this point.
  float cover(const Vertex &v) const {
    float a = 1;
    if (color)
      color.sample(v.attr.y, v.attr.z, true, &a);
    a *= opacity;
    return alpha == Mask ? float(a >= cutoff) : a;
  }
  void apply(Ink &m, const Vertex &v) const {
    if (color)
      m.color = m.color * color.sample(v.attr.y, v.attr.z, true);
    if (surface) {
      const V s = surface.sample(v.attr.y, v.attr.z, false);
      m.rough *= s.y;
      m.metal *= s.z;
    }
  }
  V light(const Vertex &v) const {
    return glow ? emission * glow.sample(v.attr.y, v.attr.z, true) : emission;
  }
  V bend(V n, V tangent, float side, const Vertex &v) const {
    if (!(dot(tangent, tangent) > .5f))
      return n;
    const V q = normal.sample(v.attr.y, v.attr.z, false) * 2 - V(1);
    // Image rows run down, so the green channel points against v.
    return unit(tangent * (q.x * bump) - cross(n, tangent) * (side * q.y * bump) +
                n * max(.01f, q.z));
  }
};
struct Instance {
  std::shared_ptr<const Mesh> shape;
  V pos;
  Basis axes;
  int ink;
};
// A light stored in an imported file. Intensity per steradian at one metre,
// or irradiance for a sun.
struct Lamp {
  enum Kind { Sun, Point, Spot };
  int kind;
  V p, direction, rgb;
  float inner, outer; // cosines of the cone
};
// Triangles that see-through materials use, so shadow rays can skip them.
inline constexpr Kind Cutout = Accent;
struct Reader {
  std::istringstream input;
  explicit Reader(const std::string &s) : input(s) {}
  template <class T> T read() {
    T x;
    if (!(input >> x))
      throw std::invalid_argument("missing or invalid field");
    return x;
  }
  int count(int max = 1 << 24) {
    int x = read<int>();
    if (x < 0 || x > max)
      throw std::invalid_argument("count " + std::to_string(x) + " outside 0.." +
                                  std::to_string(max));
    return x;
  }
  float number() {
    float x = read<float>();
    if (!(abs(x) <= 1e9f))
      throw std::invalid_argument("number out of range");
    return x;
  }
  V vec() { return {number(), number(), number()}; }
  // Optional trailing "name value" pairs. Absent names keep the reference
  // renderer bit for bit, so older recipes and checksums stay valid.
  std::map<std::string, float> options;
  void readOptions() {
    std::string key;
    while (input >> key) {
      if (options.contains(key))
        throw std::invalid_argument("repeated option " + key);
      options[key] = number();
    }
    input.clear(std::ios::eofbit);
  }
  float option(const std::string &key, float fallback, float lo, float hi) {
    auto it = options.find(key);
    if (it == options.end())
      return fallback;
    float x = it->second;
    options.erase(it);
    if (!(x >= lo && x <= hi))
      throw std::invalid_argument("option out of range: " + key);
    return x;
  }
  void endOptions() {
    if (!options.empty())
      throw std::invalid_argument("unknown option " + options.begin()->first);
  }
  void end() {
    input >> std::ws;
    if (!input.eof())
      throw std::invalid_argument("trailing fields");
  }
};

// A primitive of an imported file, read where the file already has it: the
// front end sends offsets and types, never vertices.
inline Mesh bufferShape(Reader &r) {
  struct Column {
    std::vector<unsigned char> data;
    uint64_t stride = 0;
    int type = 0, width = 0;
    bool unit = false;
    explicit operator bool() const { return !data.empty(); }
    static int bytes(int type) { return type >= 5125 ? 4 : type >= 5122 ? 2 : 1; }
    float real(size_t row, int k) const {
      const auto *p = &data[row * stride + size_t(k) * bytes(type)];
      auto as = [&](auto x, float most) {
        std::memcpy(&x, p, sizeof(x));
        return unit ? max(float(x) / most, -1.f) : float(x);
      };
      switch (type) {
      case 5120:
        return as(int8_t{}, 127);
      case 5121:
        return as(uint8_t{}, 255);
      case 5122:
        return as(int16_t{}, 32767);
      case 5123:
        return as(uint16_t{}, 65535);
      default:
        float f;
        std::memcpy(&f, p, 4);
        return f;
      }
    }
    uint32_t index(size_t row) const {
      const auto *p = &data[row * stride];
      uint32_t wide;
      uint16_t half;
      if (type == 5125)
        return std::memcpy(&wide, p, 4), wide;
      if (type == 5123)
        return std::memcpy(&half, p, 2), half;
      return *p;
    }
  };
  const bool cutout = r.count(1);
  const size_t vertices = r.count(1 << 30), triangles = r.count(1 << 30);
  const float scale = r.number();
  auto column = [&](size_t rows, int width) {
    Column c;
    auto path = decodePath(r.read<std::string>());
    if (path.empty())
      return c;
    const auto offset = r.read<uint64_t>();
    c.stride = r.read<uint64_t>();
    c.type = r.count(5126);
    c.unit = r.count(1);
    c.width = width;
    const uint64_t row = uint64_t(width) * Column::bytes(c.type);
    if (c.type < 5120 || c.type == 5124 || c.stride < row || c.stride > 4096 || !rows)
      throw std::invalid_argument("invalid buffer layout");
    c.data = readBytes(path, offset, c.stride * (rows - 1) + row);
    return c;
  };
  const Column position = column(vertices, 3), normal = column(vertices, 3),
               coordinate = column(vertices, 2), tint = column(vertices, 3),
               index = column(triangles * 3, 1);
  (void)r.read<uint64_t>(); // time stamp: part of the cache key only
  if (!position)
    throw std::invalid_argument("primitive without positions");
  Mesh m;
  m.points.reserve(vertices);
  m.faces.reserve(triangles);
  if (tint)
    m.tint.reserve(vertices);
  auto finite = [](V v) { return std::isfinite(v.x + v.y + v.z); };
  auto vec = [](const Column &c, size_t i) { return V{c.real(i, 0), c.real(i, 1), c.real(i, 2)}; };
  std::vector<bool> bad(vertices);
  for (size_t i = 0; i < vertices; ++i) {
    V p = vec(position, i) * scale, n = normal ? vec(normal, i) : V();
    if (!finite(p)) {
      bad[i] = true;
      p = {};
    }
    if (!finite(n))
      n = {};
    V attr;
    if (coordinate)
      attr = {0, coordinate.real(i, 0), coordinate.real(i, 1)};
    m.points.push_back({p, n, {}, finite(attr) ? attr : V()});
    if (tint)
      m.tint.push_back(vmax(vec(tint, i), 0));
  }
  for (size_t i = 0; i < triangles; ++i) {
    size_t corner[3];
    bool ok = true;
    for (int k = 0; k < 3; ++k) {
      corner[k] = index ? index.index(3 * i + k) : 3 * i + k;
      ok = ok && corner[k] < vertices && !bad[corner[k]];
    }
    if (ok)
      m.face(int(corner[0]), int(corner[1]), int(corner[2]), cutout ? Cutout : Solid);
  }
  return m;
}

// Private, numeric interchange with the Python front end. Never evaluate scene text.
inline Mesh makeShape(Reader &r, bool allowMirror = true, Checkpoints *checkpoints = nullptr) {
  namespace g = prisma::geometry;
  auto kind = r.read<std::string>();
  int sides = r.count();
  if (kind == "mirror" && allowMirror)
    return g::mirror(makeShape(r, false, checkpoints), sides);
  if (kind == "hull" || kind == "inflate") {
    V size = r.vec();
    auto mask = [&] {
      sculpt::Silhouette s;
      s.rows.resize(r.count(4096));
      for (auto &row : s.rows)
        row = r.read<std::string>();
      return s;
    };
    auto front = mask();
    return sculpt::visualHull(size, front, mask(), sides, kind == "inflate");
  }
  if (kind == "loft") {
    std::vector<sculpt::Section> profile(r.count());
    for (auto &s : profile)
      s = {r.number(), r.number(), r.number(), r.number(), r.number()};
    return sculpt::loft(profile, sides);
  }
  if (kind == "sculpt" || kind == "cloth" || kind == "liquid")
    return simulation(kind, sides, r, checkpoints);
  if (kind == "indexed") {
    int n = r.count(), f = r.count();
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
        continue; // no area, so nothing to see
      int start = m.put({a, normal});
      m.put({b, normal});
      m.put({c, normal});
      m.face(start, start + 1, start + 2, Solid);
    }
    return m;
  }
  if (kind == "buffer")
    return bufferShape(r);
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
    if (smooth)
      return g::lathe(g::curve(profile, closed), sides, closed, true, g::sharpCorner);
    return g::lathe(profile, sides, closed);
  }
  if (kind == "sweep" || kind == "extrude") {
    float size = r.number();
    std::vector<V> path(r.count());
    for (auto &p : path)
      p = r.vec();
    if (kind == "sweep")
      return g::sweep(r.count(1) ? g::curve(path) : path, size, sides);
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
    if (x.a != y.a || x.b != y.b || x.c != y.c || x.kind != y.kind)
      return false;
  }
  return true;
}
inline bool equal(V a, V b) { return a.x == b.x && a.y == b.y && a.z == b.z; }

struct Scene {
  Mesh mesh; // flattened copy, empty for an instanced scene
  World world;
  std::vector<Ink> palette;
  std::vector<Skin> skins; // empty, or one per palette entry
  std::vector<Lamp> lamps;
  bool cutouts = false;
  std::vector<Instance> objects;
  std::map<std::string, std::shared_ptr<Mesh>> cache;
  std::map<std::string, std::shared_ptr<const Image>> images;
  Checkpoints checkpoints;
  int skipped = 0; // shapes and images of this revision that could not be used

  Scene() = default;
  Scene(const Scene &) = delete;
  Scene &operator=(const Scene &) = delete;

  // The first surface that stops the light. Cutouts let some of it through:
  // a mask by its threshold, a blend in proportion, decided by `seed`.
  template <bool any = false>
  Contact trace(const World &w, Ray ray, float tmax, uint32_t seed) const {
    if (!cutouts) [[likely]]
      return w.trace<any>(ray, visible, tmax);
    if constexpr (any)
      if (auto h = w.trace<true>(ray, visible & ~(1u << Cutout), tmax); h.id >= 0)
        return h;
    const uint32_t select = any ? 1u << Cutout : visible;
    float start = 0;
    for (int layer = 0;; ++layer) {
      const V from = ray.at(start);
      Contact h = w.trace(Ray{from, ray.d}, select, tmax - start);
      h.t += start;
      if (h.id < 0 || w.kind(h) != Cutout || layer == 256)
        return h;
      const auto &skin = skins[objects[w.object(h)].ink];
      const float cover = skin.cover(w.sample(h));
      if (cover >= 1 || cover > u01(hash32(seed + 0x9e3779b9u * uint32_t(layer))))
        return h;
      start = h.t + w.away(from + ray.d * (h.t - start));
      if (start >= tmax) {
        h.id = -1;
        h.t = tmax;
        return h;
      }
    }
  }
  // Geometry interface of transportFromHit, with half-covered blends solid.
  Contact trace(Ray ray, uint32_t = visible, float tmax = 1.e15f) const {
    return trace(world, ray, tmax, 0);
  }
  bool contains(const Contact &h) const { return world.contains(h); }
  Kind kind(const Contact &h) const { return world.kind(h); }
  V geometricNormal(const Contact &h) const { return world.geometricNormal(h); }
  Vertex sample(const Contact &h) const {
    Vertex v = world.sample(h);
    if (!skins.empty())
      v.local = world.tint(h); // imported surfaces have no procedural pattern
    return v;
  }

  // Past this, when copies would dominate, keep one BVH per shape. Below it
  // nothing changes: the flat mesh gives the recorded pixels.
  static bool instance(size_t vertices, size_t triangles, size_t unique) {
    if (vertices <= 1500000 && triangles <= 1000000)
      return false;
    return triangles > 8000000 || vertices > 12000000 || triangles > unique + unique / 2;
  }
  std::string update(Reader &r) {
    // Parse and validate everything before touching the live scene. Retain only
    // shapes referenced by this revision, even in an indefinite editing session.
    std::vector<Ink> materials(r.count());
    if (materials.empty())
      throw std::invalid_argument("empty palette");
    for (auto &m : materials)
      m = {r.vec(), r.number(), r.number(), r.number(), r.number(), r.number(), r.number()};
    std::vector<Instance> next(r.count());
    if (next.empty())
      throw std::invalid_argument("no parts");
    decltype(cache) used;
    std::vector<std::shared_ptr<Mesh>> shapes; // in order of first use
    int missing = 0;
    size_t vertices = 0, triangles = 0, unique = 0;
    bool rebuild = next.size() != objects.size() || world.instanced();
    for (size_t i = 0; i < next.size(); i++) {
      auto &obj = next[i];
      obj.ink = r.count(int(materials.size()) - 1);
      obj.pos = r.vec();
      obj.axes = {r.vec(), r.vec(), r.vec()};
      std::string key;
      if (!std::getline(r.input, key, ';'))
        throw std::invalid_argument("missing shape");
      std::shared_ptr<Mesh> ptr;
      if (key.size() > 2 && key[1] == '@') {
        // A repeated shape names its first use instead of sending it again.
        Reader fields(key.substr(2));
        ptr = shapes.at(fields.count(int(shapes.size()) - 1));
      } else {
        auto &slot = used[key];
        if (!slot) {
          if (auto it = cache.find(key); it != cache.end())
            slot = it->second;
          else {
            Reader fields(key);
            Mesh shape;
            try {
              shape = makeShape(fields, true, &checkpoints);
              fields.end();
            } catch (const std::invalid_argument &error) {
              throw std::invalid_argument("part " + std::to_string(i) + " (" +
                                          key.substr(1, key.find(' ', 1) - 1) +
                                          "): " + error.what());
            }
            slot = std::make_shared<Mesh>(std::move(shape));
          }
          shapes.push_back(slot);
          unique += slot->faces.size();
        }
        ptr = slot;
      }
      obj.shape = ptr;
      missing += ptr->faces.empty();
      vertices += ptr->points.size();
      triangles += ptr->faces.size();
      if (!rebuild && !compatible(*objects[i].shape, *ptr))
        rebuild = true;
    }
    if (!triangles)
      throw std::invalid_argument("no visible geometry");
    decltype(images) pictures;
    std::vector<Skin> coats;
    std::vector<Lamp> lights;
    bool holes = false;
    readSkins(r, materials.size(), pictures, coats, lights, holes, missing);
    r.end();
    std::string mode = "build";
    if (instance(vertices, triangles, unique)) {
      std::vector<Mesh *> bare;
      for (auto &shape : shapes)
        if (!shape->built() && !shape->faces.empty())
          bare.push_back(shape.get());
      prisma::detail::parallelRows(int(bare.size()), defaultWorkers(),
                                   [&](int i) { bare[i]->build(); });
      std::vector<std::pair<const Mesh *, Placement>> list;
      for (auto &o : next)
        list.emplace_back(o.shape.get(),
                          o.shape->faces.empty() ? Placement({}, {V(), V(), V()})
                                                 : Placement(o.pos, o.axes));
      World fresh;
      fresh.place(std::move(list));
      world = std::move(fresh);
      mesh = {};
    } else
      mode = flatten(next, vertices, triangles, rebuild);
    cache.swap(used);
    images.swap(pictures);
    palette.swap(materials);
    skins.swap(coats);
    lamps.swap(lights);
    objects.swap(next);
    cutouts = holes;
    skipped = missing;
    return mode;
  }

private:
  void readSkins(Reader &r, size_t slots, decltype(images) &pictures, std::vector<Skin> &coats,
                 std::vector<Lamp> &lights, bool &holes, int &missing) {
    std::string word;
    if (!(r.input >> word)) {
      r.input.clear(std::ios::eofbit);
      return;
    }
    if (word != "skins")
      throw std::invalid_argument("trailing fields");
    std::vector<const Image *> table(r.count());
    struct File {
      std::string path;
      uint64_t offset, size;
      std::shared_ptr<const Image> *slot;
      std::string error;
    };
    std::vector<File> files;
    std::vector<std::shared_ptr<const Image> *> places;
    for (size_t i = 0; i < table.size(); ++i) {
      std::string path;
      uint64_t offset = 0, size = 0, stamp = 0;
      if (!(r.input >> path >> offset >> size >> stamp))
        throw std::invalid_argument("invalid image");
      auto key = path + " " + std::to_string(offset) + " " + std::to_string(size) + " " +
                 std::to_string(stamp);
      const auto [entry, fresh] = pictures.try_emplace(key);
      places.push_back(&entry->second);
      if (!fresh)
        continue;
      if (auto it = images.find(key); it != images.end())
        entry->second = it->second;
      else
        files.push_back({decodePath(path), offset, size, &entry->second, {}});
    }
    prisma::detail::parallelRows(int(files.size()), defaultWorkers(), [&](int i) {
      auto &f = files[i];
      try {
        *f.slot = std::make_shared<Image>(f.path, f.offset, f.size);
      } catch (const std::exception &error) {
        f.error = error.what(); // the plain colour of the material still applies
      }
    });
    for (auto &f : files)
      if (!f.error.empty()) {
        ++missing;
        std::cerr << "image left out: " << f.path << " at " << f.offset << ": " << f.error << '\n';
      }
    for (size_t i = 0; i < table.size(); ++i)
      table[i] = places[i]->get();
    coats.resize(slots);
    for (int n = r.count(); n > 0; --n) {
      auto &skin = coats.at(r.count(int(slots) - 1));
      skin.emission = r.vec();
      skin.lit = max(skin.emission.x, max(skin.emission.y, skin.emission.z)) > 0;
      skin.alpha = r.count(Skin::Blend);
      skin.cutoff = r.number();
      skin.opacity = r.number();
      skin.bump = r.number();
      holes |= skin.alpha != Skin::Opaque;
      for (Sampler *map : {&skin.color, &skin.surface, &skin.normal, &skin.glow}) {
        const int index = r.read<int>();
        if (index < 0)
          continue;
        map->image = table.at(index);
        for (int &wrap : map->wrap)
          wrap = r.count(Sampler::Mirror);
        for (float &x : map->matrix)
          x = r.number();
      }
    }
    lights.resize(r.count());
    for (auto &l : lights)
      l = {r.count(Lamp::Spot), r.vec() * .01f, unit(r.vec()), r.vec(), r.number(), r.number()};
  }
  std::string flatten(const std::vector<Instance> &next, size_t vertices, size_t triangles,
                      bool rebuild) {
    Mesh fresh;
    Mesh &dest = rebuild ? fresh : mesh;
    const bool painted = std::any_of(next.begin(), next.end(),
                                     [](auto &o) { return !o.shape->tint.empty(); });
    if (rebuild) {
      dest.points.resize(vertices, Vertex({}));
      dest.faces.reserve(triangles);
    }
    dest.tint.assign(painted ? vertices : 0, V(1));
    int offset = 0;
    bool refit = false;
    for (size_t i = 0; i < next.size(); i++) {
      const auto &o = next[i];
      const auto &shape = *o.shape;
      const Placement place(o.pos, o.axes);
      if (painted)
        std::copy(shape.tint.begin(), shape.tint.end(), dest.tint.begin() + offset);
      if (rebuild) {
        for (auto f : shape.faces)
          dest.faces.push_back(place.mirrored
                                   ? Face{offset + f.a, offset + f.c, offset + f.b, f.kind}
                                   : Face{offset + f.a, offset + f.b, offset + f.c, f.kind});
      } else {
        const auto &prev = objects[i];
        if (place.mirrored != Placement(prev.pos, prev.axes).mirrored)
          return flatten(next, vertices, triangles, true);
        if (o.shape == prev.shape && equal(prev.pos, o.pos) && equal(prev.axes.x, o.axes.x) &&
            equal(prev.axes.y, o.axes.y) && equal(prev.axes.z, o.axes.z)) {
          offset += int(shape.points.size());
          continue;
        }
        refit = true;
      }
      // Store instance index, not material or face order: build() reorders faces.
      for (const auto &v : shape.points)
        dest.points[offset++] = Vertex((o.axes(v.p) + o.pos) * .01f, place.normal(v.n), v.p,
                                       V(float(i), v.attr.y, v.attr.z));
    }
    if (rebuild) {
      fresh.build();
      mesh = std::move(fresh);
    } else if (refit)
      mesh.refit();
    world.wrap(mesh);
    return rebuild ? "build" : refit ? "refit" : "reuse";
  }
};
} // namespace workbench
