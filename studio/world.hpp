#pragma once
#include <prisma/render.hpp>
#include <memory>

namespace workbench {
using namespace prisma;

// Affine placement of a shape. Studio parts are rigid; imported nodes may also
// scale, shear or mirror. Shapes are in mm and the world is in dm.
struct Placement {
  V pos;
  Basis axes, normals; // normals: inverse transpose of axes, not normalized
  bool rigid = true, mirrored = false;
  bool relief = false; // points keep their undisplaced position in `local`
  Placement() = default;
  Placement(V pos, Basis axes) : pos(pos), axes(axes) {
    const V x = cross(axes.y, axes.z), y = cross(axes.z, axes.x), z = cross(axes.x, axes.y);
    const float det = dot(axes.x, x);
    auto near = [](float a, float b) { return abs(a - b) < 1e-4f; };
    rigid = near(dot(axes.x, axes.x), 1) && near(dot(axes.y, axes.y), 1) &&
            near(dot(axes.z, axes.z), 1) && near(dot(axes.x, axes.y), 0) &&
            near(dot(axes.y, axes.z), 0) && near(dot(axes.z, axes.x), 0) && det > 0;
    mirrored = det < 0;
    normals = abs(det) > 1e-30f ? Basis{x / det, y / det, z / det} : Basis{V(), V(), V()};
  }
  bool flat() const { return !dot(normals.x, normals.x); }
  V point(V p) const { return (axes(p) + pos) * .01f; }
  V normal(V n) const { return rigid ? axes(n) : unit(normals(n)); }
  // World to shape. The rows of the inverse are the columns of its transpose.
  V local(V d) const { return {dot(normals.x, d), dot(normals.y, d), dot(normals.z, d)}; }
};

struct Contact : Hit {
  int instance = -1; // set by instanced worlds only
};

// What rays see. A small scene is one flattened mesh, the fastest layout and
// the reference for every recorded image. A large scene with repeated shapes
// keeps one BVH per shape and a tree over the placed copies, so the thousandth
// column costs a box and a matrix instead of its triangles.
class World {
  struct Body {
    const Mesh *mesh;
    Placement place;
    Box box;
  };
  struct Fork {
    Box box[2];
    int child[2]; // fork, or ~body
  };
  const Mesh *flat = nullptr;
  std::vector<Body> bodies;
  std::vector<Fork> forks;
  std::vector<int> owner; // body slot -> instance
  Box all;
  size_t count = 0;
  // Relative rounding of hit points. It matters only for scenes far larger
  // than the fixed ray offset was chosen for.
  float grain = 0;
  void settle() {
    const V far = vmax(bounds().hi, -bounds().lo);
    grain = max(far.x, max(far.y, far.z)) > 500 ? 5e-7f : 0;
  }

  int split(std::vector<int> &order, int from, int to, int depth) {
    if (to - from == 1)
      return ~from;
    Box centers;
    for (int i = from; i < to; ++i)
      centers.add((bodies[order[i]].box.lo + bodies[order[i]].box.hi) * .5f);
    const V size = centers.hi - centers.lo;
    const int axis = size.x >= size.y && size.x >= size.z ? 0 : size.y >= size.z ? 1 : 2;
    constexpr int bins = 16;
    int mid = from;
    auto key = [&](int i) { return bodies[i].box.lo[axis] + bodies[i].box.hi[axis]; };
    if (size[axis] > 0 && depth < 40) {
      const float lo = 2 * centers.lo[axis], scale = bins / (2 * size[axis]);
      auto bin = [&](int i) { return min(bins - 1, int((key(i) - lo) * scale)); };
      Box boxes[bins];
      int counts[bins] = {};
      for (int i = from; i < to; ++i) {
        boxes[bin(order[i])].add(bodies[order[i]].box);
        ++counts[bin(order[i])];
      }
      float right[bins] = {}, best = 1e30f;
      Box box;
      for (int i = bins - 1, n = 0; i > 0; --i) {
        box.add(boxes[i]);
        right[i] = (n += counts[i]) ? n * box.area() : 0;
      }
      box = {};
      int pivot = 1;
      for (int i = 1, n = 0; i < bins; ++i) {
        box.add(boxes[i - 1]);
        n += counts[i - 1];
        const float cost = (n ? n * box.area() : 0) + right[i];
        if (n && n < to - from && cost < best) {
          best = cost;
          pivot = i;
        }
      }
      mid = int(std::partition(order.begin() + from, order.begin() + to,
                               [&](int i) { return bin(i) < pivot; }) -
                order.begin());
    }
    if (mid == from || mid == to) {
      mid = (from + to) / 2;
      std::nth_element(order.begin() + from, order.begin() + mid, order.begin() + to,
                       [&](int a, int b) { return key(a) < key(b); });
    }
    const int at = int(forks.size());
    forks.emplace_back();
    Fork fork;
    for (int side = 0; side < 2; ++side) {
      const int a = side ? mid : from, b = side ? to : mid;
      for (int i = a; i < b; ++i)
        fork.box[side].add(bodies[order[i]].box);
      fork.child[side] = split(order, a, b, depth + 1);
    }
    forks[at] = fork;
    return at;
  }

public:
  void wrap(const Mesh &mesh) {
    *this = {};
    flat = &mesh;
    settle();
  }
  // Boxes are exact: rotated corner boxes would overlap far more.
  void place(std::vector<std::pair<const Mesh *, Placement>> list) {
    *this = {};
    std::vector<Body> placed(list.size());
    detail::parallelRows(int(list.size()), defaultWorkers(), [&](int i) {
      auto &[mesh, where] = list[i];
      Body body{mesh, where, {}};
      for (const auto &v : mesh->points)
        body.box.add(where.point(v.p));
      const V pad = vmax(body.box.hi, -body.box.lo) * 1e-6f + V(1e-6f);
      body.box = {body.box.lo - pad, body.box.hi + pad};
      placed[i] = body;
    });
    for (size_t i = 0; i < placed.size(); ++i) {
      if (placed[i].place.flat())
        continue; // no volume and no inverse: nothing to see
      owner.push_back(int(i));
      bodies.push_back(placed[i]);
      all.add(placed[i].box);
      count += placed[i].mesh->faces.size();
    }
    if (bodies.empty())
      throw std::invalid_argument("no visible geometry");
    std::vector<int> order(bodies.size());
    for (size_t i = 0; i < order.size(); ++i)
      order[i] = int(i);
    split(order, 0, int(order.size()), 0);
    // Bodies in tree order, so neighbours in space are neighbours in memory.
    std::vector<Body> sorted;
    std::vector<int> names;
    for (int i : order) {
      sorted.push_back(bodies[i]);
      names.push_back(owner[i]);
    }
    bodies.swap(sorted);
    owner.swap(names);
    settle();
  }
  // The single mesh, for consumers that need every triangle in world space.
  const Mesh &merged() const {
    if (!flat)
      throw std::invalid_argument("this scene is too large to copy to one mesh; render it on the "
                                  "CPU");
    return *flat;
  }
  bool instanced() const { return !flat && !bodies.empty(); }
  // Ray offset along the normal that clears the surface at p.
  float away(V p) const {
    return 2 * eps + grain * max(abs(p.x), max(abs(p.y), abs(p.z)));
  }
  size_t triangles() const { return flat ? flat->faces.size() : count; }
  const Box &bounds() const { return flat ? flat->bounds() : all; }
  Box bounds(int instance) const {
    for (size_t i = 0; i < owner.size(); ++i)
      if (owner[i] == instance)
        return bodies[i].box;
    return {};
  }
  std::vector<Box> boxes(size_t instances) const {
    std::vector<Box> result(instances);
    for (size_t i = 0; i < owner.size(); ++i)
      result[owner[i]] = bodies[i].box;
    return result;
  }

  template <bool any = false>
  Contact trace(Ray ray, uint32_t select = visible, float tmax = 1.e15f) const {
    if (flat) [[likely]]
      return {flat->trace<any>(ray, select, tmax)};
    auto one = [](float x) { return abs(x) > 1e-18f ? 1 / x : copysignf(1e18f, x); };
    const V inv{one(ray.d.x), one(ray.d.y), one(ray.d.z)};
    Contact best{{tmax}};
    struct Entry {
      int node;
      float near;
    } stack[80];
    int top = 0, index = forks.empty() ? ~0 : 0;
    if (all.near(ray.o, inv, tmax) >= tmax)
      return best;
    for (;;) {
      if (index >= 0) {
        const auto &fork = forks[index];
        const float a = fork.box[0].near(ray.o, inv, best.t),
                    b = fork.box[1].near(ray.o, inv, best.t);
        if (a < best.t || b < best.t) {
          const int first = b < a;
          index = fork.child[first];
          if (max(a, b) < best.t)
            stack[top++] = {fork.child[1 - first], max(a, b)};
          continue;
        }
      } else {
        const auto &body = bodies[~index];
        const Ray inside{body.place.local(ray.o * 100.f - body.place.pos),
                         body.place.local(ray.d * 100.f)};
        const Hit h = body.mesh->trace<any>(inside, select, best.t);
        if (h.id >= 0) {
          best = {h, ~index};
          if constexpr (any)
            return best;
        }
      }
      do {
        if (!top)
          return best;
        --top;
      } while (stack[top].near >= best.t);
      index = stack[top].node;
    }
  }
  const Mesh &mesh(const Contact &h) const { return flat ? *flat : *bodies[h.instance].mesh; }
  bool contains(const Contact &h) const {
    return h.id >= 0 && size_t(h.id) < mesh(h).faces.size();
  }
  Kind kind(const Contact &h) const { return mesh(h).faces[h.id].kind; }
  int object(const Contact &h) const {
    return flat ? int(flat->points[flat->faces[h.id].a].attr.x) : owner[h.instance];
  }
  V geometricNormal(const Contact &h) const {
    const V n = mesh(h).geometricNormal(h);
    return flat ? n : bodies[h.instance].place.normal(n);
  }
  Vertex sample(const Contact &h) const {
    Vertex v = mesh(h).sample(h);
    if (flat)
      return v;
    const auto &place = bodies[h.instance].place;
    if (!place.relief)
      v.local = v.p;
    v.p = place.point(v.p);
    v.n = place.normal(v.n);
    v.attr.x = float(owner[h.instance]);
    return v;
  }
  V tint(const Contact &h) const {
    const Mesh &m = mesh(h);
    if (m.tint.empty())
      return V(1);
    const auto &f = m.faces[h.id];
    return m.tint[f.a] * (1 - h.u - h.v) + m.tint[f.b] * h.u + m.tint[f.c] * h.v;
  }
  // Direction in which the first texture coordinate grows, and whether the
  // second one grows along cross(normal, tangent).
  V tangent(const Contact &h, V n, float &side) const {
    const Mesh &m = mesh(h);
    const auto &f = m.faces[h.id];
    const auto &a = m.points[f.a], &b = m.points[f.b], &c = m.points[f.c];
    V e = b.p - a.p, g = c.p - a.p;
    if (!flat) {
      e = bodies[h.instance].place.axes(e);
      g = bodies[h.instance].place.axes(g);
    }
    const float u1 = b.attr.y - a.attr.y, v1 = b.attr.z - a.attr.z, u2 = c.attr.y - a.attr.y,
                v2 = c.attr.z - a.attr.z, det = u1 * v2 - u2 * v1;
    if (!(abs(det) > 1e-20f))
      return {};
    const V t = (e * v2 - g * v1) / det, s = (g * u1 - e * u2) / det;
    const V tangent = t - n * dot(t, n);
    side = dot(cross(n, tangent), s) < 0 ? -1.f : 1.f;
    return unit(tangent);
  }
};
} // namespace workbench
