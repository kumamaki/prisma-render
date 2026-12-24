#pragma once
#include "math.hpp"
#include "wide.hpp"
#include <future>
#include <limits>
#include <stdexcept>

namespace prisma {
enum Kind { Gel, Crystal, Air, Solid, Accent };
struct Vertex {
  V p, n, local, attr;
  Vertex(V p, V n = {}, V local = {}, V attr = {}) : p(p), n(n), local(local), attr(attr) {}
};
struct Face {
  int a, b, c;
  Kind kind;
};
struct Box {
  V lo{1e20f}, hi{-1e20f};
  void add(V p) {
    lo = vmin(lo, p);
    hi = vmax(hi, p);
  }
  void add(Box b) {
    lo = vmin(lo, b.lo);
    hi = vmax(hi, b.hi);
  }
  float area() const {
    V d = vmax(hi - lo, 0);
    return d.x * d.y + d.x * d.z + d.z * d.y;
  }
  float near(V origin, V inv, float stop) const {
    V a = (lo - origin) * inv, b = (hi - origin) * inv;
    V l = vmin(a, b), u = vmax(a, b);
    float enter = max(max(l.x, l.y), max(l.z, 0.f));
    return enter <= min(min(u.x, u.y), min(u.z, stop)) ? enter : 1.e20f;
  }
};
struct Hit {
  float t = 1.e15f, u = 0, v = 0;
  int id = -1;
};
struct Node {
  Box box;
  int first = 0, count = 0;
  uint32_t mask = 0;
};
inline constexpr uint32_t solid = ~((1u << Air) | (1u << Crystal));
inline constexpr uint32_t visible = ~(1u << Air);

class Mesh {
  // Each branch fits one cache line. Negative links encode ~first triangle.
  struct Link {
    int index;
    uint32_t mask;
  };
  struct alignas(64) Branch {
    // For each axis: low endpoints of both children, then high endpoints.
    float slab[3][4];
    Link child[2];
  };
  Node root;
  std::vector<Branch> branches;
  static Link link(const Node &n) { return {n.count ? ~n.first : n.first, n.mask}; }

  static void setChildren(Branch &branch, const Node &a, const Node &b) {
    for (int k = 0; k < 3; k++) {
      branch.slab[k][0] = a.box.lo[k];
      branch.slab[k][1] = b.box.lo[k];
      branch.slab[k][2] = a.box.hi[k];
      branch.slab[k][3] = b.box.hi[k];
    }
    branch.child[0] = link(a);
    branch.child[1] = link(b);
  }

  struct Slabs {
    V origin, inv;
    std::array<float, 2> near(const Branch &b) const {
      std::array<float, 2> distance;
      for (int j = 0; j < 2; j++) {
        float lo = 0, hi = 1.e20f;
        for (int k = 0; k < 3; k++) {
          float a = (b.slab[k][j] - origin[k]) * inv[k],
                c = (b.slab[k][j + 2] - origin[k]) * inv[k];
          lo = max(lo, min(a, c));
          hi = min(hi, max(a, c));
        }
        distance[j] = lo <= hi ? lo : 1.e20f;
      }
      return distance;
    }
  };
  struct Primitive {
    Box box;
    V center;
    Face face;
  };
  // Twelve-bucket surface-area split; each parent stores both child bounds.
  // Large halves build at the same time in their own list and are appended in
  // the serial order, so the tree does not depend on the number of cores.
  Node split(std::vector<Primitive> &data, int from, int to, int depth,
             std::vector<Branch> &branches) {
    Box bounds, centers;
    uint32_t mask = 0;
    for (int i = from; i < to; i++) {
      bounds.add(data[i].box);
      centers.add(data[i].center);
      mask |= 1u << data[i].face.kind;
    }
    auto leaf = [&] {
      // Only the first triangle of a leaf needs the exclusive end.
      tri[from].end = to;
      return Node{bounds, from, to - from, mask};
    };
    if (to - from <= 5 || depth >= 48)
      return leaf();
    constexpr int B = 12;
    float cost = (to - from) * bounds.area(), scale = 0;
    int axis = -1, pivot = 0;
    for (int k = 0; k < 3; k++) {
      float size = centers.hi[k] - centers.lo[k];
      if (size < 1.e-7f)
        continue;
      float s = B / size;
      Box boxes[B], left;
      int counts[B] = {}, n = 0;
      float prefix[B];
      for (int i = from; i < to; i++) {
        int j = min(B - 1, int((data[i].center[k] - centers.lo[k]) * s));
        boxes[j].add(data[i].box);
        counts[j]++;
      }
      for (int j = 0; j < B; j++) {
        left.add(boxes[j]);
        n += counts[j];
        prefix[j] = n * left.area();
      }
      Box right;
      n = 0;
      for (int j = B - 1; j > 0; j--) {
        right.add(boxes[j]);
        n += counts[j];
        float trial = prefix[j - 1] + n * right.area() + bounds.area() * .6f;
        if (trial < cost) {
          cost = trial;
          axis = k;
          pivot = j;
          scale = s;
        }
      }
    }
    if (axis < 0)
      return leaf();
    int mid = std::partition(data.begin() + from, data.begin() + to,
                             [&](const Primitive &p) {
                               return (p.center[axis] - centers.lo[axis]) * scale < pivot;
                             }) -
              data.begin();
    if (mid == from || mid == to)
      return leaf();
    int next = int(branches.size());
    branches.emplace_back();
    Node a, b;
    if (depth < 6 && min(mid - from, to - mid) > 32768) {
      std::vector<Branch> right;
      auto job = std::async(std::launch::async,
                            [&] { b = split(data, mid, to, depth + 1, right); });
      a = split(data, from, mid, depth + 1, branches);
      job.get();
      const int shift = int(branches.size());
      auto move = [&](int &index) {
        if (index >= 0)
          index += shift;
      };
      for (auto &branch : right)
        for (auto &child : branch.child)
          move(child.index);
      if (!b.count)
        b.first += shift;
      branches.insert(branches.end(), right.begin(), right.end());
    } else {
      a = split(data, from, mid, depth + 1, branches);
      b = split(data, mid, to, depth + 1, branches);
    }
    setChildren(branches[next], a, b);
    return {bounds, next, 0, mask};
  }
  struct Tri {
    V a, ab, ac;
    uint32_t mask;
    int end = 0;
  };
  std::vector<Tri> tri;
  void updateTriangle(int i) {
    const auto &f = faces[i];
    V a = points[f.a].p;
    tri[i] = {a, points[f.b].p - a, points[f.c].p - a, 1u << f.kind, tri[i].end};
  }
  Node refitNode(int index) {
    Box box;
    if (index < 0) {
      int first = ~index, end = tri[first].end;
      uint32_t mask = 0;
      for (int j = first; j < end; ++j) {
        updateTriangle(j);
        mask |= tri[j].mask;
        const auto &f = faces[j];
        box.add(points[f.a].p);
        box.add(points[f.b].p);
        box.add(points[f.c].p);
      }
      return {box, first, end - first, mask};
    }
    auto &branch = branches[index];
    auto a = refitNode(branch.child[0].index);
    auto b = refitNode(branch.child[1].index);
    setChildren(branch, a, b);
    box.add(a.box);
    box.add(b.box);
    return {box, index, 0, a.mask | b.mask};
  }

  static V inverse(V d) {
    auto one = [](float x) { return abs(x) > 1e-18f ? 1 / x : copysignf(1e18f, x); };
    return {one(d.x), one(d.y), one(d.z)};
  }
#if PRISMA_WIDE
  wide::Tree wide;
  struct Span {
    Box box;
    Link link;
    int from, to;
    bool leaf() const { return link.index < 0 || to - from <= 8; }
  };
  // Triangles of a subtree are contiguous, so any small subtree is one pack.
  int widen(const Span &root) {
    int at = int(wide.nodes.size());
    wide.nodes.emplace_back();
    std::array<Span, 8> kids;
    int count = 0;
    auto open = [&](const Span &s, Span *out) {
      const auto &b = branches[s.link.index];
      int middle = b.child[1].index;
      while (middle >= 0)
        middle = branches[middle].child[0].index;
      middle = ~middle;
      for (int i = 0; i < 2; ++i) {
        auto point = [&](int j) { return V{b.slab[0][j], b.slab[1][j], b.slab[2][j]}; };
        out[i] = {{point(i), point(i + 2)}, b.child[i], i ? middle : s.from, i ? s.to : middle};
      }
    };
    if (root.leaf())
      kids[count++] = root;
    else {
      Span pair[2];
      open(root, pair);
      kids[0] = pair[0];
      kids[1] = pair[1];
      count = 2;
      while (count < 8) {
        int pick = -1;
        for (int i = 0; i < count; ++i)
          if (!kids[i].leaf() && (pick < 0 || kids[i].box.area() > kids[pick].box.area()))
            pick = i;
        if (pick < 0)
          break;
        open(kids[pick], pair);
        kids[pick] = pair[0];
        kids[count++] = pair[1];
      }
    }
    wide::Node node;
    for (int i = 0; i < 8; ++i) {
      bool used = i < count;
      for (int k = 0; k < 3; ++k) {
        node.lo[k][i] = used ? kids[i].box.lo[k] : 1e20f;
        node.hi[k][i] = used ? kids[i].box.hi[k] : -1e20f;
      }
      node.mask[i] = used ? kids[i].link.mask : 0;
      node.child[i] = 0;
      if (!used)
        continue;
      if (!kids[i].leaf()) {
        node.child[i] = widen(kids[i]);
        continue;
      }
      node.child[i] = ~int(wide.packs.size());
      for (int from = kids[i].from; from < kids[i].to; from += 8) {
        wide::Pack p{};
        p.first = from;
        p.more = max(0, kids[i].to - from - 1) / 8;
        for (int j = 0; j < min(8, kids[i].to - from); ++j) {
          const auto &t = tri[from + j];
          for (int k = 0; k < 3; ++k) {
            p.a[k][j] = t.a[k];
            p.ab[k][j] = t.ab[k];
            p.ac[k][j] = t.ac[k];
          }
          p.mask[j] = t.mask;
        }
        wide.packs.push_back(p);
      }
    }
    wide.nodes[at] = node;
    return at;
  }
#endif
  void widen() {
#if PRISMA_WIDE
    wide.nodes.clear();
    wide.packs.clear();
    widen({root.box, link(root), 0, int(tri.size())});
#endif
  }

public:
  std::vector<Vertex> points;
  std::vector<Face> faces;
  std::vector<V> tint; // optional linear colour per point
  int put(Vertex v) {
    points.push_back(v);
    return int(points.size() - 1);
  }
  void face(int a, int b, int c, Kind k) {
    V e = cross(points[b].p - points[a].p, points[c].p - points[a].p);
    if (dot(e, e) > 1e-22f)
      faces.push_back({a, b, c, k});
  }
  void quad(int a, int b, int c, int d, Kind k) {
    face(a, b, c, k);
    face(c, d, a, k);
  }
  // Rings wind from +X to +Z. Cross the axial derivative with the
  // circumferential one, including the cut faces at the ends.
  void rings(int start, int width, int rows, Kind k) {
    for (int j = 0; j < rows; j++)
      for (int i = 0; i < width; i++) {
        int a = start + j * width + i, b = start + j * width + (i + 1) % width;
        int prev = start + j * width + (i + width - 1) % width;
        V du = points[b].p - points[prev].p;
        V dv = points[j + 1 < rows ? a + width : a].p - points[j ? a - width : a].p;
        points[a].n = unit(cross(dv, du));
        if (j + 1 < rows)
          quad(a, a + width, b + width, b, k);
      }
    for (int i = 1; i < width - 1; i++) {
      int last = start + (rows - 1) * width;
      face(start, start + i, start + i + 1, k);
      face(last, last + i + 1, last + i, k);
    }
  }
  void build() {
    if (faces.empty())
      throw std::runtime_error("empty shot");
    std::vector<Primitive> data;
    data.reserve(faces.size());
    for (auto f : faces) {
      Box b;
      b.add(points[f.a].p);
      b.add(points[f.b].p);
      b.add(points[f.c].p);
      data.push_back({b, (b.lo + b.hi) * .5f, f});
    }
    branches.clear();
    branches.reserve(faces.size() / 3);
    tri.resize(faces.size());
    root = split(data, 0, int(data.size()), 0, branches);
    for (int i = 0; i < int(data.size()); i++) {
      faces[i] = data[i].face;
      updateTriangle(i);
    }
    widen();
  }
  // Same topology, new vertex positions. A full build can improve traversal
  // after large deformations, but is unnecessary for a rigid turntable.
  void refit() {
    bounds();
    root = refitNode(link(root).index);
    widen();
  }
  bool built() const { return !tri.empty() && tri.size() == faces.size(); }
  const Box &bounds() const {
    if (tri.empty() || tri.size() != faces.size())
      throw std::logic_error("build the mesh before tracing");
    return root.box;
  }
  // Depth-first, stackless export. A leaf spans [first,first+count) in faces;
  // on a branch miss, first skips the entire subtree. No GPU dependencies.
  std::vector<Node> linearNodes() const {
    std::vector<Node> result;
    result.reserve(branches.size() * 2 + 1);
    auto emit = [&](auto &self, Box box, Link l) -> void {
      if (l.index < 0) {
        int i = ~l.index;
        result.push_back({box, i, tri[i].end - i, l.mask});
        return;
      }
      size_t index = result.size();
      result.push_back({box, 0, 0, l.mask});
      const auto &b = branches[l.index];
      for (int i = 0; i < 2; ++i) {
        auto point = [&](int j) { return V{b.slab[0][j], b.slab[1][j], b.slab[2][j]}; };
        self(self, {point(i), point(i + 2)}, b.child[i]);
      }
      result[index].first = int(result.size());
    };
    emit(emit, bounds(), link(root));
    return result;
  }
  bool has(Kind kind) const { return (root.mask & (1u << kind)) != 0; }
  V geometricNormal(Hit h) const { return unit(cross(tri[h.id].ab, tri[h.id].ac)); }
  template <bool any = false>
  Hit trace(Ray ray, uint32_t select = visible, float tmax = 1.e15f) const {
#if PRISMA_WIDE
    V inv = inverse(ray.d);
    Hit hit{tmax};
    if (bounds().near(ray.o, inv, tmax) >= tmax || !(root.mask & select))
      return hit;
    // Few rays are in doubt. The binary tree settles them, so pixels stay the same.
    if (wide.trace<any>(ray, inv, select, hit.t, hit.u, hit.v, hit.id))
      return traceBinary<any>(ray, select, tmax);
    return hit;
#else
    return traceBinary<any>(ray, select, tmax);
#endif
  }
  // Portable traversal, and the reference the wide one must match bit for bit.
  template <bool any = false>
  Hit traceBinary(Ray ray, uint32_t select = visible, float tmax = 1.e15f) const {
    V inv = inverse(ray.d);
    Hit hit{tmax};
    if (bounds().near(ray.o, inv, tmax) >= tmax || !(root.mask & select))
      return hit;
    struct Entry {
      int node;
      float near;
    };
    Entry stack[52];
    int top = 0;
    Slabs slabs{ray.o, inv};
    stack[top++] = {link(root).index, 0};
    while (top) {
      auto entry = stack[--top];
      if (entry.near >= hit.t)
        continue;
      int index = entry.node;
      while (index >= 0) {
        const auto &branch = branches[index];
        auto d = slabs.near(branch);
        bool a = d[0] < hit.t && (branch.child[0].mask & select);
        bool b = d[1] < hit.t && (branch.child[1].mask & select);
        if (!a && !b)
          break;
        if (a && b) {
          int first = d[1] < d[0];
          stack[top++] = {branch.child[1 - first].index, d[1 - first]};
          index = branch.child[first].index;
        } else
          index = branch.child[b].index;
      }
      if (index >= 0)
        continue;
      int from = ~index;
      for (int j = from, end = tri[from].end; j < end; j++) {
        const auto &t = tri[j];
        if (!(t.mask & select))
          continue;
        V p = cross(ray.d, t.ac), s = ray.o - t.a;
        float det = dot(t.ab, p);
        if (abs(det) < 1.e-16f)
          continue;
        float d = 1 / det, u = dot(s, p) * d;
        if (u < 0 || u > 1)
          continue;
        V q = cross(s, t.ab);
        float v = dot(ray.d, q) * d;
        if (v < 0 || u + v > 1)
          continue;
        float dist = dot(t.ac, q) * d;
        if (dist <= eps || dist >= hit.t)
          continue;
        hit = {dist, u, v, j};
        if constexpr (any)
          return hit;
      }
    }
    return hit;
  }
  bool contains(Hit h) const { return h.id >= 0 && size_t(h.id) < faces.size(); }
  Kind kind(Hit h) const { return faces[h.id].kind; }
  V normal(Hit h) const {
    auto f = faces[h.id];
    V n = points[f.a].n * (1 - h.u - h.v) + points[f.b].n * h.u + points[f.c].n * h.v;
    if (dot(n, n) < 1e-8f)
      n = cross(tri[h.id].ab, tri[h.id].ac);
    return unit(n);
  }
  Vertex sample(Hit h) const {
    auto f = faces[h.id];
    auto interpolate = [&](V Vertex::*member) {
      return points[f.a].*member * (1 - h.u - h.v) + points[f.b].*member * h.u +
             points[f.c].*member * h.v;
    };
    return {interpolate(&Vertex::p), normal(h), interpolate(&Vertex::local),
            interpolate(&Vertex::attr)};
  }
};
} // namespace prisma
