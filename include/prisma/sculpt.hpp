#pragma once
#include "mesh.hpp"

// Coordinates and brush radii are in the caller's units. Negative samples are inside.
namespace prisma::sculpt {
struct Brush {
  V center, radii;
  bool carve = false;
};

inline void check(bool ok, const char *message) {
  if (!ok)
    throw std::invalid_argument(message);
}

inline void normals(Mesh &m) {
  for (auto &p : m.points)
    p.n = {};
  for (auto f : m.faces) {
    auto &a = m.points[f.a], &b = m.points[f.b], &c = m.points[f.c];
    V n = cross(b.p - a.p, c.p - a.p);
    a.n += n;
    b.n += n;
    c.n += n;
  }
  for (auto &p : m.points) {
    check(length(p.n) > 1e-12f, "collapsed surface; change sampling resolution");
    p.n = unit(p.n);
  }
}

struct Section {
  float y, x, z, rx, rz;
};

// A monotone stack of elliptical rings, with independent centres and depths.
inline Mesh loft(const std::vector<Section> &sections, int sides) {
  check(sides >= 6 && sides <= 4096 && sections.size() >= 2,
        "invalid loft resolution");
  Mesh m;
  float last = -1e20f;
  for (auto [y, x, z, rx, rz] : sections) {
    check(y > last && rx >= .01f && rz >= .01f && rx <= 1e6f && rz <= 1e6f && abs(x) <= 1e6f &&
              abs(y) <= 1e6f && abs(z) <= 1e6f,
          "invalid loft section");
    last = y;
    for (int i = 0; i < sides; i++) {
      float a = tau * i / sides;
      m.put(V(x + rx * cosf(a), y, z + rz * sinf(a)));
    }
  }
  m.rings(0, sides, int(sections.size()), Solid);
  check(m.faces.size() == 2 * sections.size() * sides - 4, "degenerate loft");
  return m;
}

// Surface nets: one shared vertex per active cell, one quad per crossing grid edge.
// Keep the lattice isotropic; sample only the bounding brick, not a world-sized cube.
class Grid {
  int nx, ny, nz;
  V origin;
  float step;
  std::vector<float> field;
  int index(int i, int j, int k) const { return (k * ny + j) * nx + i; }
  V point(int i, int j, int k) const { return origin + V(i, j, k) * step; }

public:
  Grid(Box bounds, int resolution, float initial) {
    check(resolution >= 8 && resolution <= 512, "expected resolution 8..512");
    V size = bounds.hi - bounds.lo;
    for (int i = 0; i < 3; i++)
      check(size[i] > 0 && size[i] < 1e7f, "invalid sculpt bounds");
    step = max({size.x, size.y, size.z}) / resolution;
    origin = bounds.lo - V(2 * step);
    auto cells = [&](float extent) { return int(ceilf(extent / step)) + 5; };
    nx = cells(size.x);
    ny = cells(size.y);
    nz = cells(size.z);
    field.assign(nx * ny * nz, initial);
  }
  template <class F> void sample(F fn) {
    for (int z = 0; z < nz; z++)
      for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++)
          field[index(x, y, z)] = fn(point(x, y, z));
  }
  // Compact-support density kernel. Cost depends on the local footprint of a
  // particle, not particle count times total voxel count.
  void splat(V center, float h) {
    check(h > 0 && h < 100000, "invalid kernel");
    V p = (center - origin) / step;
    V a = vmax(p - V(h / step), 0), b = vmin(p + V(h / step), V(nx - 1, ny - 1, nz - 1));
    for (int k = int(a.z); k <= b.z; k++)
      for (int j = int(a.y); j <= b.y; j++)
        for (int i = int(a.x); i <= b.x; i++) {
          V d = point(i, j, k) - center;
          float q = max(0.f, 1 - dot(d, d) / (h * h));
          field[index(i, j, k)] -= q * q * q;
        }
  }

private:
  // A checkerboard sign pattern on a face would make surface nets share
  // one edge between four faces. Split such fields on a consistent body
  // diagonal instead, welding intersections by their lattice endpoint pair.
  Mesh tetrahedra() const {
    Mesh m;
    // A fixed cube diagonal means each edge points along exactly one of
    // seven positive lattice offsets. Only the current and next z layers
    // can share vertices. Store their slots directly instead of hashing
    // every endpoint pair; a stamp rejects entries from earlier slices.
    int plane = nx * ny;
    std::vector<int> direction(plane + nx + 2);
    for (int k = 0; k < 7; ++k) {
      int mask = k + 1;
      direction[(mask & 1) + (mask & 2 ? nx : 0) + (mask & 4 ? plane : 0)] = k;
    }
    struct Slot {
      int tag = -1, index = -1;
    };
    std::vector<Slot> cache(2 * plane * 7);
    auto pos = [&](int id) { return point(id % nx, id / nx % ny, id / (nx * ny)); };
    auto vertex = [&](int a, int b) {
      int first = min(a, b);
      auto &slot = cache[(first % (2 * plane)) * 7 + direction[abs(b - a)]];
      if (slot.tag != first) {
        check(m.points.size() < 100000000, "surface budget exceeded");
        float t = std::clamp(field[a] / (field[a] - field[b]), .005f, .995f);
        slot = {first, m.put(mix(pos(a), pos(b), t))};
      }
      return slot.index;
    };
    auto triangle = [&](int a, int b, int c, V out) {
      V u = m.points[b].p - m.points[a].p, v = m.points[c].p - m.points[a].p;
      if (dot(cross(u, v), out) < 0)
        std::swap(b, c);
      auto n = m.faces.size();
      m.face(a, b, c, Solid);
      check(m.faces.size() > n, "degenerate iso triangle");
    };
    const int ring[] = {1, 1 + nx, nx, nx + plane, plane, plane + 1, 1};
    for (int z = 0; z < nz - 1; z++)
      for (int y = 0; y < ny - 1; y++)
        for (int x = 0; x < nx - 1; x++) {
          int a = index(x, y, z), b = a + 1 + nx + plane;
          bool same = (field[a] < 0) == (field[b] < 0);
          for (int j = 0; same && j < 6; j++)
            same = (field[a] < 0) == (field[a + ring[j]] < 0);
          if (same)
            continue;
          for (int i = 0; i < 6; i++) {
            int in[4], out[4], n = 0, k = 0;
            for (int id : {a, b, a + ring[i], a + ring[i + 1]}) {
              if (field[id] < 0)
                in[n++] = id;
              else
                out[k++] = id;
            }
            if (!n || !k)
              continue;
            V dir = pos(out[0]) - pos(in[0]);
            if (n == 2) {
              int p = vertex(in[0], out[0]), q = vertex(in[0], out[1]);
              int r = vertex(in[1], out[1]), s = vertex(in[1], out[0]);
              triangle(p, q, r, dir);
              triangle(p, r, s, dir);
            } else {
              int solo = n == 1 ? in[0] : out[0];
              int *other = n == 1 ? out : in;
              triangle(vertex(solo, other[0]), vertex(solo, other[1]), vertex(solo, other[2]), dir);
            }
          }
        }
    normals(m);
    return m;
  }

public:
  Mesh surface() const {
    Mesh m;
    std::vector<int> ids(field.size(), -1);
    const int stride[] = {1, nx, nx * ny};
    const int corner[] = {0, 1, nx, nx + 1, nx * ny, nx * ny + 1, nx * ny + nx, nx * ny + nx + 1};
    for (int k = 0; k < nz - 1; k++)
      for (int j = 0; j < ny - 1; j++)
        for (int i = 0; i < nx - 1; i++) {
          int s = index(i, j, k), mask = 0;
          for (int c = 0; c < 8; c++)
            mask |= int(field[s + corner[c]] < 0) << c;
          if (mask == 0 || mask == 255)
            continue;
          for (auto pair : {std::pair{1, 2}, std::pair{2, 4}, std::pair{4, 1}}) {
            auto [a, b] = pair;
            int face = 1 | (1 << a) | (1 << b) | (1 << (a + b));
            int pattern = mask & face;
            if (pattern == (1 | (1 << (a + b))) || pattern == ((1 << a) | (1 << b)))
              return tetrahedra();
          }
          V sum;
          int count = 0;
          for (int axis = 0; axis < 3; axis++) {
            int bit = 1 << axis;
            for (int c = 0; c < 8; c++) {
              if ((c & bit) || !(((mask >> c) ^ (mask >> (c + bit))) & 1))
                continue;
              float a = field[s + corner[c]], b = field[s + corner[c + bit]];
              float u = a / (a - b);
              sum += V(axis == 0 ? u : c & 1, axis == 1 ? u : (c >> 1) & 1,
                       axis == 2 ? u : (c >> 2) & 1);
              count++;
            }
          }
          check(m.points.size() < 100000000, "surface budget exceeded");
          V t = vmin(vmax(sum / float(count), .001f), .999f);
          int a = ids[s] = m.put(point(i, j, k) + t * step);
          for (int axis = 0; axis < 3; axis++) {
            if (!((mask ^ (mask >> (1 << axis))) & 1))
              continue;
            int u = stride[(axis + 1) % 3], v = stride[(axis + 2) % 3];
            check(i && j && k && ids[s - u] >= 0 && ids[s - u - v] >= 0 && ids[s - v] >= 0,
                  "surface touches sampling boundary");
            if (!(mask & 1))
              std::swap(u, v);
            m.quad(a, ids[s - u], ids[s - u - v], ids[s - v], Solid);
          }
        }
    check(!m.faces.empty(), "empty surface; increase resolution or check brushes");
    normals(m);
    return m;
  }
};

inline Mesh sculpt(const std::vector<Brush> &brushes, float blend, int resolution) {
  check(!brushes.empty() && !brushes.front().carve,
        "expected brushes starting with an additive one");
  check(blend >= 0 && blend <= 1e6f, "invalid blend");
  Box box;
  for (auto b : brushes) {
    for (int i = 0; i < 3; i++)
      check(b.radii[i] >= .01f && b.radii[i] <= 1e6f && abs(b.center[i]) <= 1e6f, "invalid brush");
    if (!b.carve) {
      // Conservative bound for repeated smooth unions of anisotropic fields.
      float r = min({b.radii.x, b.radii.y, b.radii.z});
      V pad = b.radii * (1 + blend / r);
      box.add(b.center - pad);
      box.add(b.center + pad);
    }
  }
  Grid grid(box, resolution, 0);
  grid.sample([&](V p) {
    float d = 1e20f;
    for (const auto &b : brushes) {
      float sd = (length((p - b.center) / b.radii) - 1) * min({b.radii.x, b.radii.y, b.radii.z});
      float a = b.carve ? -d : d;
      float h = max(0.f, blend - abs(a - sd));
      float v = min(a, sd) - (blend > 0 ? .25f * h * h / blend : 0);
      d = b.carve ? -v : v;
    }
    return d;
  });
  return grid.surface();
}
} // namespace prisma::sculpt
