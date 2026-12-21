#pragma once
#include "studio.hpp"
#include <span>

namespace prisma::portrait {
// Borrow a row-major linear RGB image. Pixel centers have integer coordinates;
// edges clamp rather than tile across the face.
class Reference {
  std::span<const V> pixels;
  int w, h;
  V at(int x, int y) const {
    return pixels[size_t(std::clamp(y, 0, h - 1)) * w + std::clamp(x, 0, w - 1)];
  }

public:
  Reference(std::span<const V> rgb, int width, int height) : pixels(rgb), w(width), h(height) {
    if (w < 1 || h < 1 || w > 65536 || h > 65536 || uint64_t(w) * h != rgb.size())
      throw std::invalid_argument("portrait image size");
  }
  V sample(float x, float y) const {
    if (!std::isfinite(x) || !std::isfinite(y))
      throw std::invalid_argument("portrait coordinates");
    x = std::clamp(x, 0.f, float(w - 1));
    y = std::clamp(y, 0.f, float(h - 1));
    int i = int(x), j = int(y);
    return mix(mix(at(i, j), at(i + 1, j), fract(x)), mix(at(i, j + 1), at(i + 1, j + 1), fract(x)),
               fract(y));
  }
  // Use a signed artist guide to disambiguate the axis perpendicular to
  // local intensity gradients. Keep the guide in flat or isotropic patches.
  V direction(float x, float y, V guide, int radius = 4) const {
    guide = unit({guide.x, guide.y, 0});
    if (!std::isfinite(x + y) || !(dot(guide, guide) > .99f) || radius < 1 || radius > 32)
      throw std::invalid_argument("portrait guide");
    int cx = int(std::clamp(x, 0.f, float(w - 1))), cy = int(std::clamp(y, 0.f, float(h - 1)));
    auto luminance = [&](int i, int j) { return dot(at(i, j), {.2126f, .7152f, .0722f}); };
    V tensor;
    for (int j = -radius; j <= radius; ++j)
      for (int i = -radius; i <= radius; ++i) {
        int a = cx + i, b = cy + j;
        float dx = luminance(a + 1, b) - luminance(a - 1, b);
        float dy = luminance(a, b + 1) - luminance(a, b - 1);
        tensor += V(dy * dy - dx * dx, -2 * dx * dy, dx * dx + dy * dy) /
                  (1.f + float(i * i + j * j) / (radius * radius));
      }
    if (tensor.z < 1.e-10f)
      return guide;
    float angle = .5f * atan2f(tensor.y, tensor.x);
    V axis{cosf(angle), sinf(angle), 0};
    if (dot(axis, guide) < 0)
      axis = -axis;
    float coherence = std::hypot(tensor.x, tensor.y) / tensor.z;
    return unit(mix(guide, axis, ease(.12f, .72f, coherence)));
  }
};

// A frontal orthographic projector in object space. Do not stamp a second
// face on the back of the head. Use the unperturbed surface normal.
struct Projection {
  V origin, right, down;
  V color(const Reference &image, V p, V normal, V fallback) const {
    V facing = cross(down, right);
    if (!(dot(facing, facing) > 0))
      throw std::invalid_argument("portrait projection axes");
    float weight = ease(0, .16f, dot(unit(normal), unit(facing)));
    if (weight == 0)
      return fallback;
    V delta = p - origin;
    return mix(fallback, image.sample(dot(delta, right), dot(delta, down)), weight);
  }
};

// Cross sections in chart units; chart Y points down, world Y up.
// depth is the Z radius around centerZ. Relief is applied only on the front.
struct Section {
  float y, left, right, centerZ, depth;
};
struct Root {
  V p, n;
};
class Profile {
  std::vector<Section> rows;
  template <class Relief> static V evaluate(Section s, float angle, const Relief &relief) {
    float x = mix(s.left, s.right, .5f + .5f * sinf(angle)), c = cosf(angle);
    return {x, -s.y, s.centerZ + s.depth * c + (c > 0 ? ease(0, .55f, c) * relief(x, s.y) : 0.f)};
  }

public:
  explicit Profile(std::span<const Section> sections) : rows(sections.begin(), sections.end()) {
    if (rows.size() < 2)
      throw std::invalid_argument("portrait needs two sections");
    for (size_t i = 0; i < rows.size(); ++i) {
      auto s = rows[i];
      if (!std::isfinite(s.y + s.left + s.right + s.depth + s.centerZ) || s.left >= s.right ||
          s.depth <= 0 || (i && rows[i - 1].y >= s.y))
        throw std::invalid_argument("invalid portrait section");
    }
  }
  Section section(float y) const {
    if (!std::isfinite(y))
      throw std::invalid_argument("portrait height");
    if (y <= rows.front().y)
      return rows.front();
    if (y >= rows.back().y)
      return rows.back();
    auto next = std::upper_bound(rows.begin(), rows.end(), y,
                                 [](float value, const Section &s) { return value < s.y; });
    auto &a = next[-1], &b = *next;
    auto &before = next == rows.begin() + 1 ? a : next[-2],
         &after = next + 1 == rows.end() ? b : next[1];
    float h = b.y - a.y, t = (y - a.y) / h;
    auto curve = [&](float Section::*k) {
      float u = (b.*k - before.*k) * h / (b.y - before.y),
            v = (after.*k - a.*k) * h / (after.y - a.y);
      float value = mix(a.*k, b.*k, t * t * (3 - 2 * t)) + t * (1 - t) * ((1 - t) * u - t * v);
      return std::clamp(value, min(a.*k, b.*k), max(a.*k, b.*k));
    };
    float l = curve(&Section::left), r = curve(&Section::right);
    if (l >= r) {
      l = mix(a.left, b.left, t);
      r = mix(a.right, b.right, t);
    }
    return {y, l, r, curve(&Section::centerZ), curve(&Section::depth)};
  }
  template <class Relief> V point(float y, float angle, const Relief &relief) const {
    return evaluate(section(y), angle, relief);
  }
  // Sample in azimuth instead of X to keep normals stable near the silhouette.
  template <class Relief> Root attach(float x, float y, const Relief &relief) const {
    if (!std::isfinite(x))
      throw std::invalid_argument("portrait abscissa");
    auto s = section(y);
    float a = asinf(2 * range(s.left, s.right, x) - 1);
    float dy = (rows.back().y - rows.front().y) * .001f;
    V du = evaluate(s, a + .003f, relief) - evaluate(s, a - .003f, relief);
    V dv = point(s.y + dy, a, relief) - point(s.y - dy, a, relief);
    return {evaluate(s, a, relief), unit(cross(dv, du))};
  }
  template <class Relief>
  void append(Mesh &mesh, int sides, int levels, const Relief &relief, V attr = {}) const {
    if (sides < 3 || levels < 2 || uint64_t(sides) * levels > 16000000)
      throw std::invalid_argument("portrait tessellation");
    int start = int(mesh.points.size());
    for (int j = 0; j < levels; ++j) {
      float y = mix(rows.front().y, rows.back().y, float(j) / (levels - 1));
      auto s = section(y);
      for (int i = 0; i < sides; ++i) {
        float angle = tau * i / sides;
        V p = evaluate(s, angle, relief);
        mesh.put({p, {}, {p.x, -p.y, cosf(angle)}, attr});
      }
    }
    mesh.rings(start, sides, levels, Solid);
  }
};

// Integrate a signed guide through a reference. The caller owns the path
// storage, comb direction and scalp boundary. Return the usable prefix.
template <class Flow, class Inside>
size_t comb(const Reference &ref, std::span<V> path, V root, float step, const Flow &flow,
            const Inside &inside) {
  if (!(step > 0) || !std::isfinite(step))
    throw std::invalid_argument("portrait guide step");
  V dir;
  size_t count = 0;
  for (auto &p : path) {
    if (!inside(root))
      break;
    p = root;
    if (++count == path.size())
      break;
    V guide = flow(p);
    guide = unit({guide.x, guide.y, 0});
    if (!(dot(guide, guide) > .99f))
      throw std::invalid_argument("portrait comb direction");
    if (count == 1)
      dir = guide;
    V axis = ref.direction(p.x, p.y, dir);
    dir = unit(mix(dir, mix(axis, guide, .15f), .6f));
    root += dir * step;
  }
  return count;
}

// Geometry convention: local is the strand tangent, attr is caller data.
// Reject collapsed segments before modifying the mesh.
inline void ribbon(Mesh &mesh, std::span<const Root> path, float radius, V attr = {},
                   float tip = .06f) {
  if (path.size() < 2 || !std::isfinite(radius) || radius <= 0 || !(tip > 0 && tip <= 1))
    throw std::invalid_argument("portrait fiber size");
  for (size_t i = 0; i < path.size(); ++i) {
    auto [p, n] = path[i];
    if (!std::isfinite(dot(p, p) + dot(n, n)) || (i && length(p - path[i - 1].p) < 1.e-7f))
      throw std::invalid_argument("invalid portrait fiber");
  }
  V prior;
  for (size_t i = 0; i < path.size(); ++i) {
    float t = float(i) / (path.size() - 1);
    V tangent = unit(path[min(i + 1, path.size() - 1)].p - path[i ? i - 1 : 0].p);
    if (i && i + 1 < path.size() && dot(tangent, tangent) < .5f)
      tangent = unit(path[i + 1].p - path[i].p);
    V side = cross(tangent, path[i].n);
    if (length(side) < 1.e-5f)
      side = prior - tangent * dot(prior, tangent);
    side = length(side) < 1.e-5f ? perp(tangent) : unit(side);
    if (dot(prior, side) < 0)
      side = -side;
    prior = side;
    V normal = unit(cross(side, tangent));
    if (dot(normal, path[i].n) < 0)
      normal = -normal;
    V offset = side * (radius * mix(1.f, tip, t * t * t));
    int q = mesh.put({path[i].p - offset, normal, tangent, attr});
    mesh.put({path[i].p + offset, normal, tangent, attr});
    if (i)
      mesh.quad(q - 2, q - 1, q + 1, q, Accent);
  }
}

// A small, scene-linear skin finish, not a subsurface transport simulation.
inline Finish skin(V pigment, V porePosition, float strength = .025f) {
  Field f = field(porePosition);
  return {pigment * (1 + strength * f.value), f.grad * strength, {1, .92f, .86f}, .48f, .36f, .24f};
}

struct Region {
  int left, top, right, bottom;
};
inline double coverage(std::span<const V> linear, int width, Region box) {
  if (width <= 0 || linear.size() % width || box.left < 0 || box.top < 0 || box.right > width ||
      box.left >= box.right || box.top >= box.bottom || size_t(box.bottom) > linear.size() / width)
    throw std::invalid_argument("portrait coverage rectangle");
  double sum = 0;
  for (int y = box.top; y < box.bottom; ++y)
    for (int x = box.left; x < box.right; ++x)
      sum += linear[size_t(y) * width + x].x;
  return sum / ((box.right - box.left) * double(box.bottom - box.top));
}
} // namespace prisma::portrait
