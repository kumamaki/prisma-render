#pragma once
#include "math.hpp"
#include "mesh.hpp"
#include "scene_ir.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

// Header-only C++20 native curve/fiber geometry, BVH accelerator, instancing
// wrapper, and Marschner/Chiang physical hair BCSDF over prisma::scene::CurveSet.
// Zero external dependencies; compiles standalone with -std=c++20 -Wall -Wextra -Wpedantic -Werror.
namespace prisma::curves {

inline constexpr float kCurveInfinity = 1.e20f;
inline constexpr float kCurveMiss = 1.e15f;
inline constexpr float kCurveEps = 1.e-5f;
inline constexpr int kSahBuckets = 12;
inline constexpr int kMaxBvhDepth = 48;
inline constexpr int kMaxStackSize = 64;
inline constexpr int kMaxLeafSegments = 4;

enum class CubicBasis : uint8_t {
  BSpline = 0, // Uniform cubic B-spline sliding window (stride 1, 4 CPs per segment)
  Bezier = 1   // Connected cubic Bezier spans (stride 3, 4 CPs per segment)
};

struct BuildOptions {
  CubicBasis cubic_basis = CubicBasis::BSpline;
  float default_radius = 0.002f;
  int max_leaf_segments = kMaxLeafSegments;
  int max_subdiv_depth = 6;
  float subdiv_flatness_scale = 0.04f; // Relative to local segment max radius
  bool end_caps = true;
};

struct CurveHit {
  float t = kCurveMiss;
  V position{};
  V tangent{}; // Unit tangent along strand direction (root -> tip)
  V normal{};  // Unit outward shading normal
  float u = 0.f; // Parameter along entire strand [0, 1]
  float v = 0.f; // Signed transverse coordinate across fiber width [-1, 1]
  float radius = 0.f;
  uint32_t strand_id = 0;
  uint32_t segment_id = 0;
  scene::InstanceId instance_id = scene::kInvalidId;
  scene::GeometryId geometry_id = scene::kInvalidId;
  scene::MaterialId material_id = scene::kInvalidId;
  bool valid = false;

  explicit operator bool() const { return valid; }
};

namespace detail {

inline float safe_rcp(float x) {
  return std::abs(x) > 1e-18f ? (1.f / x) : std::copysign(1e18f, x);
}

inline float upper3x3_det(const scene::Mat4 &m) {
  const float a00 = m.at(0, 0), a01 = m.at(0, 1), a02 = m.at(0, 2);
  const float a10 = m.at(1, 0), a11 = m.at(1, 1), a12 = m.at(1, 2);
  const float a20 = m.at(2, 0), a21 = m.at(2, 1), a22 = m.at(2, 2);
  return a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) +
         a02 * (a10 * a21 - a11 * a20);
}

inline Box transform_box(const Box &local, const scene::Mat4 &transform) {
  Box out;
  for (int i = 0; i < 8; ++i) {
    V corner{(i & 1) ? local.hi.x : local.lo.x, (i & 2) ? local.hi.y : local.lo.y,
             (i & 4) ? local.hi.z : local.lo.z};
    out.add(transform.transform_point(corner));
  }
  return out;
}

inline float strand_radius(const scene::CurveSet &cs, uint32_t cp_idx, float fallback) {
  return cp_idx < cs.radii.size() ? max(0.f, cs.radii[cp_idx]) : fallback;
}

struct CubicSpan {
  std::array<V, 4> p;
  std::array<float, 4> r;
};

// Converts a uniform cubic B-spline span to an exact cubic Bezier span.
inline CubicSpan bspline_to_bezier(const std::array<V, 4> &p, const std::array<float, 4> &r) {
  constexpr float inv6 = 1.f / 6.f;
  CubicSpan out;
  out.p[0] = (p[0] + p[1] * 4.f + p[2]) * inv6;
  out.p[1] = (p[1] * 4.f + p[2] * 2.f) * inv6;
  out.p[2] = (p[1] * 2.f + p[2] * 4.f) * inv6;
  out.p[3] = (p[1] + p[2] * 4.f + p[3]) * inv6;
  out.r[0] = (r[0] + 4.f * r[1] + r[2]) * inv6;
  out.r[1] = (4.f * r[1] + 2.f * r[2]) * inv6;
  out.r[2] = (2.f * r[1] + 4.f * r[2]) * inv6;
  out.r[3] = (r[1] + 4.f * r[2] + r[3]) * inv6;
  return out;
}

inline CubicSpan fetch_cubic_bezier(const scene::CurveSet &cs, uint32_t cp_start,
                                    CubicBasis basis, float fallback_r) {
  std::array<V, 4> p{cs.control_points[cp_start], cs.control_points[cp_start + 1],
                     cs.control_points[cp_start + 2], cs.control_points[cp_start + 3]};
  std::array<float, 4> r{strand_radius(cs, cp_start, fallback_r),
                         strand_radius(cs, cp_start + 1, fallback_r),
                         strand_radius(cs, cp_start + 2, fallback_r),
                         strand_radius(cs, cp_start + 3, fallback_r)};
  if (basis == CubicBasis::BSpline)
    return bspline_to_bezier(p, r);
  return {p, r};
}

inline Box cubic_bounds(const CubicSpan &sp) {
  float rmax = max(max(sp.r[0], sp.r[1]), max(sp.r[2], sp.r[3]));
  Box b;
  for (int i = 0; i < 4; ++i)
    b.add(sp.p[i]);
  b.lo = b.lo - V(rmax);
  b.hi = b.hi + V(rmax);
  return b;
}

inline void subdivide_bezier(const CubicSpan &in, CubicSpan &left, CubicSpan &right) {
  const V p01 = (in.p[0] + in.p[1]) * 0.5f;
  const V p12 = (in.p[1] + in.p[2]) * 0.5f;
  const V p23 = (in.p[2] + in.p[3]) * 0.5f;
  const V p012 = (p01 + p12) * 0.5f;
  const V p123 = (p12 + p23) * 0.5f;
  const V p0123 = (p012 + p123) * 0.5f;
  left.p = {in.p[0], p01, p012, p0123};
  right.p = {p0123, p123, p23, in.p[3]};

  const float r01 = (in.r[0] + in.r[1]) * 0.5f;
  const float r12 = (in.r[1] + in.r[2]) * 0.5f;
  const float r23 = (in.r[2] + in.r[3]) * 0.5f;
  const float r012 = (r01 + r12) * 0.5f;
  const float r123 = (r12 + r23) * 0.5f;
  const float r0123 = (r012 + r123) * 0.5f;
  left.r = {in.r[0], r01, r012, r0123};
  right.r = {r0123, r123, r23, in.r[3]};
}

inline float max_component_abs(V v) { return max(abs(v.x), max(abs(v.y), abs(v.z))); }

inline float bezier_flatness(const CubicSpan &sp) {
  const V d1 = sp.p[0] - sp.p[1] * 2.f + sp.p[2];
  const V d2 = sp.p[1] - sp.p[2] * 2.f + sp.p[3];
  const float dr1 = abs(sp.r[0] - 2.f * sp.r[1] + sp.r[2]);
  const float dr2 = abs(sp.r[1] - 2.f * sp.r[2] + sp.r[3]);
  return max(max(max_component_abs(d1), max_component_abs(d2)), max(dr1, dr2));
}

inline V eval_bezier_tangent(const CubicSpan &sp, float s) {
  const float u = 1.f - s;
  return (sp.p[1] - sp.p[0]) * (3.f * u * u) + (sp.p[2] - sp.p[1]) * (6.f * u * s) +
         (sp.p[3] - sp.p[2]) * (3.f * s * s);
}

inline float compute_transverse_v(V radial, V tang, V ray_dir_unit, float r) {
  V side = cross(tang, ray_dir_unit);
  const float slen = length(side);
  side = slen > 1e-6f ? (side / slen) : perp(tang);
  return std::clamp(dot(radial, side) / max(r, 1e-8f), -1.f, 1.f);
}

struct RayFrame {
  V rx, ry, rz;
  float inv_d_len;
};

inline RayFrame make_ray_frame(V d) {
  const float d_len = max(length(d), 1e-18f);
  const V rz = d / d_len;
  const V rx = perp(rz);
  const V ry = cross(rz, rx);
  return {rx, ry, rz, 1.f / d_len};
}

// Conservative ray-space bounding-box test against the cubic Bezier convex hull.
inline bool bezier_overlaps_ray(const CubicSpan &sp, V ray_o, const RayFrame &rf, float tmin,
                                float tmax) {
  const float rmax = max(max(sp.r[0], sp.r[1]), max(sp.r[2], sp.r[3]));
  float xlo = kCurveInfinity, xhi = -kCurveInfinity;
  float ylo = kCurveInfinity, yhi = -kCurveInfinity;
  float zlo = kCurveInfinity, zhi = -kCurveInfinity;
  for (int i = 0; i < 4; ++i) {
    const V rel = sp.p[i] - ray_o;
    const float px = dot(rel, rf.rx);
    const float py = dot(rel, rf.ry);
    const float pz = dot(rel, rf.rz);
    xlo = min(xlo, px);
    xhi = max(xhi, px);
    ylo = min(ylo, py);
    yhi = max(yhi, py);
    zlo = min(zlo, pz);
    zhi = max(zhi, pz);
  }
  if (xlo - rmax > 0.f || xhi + rmax < 0.f)
    return false;
  if (ylo - rmax > 0.f || yhi + rmax < 0.f)
    return false;
  const float z_near = zlo - rmax;
  const float z_far = zhi + rmax;
  const float t_lo = tmin / rf.inv_d_len;
  const float t_hi = tmax / rf.inv_d_len;
  return z_far >= t_lo && z_near <= t_hi;
}

inline bool intersect_sphere_cap(const Ray &ray, V center, float radius, float tmin, float &best_t,
                                 V &hit_pos, V &hit_normal) {
  if (radius <= 0.f)
    return false;
  const V oc = ray.o - center;
  const float a = dot(ray.d, ray.d);
  if (a < 1e-20f)
    return false;
  const float b = dot(oc, ray.d);
  const float c = dot(oc, oc) - radius * radius;
  const float disc = b * b - a * c;
  if (disc < 0.f)
    return false;
  const float sd = std::sqrt(disc);
  float t = (-b - sd) / a;
  if (t <= tmin || t >= best_t) {
    t = (-b + sd) / a;
    if (t <= tmin || t >= best_t)
      return false;
  }
  best_t = t;
  hit_pos = ray.at(t);
  hit_normal = unit(hit_pos - center);
  return true;
}

// Analytic intersection with a variable-radius circular segment (truncated cone with optional
// spherical endcaps). Does NOT require ray.d to be normalized so object-space t matches world t.
template <bool any_hit = false>
inline bool intersect_tapered_segment(const Ray &ray, V a, float ra, V b, float rb, float u0,
                                      float u1, float tmin, float &best_t, bool cap_a, bool cap_b,
                                      V ray_dir_unit, const V *tang_a, const V *tang_b,
                                      CurveHit &out) {
  const V ba = b - a;
  const float l2 = dot(ba, ba);
  bool hit = false;

  if (l2 < 1e-16f) {
    if (!cap_a && !cap_b)
      return false;
    V hp, hn;
    const float rm = max(ra, rb);
    if (intersect_sphere_cap(ray, a, rm, tmin, best_t, hp, hn)) {
      out.t = best_t;
      out.position = hp;
      out.normal = hn;
      out.tangent = tang_a ? unit(*tang_a) : perp(hn);
      out.u = 0.5f * (u0 + u1);
      out.v = compute_transverse_v(hp - a, out.tangent, ray_dir_unit, rm);
      out.radius = rm;
      out.valid = true;
      return true;
    }
    return false;
  }

  const float inv_l2 = 1.f / l2;
  const float dr = rb - ra;
  const V oa = ray.o - a;
  const float m0 = dot(oa, ba) * inv_l2;
  const float m1 = dot(ray.d, ba) * inv_l2;
  const V p0 = oa - ba * m0;
  const V pd = ray.d - ba * m1;
  const float r0 = ra + m0 * dr;
  const float r1 = m1 * dr;

  const float A = dot(pd, pd) - r1 * r1;
  const float B = dot(p0, pd) - r0 * r1;
  const float C = dot(p0, p0) - r0 * r0;

  auto accept_lateral = [&](float t_cand) {
    if (t_cand <= tmin || t_cand >= best_t)
      return false;
    const float s = m0 + t_cand * m1;
    if (s < 0.f || s > 1.f)
      return false;
    const float r_loc = ra + s * dr;
    if (r_loc <= 0.f)
      return false;
    const V pos = ray.at(t_cand);
    const V center = a + ba * s;
    const V radial = pos - center;
    const V grad = radial - ba * (r_loc * dr * inv_l2);
    const V tang = (tang_a && tang_b) ? unit(mix(*tang_a, *tang_b, s)) : unit(ba);
    best_t = t_cand;
    out.t = t_cand;
    out.position = pos;
    out.normal = dot(grad, grad) > 1e-20f ? unit(grad) : unit(radial);
    out.tangent = tang;
    out.u = mix(u0, u1, s);
    out.v = compute_transverse_v(radial, tang, ray_dir_unit, r_loc);
    out.radius = r_loc;
    out.valid = true;
    return true;
  };

  if (abs(A) > 1e-18f) {
    const float disc = B * B - A * C;
    if (disc >= 0.f) {
      const float sd = std::sqrt(disc);
      const float inv_a = 1.f / A;
      float t1 = (-B - sd) * inv_a;
      float t2 = (-B + sd) * inv_a;
      if (t1 > t2)
        std::swap(t1, t2);
      if (accept_lateral(t1)) {
        hit = true;
        if constexpr (any_hit)
          return true;
      } else if (accept_lateral(t2)) {
        hit = true;
        if constexpr (any_hit)
          return true;
      }
    }
  } else if (abs(B) > 1e-18f) {
    const float t_lin = -C / (2.f * B);
    if (accept_lateral(t_lin)) {
      hit = true;
      if constexpr (any_hit)
        return true;
    }
  }

  if (cap_a || cap_b) {
    const V default_tang = unit(ba);
    V hp, hn;
    if (cap_a && intersect_sphere_cap(ray, a, ra, tmin, best_t, hp, hn)) {
      hit = true;
      out.t = best_t;
      out.position = hp;
      out.normal = hn;
      out.tangent = tang_a ? unit(*tang_a) : default_tang;
      out.u = u0;
      out.v = compute_transverse_v(hp - a, out.tangent, ray_dir_unit, ra);
      out.radius = ra;
      out.valid = true;
      if constexpr (any_hit)
        return true;
    }
    if (cap_b && intersect_sphere_cap(ray, b, rb, tmin, best_t, hp, hn)) {
      hit = true;
      out.t = best_t;
      out.position = hp;
      out.normal = hn;
      out.tangent = tang_b ? unit(*tang_b) : default_tang;
      out.u = u1;
      out.v = compute_transverse_v(hp - b, out.tangent, ray_dir_unit, rb);
      out.radius = rb;
      out.valid = true;
      if constexpr (any_hit)
        return true;
    }
  }

  return hit;
}

template <bool any_hit = false>
inline bool intersect_cubic_recursive(const Ray &ray, const RayFrame &rf, const CubicSpan &sp,
                                      float u0, float u1, float tmin, float &best_t,
                                      int depth, int max_depth, float flat_scale,
                                      bool cap_start, bool cap_end, CurveHit &out) {
  if (!bezier_overlaps_ray(sp, ray.o, rf, tmin, best_t))
    return false;

  const float rmax = max(max(sp.r[0], sp.r[1]), max(sp.r[2], sp.r[3]));
  const float tol = max(rmax * flat_scale, 1e-4f);
  if (depth >= max_depth || bezier_flatness(sp) <= tol) {
    const V ta = eval_bezier_tangent(sp, 0.f);
    const V tb = eval_bezier_tangent(sp, 1.f);
    const V *pa = dot(ta, ta) > 1e-16f ? &ta : nullptr;
    const V *pb = dot(tb, tb) > 1e-16f ? &tb : nullptr;
    return intersect_tapered_segment<any_hit>(ray, sp.p[0], sp.r[0], sp.p[3], sp.r[3], u0, u1,
                                              tmin, best_t, cap_start, cap_end, rf.rz, pa, pb,
                                              out);
  }

  CubicSpan left, right;
  subdivide_bezier(sp, left, right);
  const float um = 0.5f * (u0 + u1);
  bool hit = intersect_cubic_recursive<any_hit>(ray, rf, left, u0, um, tmin, best_t, depth + 1,
                                                max_depth, flat_scale, cap_start, true, out);
  if constexpr (any_hit) {
    if (hit)
      return true;
  }
  hit |= intersect_cubic_recursive<any_hit>(ray, rf, right, um, u1, tmin, best_t, depth + 1,
                                            max_depth, flat_scale, false, cap_end, out);
  return hit;
}

} // namespace detail

// ---------- Native CurveSet BVH Accelerator (CurveBlas) ----------

class CurveBlas {
  struct SegmentRef {
    uint32_t strand_id = 0;
    uint32_t cp_start = 0;
    float u0 = 0.f;
    float u1 = 1.f;
    uint8_t is_first = 0;
    uint8_t is_last = 0;
  };

  struct Link {
    int32_t index = 0; // >= 0: branch index, < 0: ~leaf index
  };

  struct alignas(64) Branch {
    float slab[3][4]{};
    Link child[2]{};
  };

  struct Leaf {
    Box box{};
    int32_t first = 0;
    int32_t count = 0;
  };

  struct BuildNode {
    Box box{};
    int32_t first = 0;
    int32_t count = 0;
  };

  struct Slabs {
    V origin, inv;
    std::array<float, 2> near(const Branch &b) const {
      std::array<float, 2> dist{};
      for (int j = 0; j < 2; ++j) {
        float lo = 0.f, hi = kCurveInfinity;
        for (int k = 0; k < 3; ++k) {
          float a = (b.slab[k][j] - origin[k]) * inv[k];
          float c = (b.slab[k][j + 2] - origin[k]) * inv[k];
          lo = max(lo, min(a, c));
          hi = min(hi, max(a, c));
        }
        dist[j] = lo <= hi ? lo : kCurveInfinity;
      }
      return dist;
    }
  };

  std::shared_ptr<const scene::CurveSet> curves_;
  BuildOptions opts_{};
  scene::GeometryId geometry_id_ = scene::kInvalidId;
  scene::Version version_ = 1;

  std::vector<SegmentRef> segments_;
  std::vector<Branch> branches_;
  std::vector<Leaf> leaves_;
  Box root_bounds_{};
  Link root_link_{};
  bool built_ = false;

  Box compute_segment_bounds(const SegmentRef &seg) const {
    const auto &cs = *curves_;
    if (cs.degree == 3) {
      const auto sp =
          detail::fetch_cubic_bezier(cs, seg.cp_start, opts_.cubic_basis, opts_.default_radius);
      return detail::cubic_bounds(sp);
    }
    const V p0 = cs.control_points[seg.cp_start];
    const V p1 = cs.control_points[seg.cp_start + 1];
    const float r0 = detail::strand_radius(cs, seg.cp_start, opts_.default_radius);
    const float r1 = detail::strand_radius(cs, seg.cp_start + 1, opts_.default_radius);
    const float rmax = max(r0, r1);
    Box b;
    b.add(p0);
    b.add(p1);
    b.lo = b.lo - V(rmax);
    b.hi = b.hi + V(rmax);
    return b;
  }

  static void set_children(Branch &branch, const BuildNode &a, const BuildNode &b) {
    for (int k = 0; k < 3; ++k) {
      branch.slab[k][0] = a.box.lo[k];
      branch.slab[k][1] = b.box.lo[k];
      branch.slab[k][2] = a.box.hi[k];
      branch.slab[k][3] = b.box.hi[k];
    }
    branch.child[0] = {a.count ? ~a.first : a.first};
    branch.child[1] = {b.count ? ~b.first : b.first};
  }

  BuildNode split(std::vector<uint32_t> &order, const std::vector<Box> &seg_boxes,
                  const std::vector<V> &seg_centers, int32_t from, int32_t to, int32_t depth) {
    Box bounds, centers;
    for (int32_t i = from; i < to; ++i) {
      bounds.add(seg_boxes[order[i]]);
      centers.add(seg_centers[order[i]]);
    }

    auto make_leaf = [&]() -> BuildNode {
      const int32_t leaf_idx = static_cast<int32_t>(leaves_.size());
      leaves_.push_back({bounds, from, to - from});
      return {bounds, leaf_idx, to - from};
    };

    const int32_t count = to - from;
    if (count <= max(1, opts_.max_leaf_segments) || depth >= kMaxBvhDepth)
      return make_leaf();

    float best_cost = static_cast<float>(count) * bounds.area();
    int axis = -1;
    int pivot = 0;
    float scale = 0.f;

    for (int k = 0; k < 3; ++k) {
      const float size = centers.hi[k] - centers.lo[k];
      if (size < 1e-7f)
        continue;
      const float s = static_cast<float>(kSahBuckets) / size;
      Box boxes[kSahBuckets], left;
      int counts[kSahBuckets] = {};
      float prefix[kSahBuckets];
      for (int32_t i = from; i < to; ++i) {
        int j = min(kSahBuckets - 1, max(0, int((seg_centers[order[i]][k] - centers.lo[k]) * s)));
        boxes[j].add(seg_boxes[order[i]]);
        counts[j]++;
      }
      int n = 0;
      for (int j = 0; j < kSahBuckets; ++j) {
        left.add(boxes[j]);
        n += counts[j];
        prefix[j] = static_cast<float>(n) * left.area();
      }
      Box right;
      n = 0;
      for (int j = kSahBuckets - 1; j > 0; --j) {
        right.add(boxes[j]);
        n += counts[j];
        const float trial = prefix[j - 1] + static_cast<float>(n) * right.area() +
                            bounds.area() * 0.5f;
        if (trial < best_cost) {
          best_cost = trial;
          axis = k;
          pivot = j;
          scale = s;
        }
      }
    }

    int32_t mid = from;
    if (axis >= 0) {
      mid = static_cast<int32_t>(
          std::partition(order.begin() + from, order.begin() + to,
                         [&](uint32_t idx) {
                           return (seg_centers[idx][axis] - centers.lo[axis]) * scale < pivot;
                         }) -
          order.begin());
    }
    if (mid == from || mid == to) {
      mid = from + count / 2;
      int split_axis = 0;
      V ext = bounds.hi - bounds.lo;
      if (ext.y > ext.x && ext.y >= ext.z)
        split_axis = 1;
      else if (ext.z > ext.x && ext.z > ext.y)
        split_axis = 2;
      std::nth_element(order.begin() + from, order.begin() + mid, order.begin() + to,
                       [&](uint32_t a, uint32_t b) {
                         return seg_centers[a][split_axis] < seg_centers[b][split_axis];
                       });
    }

    const int32_t branch_idx = static_cast<int32_t>(branches_.size());
    branches_.emplace_back();
    const BuildNode a = split(order, seg_boxes, seg_centers, from, mid, depth + 1);
    const BuildNode b = split(order, seg_boxes, seg_centers, mid, to, depth + 1);
    set_children(branches_[branch_idx], a, b);
    return {bounds, branch_idx, 0};
  }

  BuildNode refit_node(int32_t index) {
    if (index < 0) {
      auto &leaf = leaves_[~index];
      Box box;
      for (int32_t i = leaf.first; i < leaf.first + leaf.count; ++i)
        box.add(compute_segment_bounds(segments_[i]));
      leaf.box = box;
      return {box, ~index, leaf.count};
    }
    auto &br = branches_[index];
    const BuildNode a = refit_node(br.child[0].index);
    const BuildNode b = refit_node(br.child[1].index);
    set_children(br, a, b);
    Box box;
    box.add(a.box);
    box.add(b.box);
    return {box, index, 0};
  }

  void extract_segments() {
    segments_.clear();
    if (!curves_ || curves_->empty())
      return;
    const auto &cs = *curves_;
    if (cs.degree != 1 && cs.degree != 3)
      throw std::invalid_argument("CurveBlas supports degree 1 (linear) or degree 3 (cubic)");

    const size_t n_strands = cs.strand_count();
    const size_t n_pts = cs.control_points.size();
    for (size_t s = 0; s < n_strands; ++s) {
      const uint32_t begin = cs.curve_offsets[s];
      const uint32_t end = cs.curve_offsets[s + 1];
      if (begin > end || end > n_pts)
        throw std::invalid_argument("CurveSet has out-of-range curve_offsets");
      const uint32_t count = end - begin;
      if (cs.degree == 1) {
        if (count < 2)
          continue;
        const uint32_t segs = count - 1;
        for (uint32_t i = 0; i < segs; ++i) {
          SegmentRef ref;
          ref.strand_id = static_cast<uint32_t>(s);
          ref.cp_start = begin + i;
          ref.u0 = static_cast<float>(i) / static_cast<float>(segs);
          ref.u1 = static_cast<float>(i + 1) / static_cast<float>(segs);
          ref.is_first = (i == 0) ? 1u : 0u;
          ref.is_last = (i + 1 == segs) ? 1u : 0u;
          segments_.push_back(ref);
        }
      } else {
        if (count < 4)
          continue;
        const uint32_t stride = (opts_.cubic_basis == CubicBasis::BSpline) ? 1u : 3u;
        const uint32_t segs = 1u + (count - 4u) / stride;
        for (uint32_t i = 0; i < segs; ++i) {
          SegmentRef ref;
          ref.strand_id = static_cast<uint32_t>(s);
          ref.cp_start = begin + i * stride;
          ref.u0 = static_cast<float>(i) / static_cast<float>(segs);
          ref.u1 = static_cast<float>(i + 1) / static_cast<float>(segs);
          ref.is_first = (i == 0) ? 1u : 0u;
          ref.is_last = (i + 1 == segs) ? 1u : 0u;
          segments_.push_back(ref);
        }
      }
    }
  }

public:
  CurveBlas() = default;

  explicit CurveBlas(std::shared_ptr<const scene::CurveSet> curves, BuildOptions opts = {},
                     scene::GeometryId geometry_id = scene::kInvalidId, scene::Version version = 1)
      : curves_(std::move(curves)), opts_(opts), geometry_id_(geometry_id), version_(version) {}

  void attach(std::shared_ptr<const scene::CurveSet> curves, BuildOptions opts = {},
              scene::GeometryId geometry_id = scene::kInvalidId, scene::Version version = 1) {
    curves_ = std::move(curves);
    opts_ = opts;
    geometry_id_ = geometry_id;
    version_ = version;
    built_ = false;
    segments_.clear();
    branches_.clear();
    leaves_.clear();
    root_bounds_ = {};
  }

  void build() {
    branches_.clear();
    leaves_.clear();
    root_bounds_ = {};
    extract_segments();
    if (segments_.empty()) {
      root_link_ = {};
      built_ = true;
      return;
    }

    const size_t n = segments_.size();
    std::vector<Box> seg_boxes(n);
    std::vector<V> seg_centers(n);
    std::vector<uint32_t> order(n);
    for (size_t i = 0; i < n; ++i) {
      seg_boxes[i] = compute_segment_bounds(segments_[i]);
      seg_centers[i] = (seg_boxes[i].lo + seg_boxes[i].hi) * 0.5f;
      order[i] = static_cast<uint32_t>(i);
    }

    branches_.reserve(n / 2 + 1);
    leaves_.reserve(n / 2 + 1);
    const BuildNode root = split(order, seg_boxes, seg_centers, 0, static_cast<int32_t>(n), 0);

    std::vector<SegmentRef> reordered;
    reordered.reserve(n);
    for (uint32_t idx : order)
      reordered.push_back(segments_[idx]);
    segments_ = std::move(reordered);

    root_bounds_ = root.box;
    root_link_ = {root.count ? ~root.first : root.first};
    built_ = true;
  }

  // Updates segment/node AABBs in place without rebuilding topology.
  void refit() {
    if (!built_) {
      build();
      return;
    }
    if (segments_.empty())
      return;
    const BuildNode root = refit_node(root_link_.index);
    root_bounds_ = root.box;
  }

  bool is_built() const { return built_; }
  bool empty() const { return segments_.empty(); }
  scene::GeometryId geometry_id() const { return geometry_id_; }
  scene::Version version() const { return version_; }
  const Box &local_bounds() const { return root_bounds_; }
  size_t segment_count() const { return segments_.size(); }
  size_t strand_count() const { return curves_ ? curves_->strand_count() : 0u; }
  size_t branch_count() const { return branches_.size(); }
  size_t leaf_count() const { return leaves_.size(); }
  const BuildOptions &options() const { return opts_; }
  const std::shared_ptr<const scene::CurveSet> &curves() const { return curves_; }

  // Approximate heap footprint owned by CurveBlas (excluding CurveSet).
  size_t blas_bytes() const {
    return segments_.capacity() * sizeof(SegmentRef) + branches_.capacity() * sizeof(Branch) +
           leaves_.capacity() * sizeof(Leaf);
  }

  template <bool any_hit = false>
  CurveHit trace(const Ray &ray, float tmax = kCurveMiss, float tmin = kCurveEps) const {
    CurveHit best;
    best.t = tmax;
    if (!built_ || segments_.empty() || !curves_)
      return best;

    const V inv{detail::safe_rcp(ray.d.x), detail::safe_rcp(ray.d.y), detail::safe_rcp(ray.d.z)};
    if (root_bounds_.near(ray.o, inv, tmax) >= tmax)
      return best;

    const auto &cs = *curves_;
    const bool is_cubic = cs.degree == 3;
    const detail::RayFrame rf = detail::make_ray_frame(ray.d);

    struct Entry {
      int32_t node;
      float near;
    };
    Entry stack[kMaxStackSize];
    int top = 0;
    Slabs slabs{ray.o, inv};
    stack[top++] = {root_link_.index, 0.f};
    float best_t = tmax;

    while (top > 0) {
      const auto entry = stack[--top];
      if (entry.near >= best_t)
        continue;
      int32_t index = entry.node;
      while (index >= 0) {
        const auto &br = branches_[index];
        const auto d = slabs.near(br);
        const bool a = d[0] < best_t;
        const bool b = d[1] < best_t;
        if (!a && !b)
          break;
        if (a && b) {
          const int first = d[1] < d[0];
          stack[top++] = {br.child[1 - first].index, d[1 - first]};
          index = br.child[first].index;
        } else {
          index = br.child[b].index;
        }
      }
      if (index >= 0)
        continue;
      const auto &leaf = leaves_[~index];
      for (int32_t i = leaf.first; i < leaf.first + leaf.count; ++i) {
        const auto &seg = segments_[i];
        CurveHit cand;
        bool hit = false;
        if (is_cubic) {
          const auto sp =
              detail::fetch_cubic_bezier(cs, seg.cp_start, opts_.cubic_basis, opts_.default_radius);
          hit = detail::intersect_cubic_recursive<any_hit>(
              ray, rf, sp, seg.u0, seg.u1, tmin, best_t, 0, opts_.max_subdiv_depth,
              opts_.subdiv_flatness_scale, opts_.end_caps && seg.is_first,
              opts_.end_caps && seg.is_last, cand);
        } else {
          const V p0 = cs.control_points[seg.cp_start];
          const V p1 = cs.control_points[seg.cp_start + 1];
          const float r0 = detail::strand_radius(cs, seg.cp_start, opts_.default_radius);
          const float r1 = detail::strand_radius(cs, seg.cp_start + 1, opts_.default_radius);
          hit = detail::intersect_tapered_segment<any_hit>(
              ray, p0, r0, p1, r1, seg.u0, seg.u1, tmin, best_t, opts_.end_caps, opts_.end_caps,
              rf.rz, nullptr, nullptr, cand);
        }
        if (hit) {
          cand.strand_id = seg.strand_id;
          cand.segment_id = static_cast<uint32_t>(i);
          cand.geometry_id = geometry_id_;
          best = cand;
          if constexpr (any_hit)
            return best;
        }
      }
    }
    return best;
  }

  bool trace_any(const Ray &ray, float tmax = kCurveMiss, float tmin = kCurveEps) const {
    return static_cast<bool>(trace<true>(ray, tmax, tmin));
  }
};

// ---------- Instancing Wrapper for CurveBlas ----------

struct CurveInstance {
  scene::InstanceId instance_id = scene::kInvalidId;
  scene::GeometryId geometry_id = scene::kInvalidId;
  scene::MaterialId material_id = scene::kInvalidId;
  std::shared_ptr<const CurveBlas> blas;
  scene::Mat4 transform = scene::Mat4::identity();
  scene::Mat4 inverse_transform = scene::Mat4::identity();
  scene::Mat4 normal_matrix = scene::Mat4::identity();
  uint32_t ray_mask = 0xFFFFFFFFu;
  bool visible = true;

  void set_transform(const scene::Mat4 &world) {
    scene::Mat4 inv = world.inverse();
    scene::Mat4 nm = inv.transpose();
    nm.at(0, 3) = nm.at(1, 3) = nm.at(2, 3) = 0.f;
    nm.at(3, 0) = nm.at(3, 1) = nm.at(3, 2) = 0.f;
    nm.at(3, 3) = 1.f;
    transform = world;
    inverse_transform = inv;
    normal_matrix = nm;
  }

  Box world_bounds() const {
    if (!blas || blas->empty())
      return {};
    return detail::transform_box(blas->local_bounds(), transform);
  }

  CurveHit trace(const Ray &world_ray, uint32_t mask = 0xFFFFFFFFu,
                 float tmax = kCurveMiss) const {
    if (!visible || !blas || !(ray_mask & mask))
      return {};
    // Keep ray.d unnormalized so hit.t stays in world-space units.
    const Ray local_ray{inverse_transform.transform_point(world_ray.o),
                        inverse_transform.transform_vector(world_ray.d)};
    CurveHit h = blas->trace<false>(local_ray, tmax);
    if (!h)
      return h;
    h.instance_id = instance_id;
    h.geometry_id = geometry_id != scene::kInvalidId ? geometry_id : blas->geometry_id();
    h.material_id = material_id;
    h.position = world_ray.at(h.t);
    h.tangent = unit(transform.transform_vector(h.tangent));
    h.normal = unit(normal_matrix.transform_vector(h.normal));
    return h;
  }

  bool trace_any(const Ray &world_ray, uint32_t mask = 0xFFFFFFFFu,
                 float tmax = kCurveMiss) const {
    if (!visible || !blas || !(ray_mask & mask))
      return false;
    const Ray local_ray{inverse_transform.transform_point(world_ray.o),
                        inverse_transform.transform_vector(world_ray.d)};
    return blas->trace_any(local_ray, tmax);
  }
};

// Approximate byte size owned by a CurveSet (useful for RSS comparison vs triangle meshes).
inline size_t curve_set_bytes(const scene::CurveSet &cs) {
  return cs.control_points.capacity() * sizeof(V) + cs.radii.capacity() * sizeof(float) +
         cs.curve_offsets.capacity() * sizeof(uint32_t) +
         cs.uvs.capacity() * sizeof(scene::Vec2);
}

// Equivalent triangle mesh memory estimate for hexagonal prism tessellation (6 sides/segment).
inline size_t estimate_hex_prism_bytes(size_t strand_count, size_t points_per_strand,
                                       int sides = 6) {
  if (strand_count == 0 || points_per_strand < 2 || sides < 3)
    return 0u;
  const size_t verts = strand_count * points_per_strand * size_t(sides);
  const size_t tris = strand_count * (points_per_strand - 1) * size_t(sides) * 2u;
  const size_t bvh_branches = tris / 3u;
  constexpr size_t kTriBytes = 48u;    // Mesh::Tri (a, ab, ac, mask, end)
  constexpr size_t kBranchBytes = 64u; // Mesh::Branch (cache-line aligned)
  return verts * sizeof(Vertex) + tris * sizeof(Face) + tris * kTriBytes +
         bvh_branches * kBranchBytes;
}

// ---------- Physical Hair BCSDF (Marschner / Chiang et al. 2016) ----------

struct HairParams {
  V sigma_a{0.f, 0.f, 0.f}; // Absorption coefficient (use from_melanin for natural hair)
  float beta_m = 0.30f;     // Longitudinal roughness [0.01, 1.0]
  float beta_n = 0.30f;     // Azimuthal roughness [0.01, 1.0]
  float alpha = 0.0349066f; // Cuticle tilt in radians (~2 degrees)
  float ior = 1.55f;        // Keratin index of refraction

  static V sigma_a_from_melanin(float eumelanin, float pheomelanin = 0.f) {
    return V{0.419f, 0.697f, 1.37f} * max(0.f, eumelanin) +
           V{0.187f, 0.400f, 1.05f} * max(0.f, pheomelanin);
  }

  static HairParams from_melanin(float eumelanin, float pheomelanin = 0.f, float beta_m = 0.30f,
                                 float beta_n = 0.30f, float alpha_deg = 2.0f, float ior = 1.55f) {
    HairParams p;
    p.sigma_a = sigma_a_from_melanin(eumelanin, pheomelanin);
    p.beta_m = beta_m;
    p.beta_n = beta_n;
    p.alpha = rad(alpha_deg);
    p.ior = ior;
    return p;
  }
};

struct HairSample {
  V wi{};         // Sampled incoming direction in hair local space (T, N, B)
  V value{};      // BCSDF value S(wo, wi) (integrates over full sphere without extra cos term)
  float pdf = 0.f;
  int lobe = -1;  // 0=R, 1=TT, 2=TRT, 3=TRRT
};

class HairBsdf {
  static constexpr int kPMax = 3; // Lobes: 0=R, 1=TT, 2=TRT, 3=TRRT (residual)

  V sigma_a_{};
  float beta_m_ = 0.3f;
  float beta_n_ = 0.3f;
  float alpha_ = 0.f;
  float eta_ = 1.55f;
  float h_ = 0.f;
  float gamma_o_ = 0.f;
  std::array<float, kPMax + 1> v_{};
  float s_ = 0.f;
  std::array<float, kPMax> sin_2k_alpha_{};
  std::array<float, kPMax> cos_2k_alpha_{};

  static float safe_sqrt(float x) { return std::sqrt(max(0.f, x)); }

  static float i0(float x) {
    const float q = 0.25f * x * x;
    float term = 1.f;
    float val = 1.f;
    for (int i = 1; i <= 28; ++i) {
      term *= q / static_cast<float>(i * i);
      val += term;
      if (term <= val * 1e-7f)
        break;
    }
    return val;
  }

  static float log_i0(float x) {
    if (x > 12.f)
      return x + 0.5f * (-std::log(tau) + std::log(1.f / x) + 1.f / (8.f * x));
    return std::log(max(i0(x), 1e-30f));
  }

  static float fresnel_dielectric(float cos_theta_i, float eta_i, float eta_t) {
    cos_theta_i = std::clamp(cos_theta_i, -1.f, 1.f);
    if (cos_theta_i < 0.f) {
      std::swap(eta_i, eta_t);
      cos_theta_i = -cos_theta_i;
    }
    const float sin_theta_i = safe_sqrt(1.f - cos_theta_i * cos_theta_i);
    const float sin_theta_t = (eta_i / eta_t) * sin_theta_i;
    if (sin_theta_t >= 1.f)
      return 1.f;
    const float cos_theta_t = safe_sqrt(1.f - sin_theta_t * sin_theta_t);
    const float r_parl =
        ((eta_t * cos_theta_i) - (eta_i * cos_theta_t)) /
        ((eta_t * cos_theta_i) + (eta_i * cos_theta_t));
    const float r_perp =
        ((eta_i * cos_theta_i) - (eta_t * cos_theta_t)) /
        ((eta_i * cos_theta_i) + (eta_t * cos_theta_t));
    return 0.5f * (r_parl * r_parl + r_perp * r_perp);
  }

  static float mp(float cos_theta_i, float cos_theta_o, float sin_theta_i, float sin_theta_o,
                  float v) {
    const float a = cos_theta_i * cos_theta_o / v;
    const float b = sin_theta_i * sin_theta_o / v;
    const float res =
        (v <= 0.1f) ? std::exp(log_i0(a) - b - 1.f / v + 0.69314718f + std::log(1.f / (2.f * v)))
                    : (std::exp(-b) * i0(a)) / (std::sinh(1.f / v) * 2.f * v);
    return std::isfinite(res) ? max(0.f, res) : 0.f;
  }

  static float logistic(float x, float s) {
    x = abs(x);
    const float e = std::exp(-x / s);
    return e / (s * sq(1.f + e));
  }

  static float logistic_cdf(float x, float s) { return 1.f / (1.f + std::exp(-x / s)); }

  static float trimmed_logistic(float x, float s, float a, float b) {
    const float denom = max(logistic_cdf(b, s) - logistic_cdf(a, s), 1e-12f);
    return max(0.f, logistic(x, s) / denom);
  }

  static float sample_trimmed_logistic(float u, float s, float a, float b) {
    const float k = logistic_cdf(b, s) - logistic_cdf(a, s);
    const float x = -s * std::log(max(1e-12f, 1.f / (u * k + logistic_cdf(a, s)) - 1.f));
    return std::clamp(x, a, b);
  }

  static float wrap_phi(float phi) {
    while (phi > pi)
      phi -= tau;
    while (phi < -pi)
      phi += tau;
    return phi;
  }

  static float phi_lobe(int p, float gamma_o, float gamma_t) {
    return 2.f * static_cast<float>(p) * gamma_t - 2.f * gamma_o + static_cast<float>(p) * pi;
  }

  static float np(float phi, int p, float s, float gamma_o, float gamma_t) {
    if (p == kPMax)
      return 1.f / tau;
    const float dphi = wrap_phi(phi - phi_lobe(p, gamma_o, gamma_t));
    return trimmed_logistic(dphi, s, -pi, pi);
  }

  std::array<V, kPMax + 1> compute_ap(float cos_theta_o, float eta, float h, V transmittance) const {
    std::array<V, kPMax + 1> ap;
    const float cos_gamma_o = safe_sqrt(1.f - h * h);
    const float cos_theta = cos_theta_o * cos_gamma_o;
    const float f = fresnel_dielectric(cos_theta, 1.f, eta);
    ap[0] = V(f);
    ap[1] = transmittance * sq(1.f - f);
    for (int p = 2; p < kPMax; ++p)
      ap[p] = ap[p - 1] * transmittance * f;
    // Exact geometric series sum for p >= 3 (TRRT+ residual).
    const V denom = vmax(V(1.f) - transmittance * f, V(1e-6f));
    ap[kPMax] = (ap[kPMax - 1] * f * transmittance) / denom;
    return ap;
  }

  void compute_frame_terms(V wo, float &sin_theta_o, float &cos_theta_o, float &phi_o,
                           float &gamma_t, std::array<V, kPMax + 1> &ap) const {
    sin_theta_o = std::clamp(wo.x, -1.f, 1.f);
    cos_theta_o = safe_sqrt(1.f - sin_theta_o * sin_theta_o);
    phi_o = std::atan2(wo.z, wo.y);

    const float sin_theta_t = sin_theta_o / eta_;
    const float cos_theta_t = safe_sqrt(1.f - sin_theta_t * sin_theta_t);
    const float eta_p = safe_sqrt(eta_ * eta_ - sin_theta_o * sin_theta_o) / max(cos_theta_o, 1e-6f);
    const float sin_gamma_t = std::clamp(h_ / max(eta_p, 1e-6f), -1.f, 1.f);
    const float cos_gamma_t = safe_sqrt(1.f - sin_gamma_t * sin_gamma_t);
    gamma_t = std::asin(sin_gamma_t);

    const float path_len = 2.f * cos_gamma_t / max(cos_theta_t, 1e-6f);
    const V transmittance = vexp(-sigma_a_ * path_len);
    ap = compute_ap(cos_theta_o, eta_, h_, transmittance);
  }

  void shift_cone(int p, float sin_theta_o, float cos_theta_o, float &sin_op, float &cos_op) const {
    if (p == 0) {
      sin_op = sin_theta_o * cos_2k_alpha_[1] - cos_theta_o * sin_2k_alpha_[1];
      cos_op = cos_theta_o * cos_2k_alpha_[1] + sin_theta_o * sin_2k_alpha_[1];
    } else if (p == 1) {
      sin_op = sin_theta_o * cos_2k_alpha_[0] + cos_theta_o * sin_2k_alpha_[0];
      cos_op = cos_theta_o * cos_2k_alpha_[0] - sin_theta_o * sin_2k_alpha_[0];
    } else if (p == 2) {
      sin_op = sin_theta_o * cos_2k_alpha_[2] + cos_theta_o * sin_2k_alpha_[2];
      cos_op = cos_theta_o * cos_2k_alpha_[2] - sin_theta_o * sin_2k_alpha_[2];
    } else {
      sin_op = sin_theta_o;
      cos_op = cos_theta_o;
    }
    sin_op = std::clamp(sin_op, -1.f, 1.f);
    cos_op = abs(cos_op);
  }

  static std::array<float, kPMax + 1> compute_ap_pdf(const std::array<V, kPMax + 1> &ap) {
    std::array<float, kPMax + 1> w{};
    float sum = 0.f;
    for (int i = 0; i <= kPMax; ++i) {
      const float lum = max(0.f, 0.2126f * ap[i].x + 0.7152f * ap[i].y + 0.0722f * ap[i].z);
      w[i] = lum;
      sum += lum;
    }
    if (sum <= 1e-12f) {
      const float u = 1.f / static_cast<float>(kPMax + 1);
      w.fill(u);
      return w;
    }
    const float inv = 1.f / sum;
    for (int i = 0; i <= kPMax; ++i)
      w[i] *= inv;
    return w;
  }

public:
  HairBsdf(const HairParams &params, float h)
      : sigma_a_(vmax(params.sigma_a, V(0.f))), beta_m_(std::clamp(params.beta_m, 0.01f, 1.f)),
        beta_n_(std::clamp(params.beta_n, 0.01f, 1.f)), alpha_(params.alpha),
        eta_(max(params.ior, 1.01f)), h_(std::clamp(h, -0.9999f, 0.9999f)),
        gamma_o_(std::asin(h_)) {
    // Chiang et al. 2016 Eq. 7 & Eq. 8 mappings from perceptual roughness to variance/scale.
    const float bm2 = beta_m_ * beta_m_;
    const float bm20 = std::pow(beta_m_, 20.f);
    v_[0] = max(1e-5f, sq(0.726f * beta_m_ + 0.812f * bm2 + 3.7f * bm20));
    v_[1] = max(1e-5f, 0.25f * v_[0]);
    v_[2] = max(1e-5f, 4.f * v_[0]);
    v_[3] = v_[2];

    const float bn2 = beta_n_ * beta_n_;
    const float bn22 = std::pow(beta_n_, 22.f);
    s_ = max(1e-4f, std::sqrt(pi / 8.f) * (0.265f * beta_n_ + 1.194f * bn2 + 5.372f * bn22));

    sin_2k_alpha_[0] = std::sin(alpha_);
    cos_2k_alpha_[0] = safe_sqrt(1.f - sq(sin_2k_alpha_[0]));
    for (int i = 1; i < kPMax; ++i) {
      sin_2k_alpha_[i] = 2.f * cos_2k_alpha_[i - 1] * sin_2k_alpha_[i - 1];
      cos_2k_alpha_[i] = sq(cos_2k_alpha_[i - 1]) - sq(sin_2k_alpha_[i - 1]);
    }
  }

  // Transform world-space direction into hair local frame (+X = tangent, +Y = normal, +Z = B).
  static V world_to_local(V w, V tangent, V normal) {
    const V t = unit(tangent);
    const V n = unit(normal - t * dot(normal, t));
    const V b = cross(t, n);
    return {dot(w, t), dot(w, n), dot(w, b)};
  }

  static V local_to_world(V w, V tangent, V normal) {
    const V t = unit(tangent);
    const V n = unit(normal - t * dot(normal, t));
    const V b = cross(t, n);
    return unit(t * w.x + n * w.y + b * w.z);
  }

  // Evaluates the BCSDF S(wo, wi) in hair local frame (+X = tangent, +Y = normal, +Z = bitangent).
  // Already in solid-angle measure over the full sphere (no extra |cos_theta_n| multiplier).
  V eval(V wo, V wi) const {
    float sin_to, cos_to, phi_o, gamma_t;
    std::array<V, kPMax + 1> ap;
    compute_frame_terms(wo, sin_to, cos_to, phi_o, gamma_t, ap);

    const float sin_ti = std::clamp(wi.x, -1.f, 1.f);
    const float cos_ti = safe_sqrt(1.f - sin_ti * sin_ti);
    const float phi_i = std::atan2(wi.z, wi.y);
    const float phi = phi_i - phi_o;

    V sum(0.f);
    for (int p = 0; p <= kPMax; ++p) {
      float sin_op, cos_op;
      shift_cone(p, sin_to, cos_to, sin_op, cos_op);
      const float m = mp(cos_ti, cos_op, sin_ti, sin_op, v_[p]);
      const float n = np(phi, p, s_, gamma_o_, gamma_t);
      sum += ap[p] * (m * n);
    }
    if (!std::isfinite(sum.x) || !std::isfinite(sum.y) || !std::isfinite(sum.z))
      return V(0.f);
    return vmax(sum, V(0.f));
  }

  float pdf(V wo, V wi) const {
    float sin_to, cos_to, phi_o, gamma_t;
    std::array<V, kPMax + 1> ap;
    compute_frame_terms(wo, sin_to, cos_to, phi_o, gamma_t, ap);
    const auto ap_pdf = compute_ap_pdf(ap);

    const float sin_ti = std::clamp(wi.x, -1.f, 1.f);
    const float cos_ti = safe_sqrt(1.f - sin_ti * sin_ti);
    const float phi_i = std::atan2(wi.z, wi.y);
    const float phi = phi_i - phi_o;

    float total = 0.f;
    for (int p = 0; p <= kPMax; ++p) {
      float sin_op, cos_op;
      shift_cone(p, sin_to, cos_to, sin_op, cos_op);
      total += ap_pdf[p] * mp(cos_ti, cos_op, sin_ti, sin_op, v_[p]) *
               np(phi, p, s_, gamma_o_, gamma_t);
    }
    return std::isfinite(total) ? max(0.f, total) : 0.f;
  }

  HairSample sample(V wo, float u0, float u1, float u2, float u3) const {
    HairSample out;
    float sin_to, cos_to, phi_o, gamma_t;
    std::array<V, kPMax + 1> ap;
    compute_frame_terms(wo, sin_to, cos_to, phi_o, gamma_t, ap);
    const auto ap_pdf = compute_ap_pdf(ap);

    int p = 0;
    float rem = std::clamp(u0, 0.f, 0.999999f);
    for (; p < kPMax; ++p) {
      if (rem < ap_pdf[p])
        break;
      rem -= ap_pdf[p];
    }

    float sin_op, cos_op;
    shift_cone(p, sin_to, cos_to, sin_op, cos_op);

    // Exact von Mises-Fisher marginal sampling for M_p.
    const float eps_u = max(std::clamp(u1, 0.f, 1.f), 1e-6f);
    const float vp = v_[p];
    const float cos_theta =
        1.f + vp * std::log(eps_u + (1.f - eps_u) * std::exp(-2.f / vp));
    const float sin_theta = safe_sqrt(1.f - cos_theta * cos_theta);
    const float cos_phi = std::cos(tau * std::clamp(u2, 0.f, 1.f));
    const float sin_ti =
        std::clamp(-cos_theta * sin_op + sin_theta * cos_phi * cos_op, -1.f, 1.f);
    const float cos_ti = safe_sqrt(1.f - sin_ti * sin_ti);

    // Exact azimuthal sampling for N_p.
    float dphi = 0.f;
    if (p < kPMax) {
      dphi = phi_lobe(p, gamma_o_, gamma_t) +
             sample_trimmed_logistic(std::clamp(u3, 1e-6f, 1.f - 1e-6f), s_, -pi, pi);
    } else {
      dphi = tau * std::clamp(u3, 0.f, 1.f);
    }
    const float phi_i = phi_o + dphi;
    out.wi = unit(V{sin_ti, cos_ti * std::cos(phi_i), cos_ti * std::sin(phi_i)});
    out.lobe = p;
    out.value = eval(wo, out.wi);
    out.pdf = pdf(wo, out.wi);
    return out;
  }

  float roughness_m() const { return beta_m_; }
  float roughness_n() const { return beta_n_; }
  float cuticle_alpha() const { return alpha_; }
  float ior() const { return eta_; }
  float offset_h() const { return h_; }
};

} // namespace prisma::curves
