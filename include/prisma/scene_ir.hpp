#pragma once
#include "aov.hpp"
#include "math.hpp"
#include "mesh.hpp"
#include "optics.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace prisma::scene {

using aov::Aov;
using aov::AovMask;
using aov::AovSample;
using aov::Film;
using aov::FilmConfig;
using aov::Vec2f;

using ResourceId = uint32_t;
using GeometryId = ResourceId;
using InstanceId = ResourceId;
using MaterialId = ResourceId;
using TextureId = ResourceId;
using LightId = ResourceId;
using CameraId = ResourceId;
using AnimationId = ResourceId;
using SkeletonId = ResourceId;
using Version = uint64_t;
using DirtyMask = uint32_t;

inline constexpr ResourceId kInvalidId = 0;
inline constexpr uint32_t kInvalidJoint = 0xFFFFFFFFu;

enum class DirtyFlag : uint32_t {
  None = 0,
  Geometry = 1u << 0,
  Transform = 1u << 1,
  Material = 1u << 2,
  Texture = 1u << 3,
  Light = 1u << 4,
  Camera = 1u << 5,
  Animation = 1u << 6,
  Film = 1u << 7,
  All = 0xFFu
};

constexpr DirtyMask dirtyBit(DirtyFlag flag) { return static_cast<DirtyMask>(flag); }
constexpr bool hasDirty(DirtyMask mask, DirtyFlag flag) { return (mask & dirtyBit(flag)) != 0u; }

struct Vec2 {
  float x = 0.f;
  float y = 0.f;
};

struct Vec4 {
  float x = 0.f;
  float y = 0.f;
  float z = 0.f;
  float w = 0.f;
};

struct Quat {
  float x = 0.f;
  float y = 0.f;
  float z = 0.f;
  float w = 1.f;
};

inline float dot(Quat a, Quat b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

inline Quat normalize(Quat q) {
  float len = std::sqrt(dot(q, q));
  if (len <= 1e-12f)
    return {0.f, 0.f, 0.f, 1.f};
  float inv = 1.f / len;
  return {q.x * inv, q.y * inv, q.z * inv, q.w * inv};
}

// Shortest-arc spherical linear interpolation between unit quaternions.
inline Quat slerp(Quat a, Quat b, float t) {
  a = normalize(a);
  b = normalize(b);
  float d = dot(a, b);
  if (d < 0.f) {
    d = -d;
    b = {-b.x, -b.y, -b.z, -b.w};
  }
  if (d > 0.9995f) {
    return normalize(
        {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t});
  }
  float theta = std::acos(std::clamp(d, -1.f, 1.f));
  float s = std::sin(theta);
  float wa = std::sin((1.f - t) * theta) / s;
  float wb = std::sin(t * theta) / s;
  return {a.x * wa + b.x * wb, a.y * wa + b.y * wb, a.z * wa + b.z * wb, a.w * wa + b.w * wb};
}

// Column-major 4x4 affine matrix matching WGSL mat4x4f and glTF 2.0 conventions.
// Element at (row, col) is stored at m[col * 4 + row].
struct Mat4 {
  std::array<float, 16> m{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

  static constexpr Mat4 identity() { return Mat4{}; }

  float &at(int row, int col) { return m[col * 4 + row]; }
  float at(int row, int col) const { return m[col * 4 + row]; }

  bool operator==(const Mat4 &o) const { return m == o.m; }
  bool operator!=(const Mat4 &o) const { return m != o.m; }

  static Mat4 from_trs(V t, Quat r, V s) {
    r = normalize(r);
    float xx = r.x * r.x, yy = r.y * r.y, zz = r.z * r.z;
    float xy = r.x * r.y, xz = r.x * r.z, yz = r.y * r.z;
    float wx = r.w * r.x, wy = r.w * r.y, wz = r.w * r.z;
    Mat4 out;
    out.at(0, 0) = (1.f - 2.f * (yy + zz)) * s.x;
    out.at(1, 0) = (2.f * (xy + wz)) * s.x;
    out.at(2, 0) = (2.f * (xz - wy)) * s.x;
    out.at(3, 0) = 0.f;

    out.at(0, 1) = (2.f * (xy - wz)) * s.y;
    out.at(1, 1) = (1.f - 2.f * (xx + zz)) * s.y;
    out.at(2, 1) = (2.f * (yz + wx)) * s.y;
    out.at(3, 1) = 0.f;

    out.at(0, 2) = (2.f * (xz + wy)) * s.z;
    out.at(1, 2) = (2.f * (yz - wx)) * s.z;
    out.at(2, 2) = (1.f - 2.f * (xx + yy)) * s.z;
    out.at(3, 2) = 0.f;

    out.at(0, 3) = t.x;
    out.at(1, 3) = t.y;
    out.at(2, 3) = t.z;
    out.at(3, 3) = 1.f;
    return out;
  }

  static Mat4 from_basis(V pos, const Basis &axes, float scale = 1.f) {
    Mat4 out;
    out.at(0, 0) = axes.x.x * scale;
    out.at(1, 0) = axes.x.y * scale;
    out.at(2, 0) = axes.x.z * scale;
    out.at(0, 1) = axes.y.x * scale;
    out.at(1, 1) = axes.y.y * scale;
    out.at(2, 1) = axes.y.z * scale;
    out.at(0, 2) = axes.z.x * scale;
    out.at(1, 2) = axes.z.y * scale;
    out.at(2, 2) = axes.z.z * scale;
    out.at(0, 3) = pos.x;
    out.at(1, 3) = pos.y;
    out.at(2, 3) = pos.z;
    return out;
  }

  V transform_point(V p) const {
    return {m[0] * p.x + m[4] * p.y + m[8] * p.z + m[12],
            m[1] * p.x + m[5] * p.y + m[9] * p.z + m[13],
            m[2] * p.x + m[6] * p.y + m[10] * p.z + m[14]};
  }

  V transform_vector(V v) const {
    return {m[0] * v.x + m[4] * v.y + m[8] * v.z, m[1] * v.x + m[5] * v.y + m[9] * v.z,
            m[2] * v.x + m[6] * v.y + m[10] * v.z};
  }

  Mat4 transpose() const {
    Mat4 out;
    for (int r = 0; r < 4; ++r)
      for (int c = 0; c < 4; ++c)
        out.at(r, c) = at(c, r);
    return out;
  }

  // Row-major 3x4 affine view for TLAS packing.
  std::array<float, 12> to_rows3x4() const {
    return {at(0, 0), at(0, 1), at(0, 2), at(0, 3), at(1, 0), at(1, 1),
            at(1, 2), at(1, 3), at(2, 0), at(2, 1), at(2, 2), at(2, 3)};
  }

  Mat4 inverse() const {
    // Exact affine 4x4 inverse via upper-left 3x3 cofactor expansion; falls back to identity
    // only on singular matrices? Better: throw on singular determinant.
    float a00 = at(0, 0), a01 = at(0, 1), a02 = at(0, 2);
    float a10 = at(1, 0), a11 = at(1, 1), a12 = at(1, 2);
    float a20 = at(2, 0), a21 = at(2, 1), a22 = at(2, 2);
    float c00 = a11 * a22 - a12 * a21;
    float c01 = a12 * a20 - a10 * a22;
    float c02 = a10 * a21 - a11 * a20;
    float det = a00 * c00 + a01 * c01 + a02 * c02;
    if (std::abs(det) < 1e-18f || !std::isfinite(det))
      throw std::invalid_argument("singular transform matrix");
    float inv_det = 1.f / det;
    Mat4 inv;
    inv.at(0, 0) = c00 * inv_det;
    inv.at(0, 1) = (a02 * a21 - a01 * a22) * inv_det;
    inv.at(0, 2) = (a01 * a12 - a02 * a11) * inv_det;
    inv.at(1, 0) = c01 * inv_det;
    inv.at(1, 1) = (a00 * a22 - a02 * a20) * inv_det;
    inv.at(1, 2) = (a02 * a10 - a00 * a12) * inv_det;
    inv.at(2, 0) = c02 * inv_det;
    inv.at(2, 1) = (a01 * a20 - a00 * a21) * inv_det;
    inv.at(2, 2) = (a00 * a11 - a01 * a10) * inv_det;
    V t{at(0, 3), at(1, 3), at(2, 3)};
    V nt = inv.transform_vector(-t);
    inv.at(0, 3) = nt.x;
    inv.at(1, 3) = nt.y;
    inv.at(2, 3) = nt.z;
    return inv;
  }

  // Inverse-transpose of upper-left 3x3, stored in a 4x4 matrix with zero translation.
  Mat4 normal_matrix() const {
    Mat4 inv = inverse();
    Mat4 nm;
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c)
        nm.at(r, c) = inv.at(c, r);
    return nm;
  }
};

inline Mat4 operator*(const Mat4 &a, const Mat4 &b) {
  Mat4 out;
  for (int c = 0; c < 4; ++c) {
    for (int r = 0; r < 4; ++r) {
      float sum = 0.f;
      for (int k = 0; k < 4; ++k)
        sum += a.at(r, k) * b.at(k, c);
      out.at(r, c) = sum;
    }
  }
  return out;
}

// ---------- Geometry ----------

struct CurveSet {
  std::vector<V> control_points;
  std::vector<float> radii;
  // CSR strand offsets: strand i uses control_points[offsets[i] .. offsets[i + 1]).
  std::vector<uint32_t> curve_offsets;
  std::vector<Vec2> uvs;
  uint32_t degree = 1; // 1 = linear segments, 3 = cubic B-spline/Bezier

  bool empty() const { return control_points.empty() || curve_offsets.size() < 2; }
  size_t strand_count() const { return curve_offsets.size() < 2 ? 0 : curve_offsets.size() - 1; }

  Box compute_bounds() const {
    Box b;
    for (size_t i = 0; i < control_points.size(); ++i) {
      float r = i < radii.size() ? max(0.f, radii[i]) : 0.f;
      b.add(control_points[i] - V(r));
      b.add(control_points[i] + V(r));
    }
    return b;
  }
};

struct SkinWeight {
  std::array<uint16_t, 4> joints{0, 0, 0, 0};
  std::array<float, 4> weights{0.f, 0.f, 0.f, 0.f};
};

struct MorphTarget {
  std::string name;
  std::vector<V> position_deltas;
  std::vector<V> normal_deltas;
  std::vector<V> tangent_deltas;
};

enum class GeometryType : uint8_t { TriangleMesh = 0, CurveSet = 1 };

struct Geometry {
  GeometryId id = kInvalidId;
  std::string name;
  GeometryType type = GeometryType::TriangleMesh;
  // Directly wraps prisma::Mesh as a reusable BLAS shared across many Instances.
  std::shared_ptr<Mesh> mesh;
  std::vector<Vec2> uvs;
  std::vector<Vec4> tangents; // xyz = tangent, w = handedness (+1 / -1)
  std::vector<SkinWeight> skin_weights;
  std::vector<MorphTarget> morph_targets;
  CurveSet curves;
  Box local_bounds{};
  Version version = 1;
  DirtyMask dirty = dirtyBit(DirtyFlag::Geometry);

  size_t triangle_count() const {
    return (type == GeometryType::TriangleMesh && mesh) ? mesh->faces.size() : 0u;
  }

  size_t vertex_count() const {
    if (type == GeometryType::CurveSet)
      return curves.control_points.size();
    return mesh ? mesh->points.size() : 0u;
  }

  void compute_local_bounds() {
    Box b;
    if (type == GeometryType::CurveSet) {
      b = curves.compute_bounds();
    } else if (mesh) {
      for (const auto &v : mesh->points)
        b.add(v.p);
    }
    local_bounds = b;
  }
};

// ---------- Instance ----------

struct Instance {
  InstanceId id = kInvalidId;
  std::string name;
  GeometryId geometry_id = kInvalidId;
  MaterialId material_id = kInvalidId;
  Mat4 transform = Mat4::identity();
  Mat4 inverse_transform = Mat4::identity();
  Mat4 normal_matrix = Mat4::identity();
  Mat4 prev_transform = Mat4::identity();
  uint32_t ray_mask = 0xFFFFFFFFu;
  bool visible = true;
  SkeletonId skeleton_id = kInvalidId;
  std::vector<float> morph_weights;
  Version version = 1;
  DirtyMask dirty = dirtyBit(DirtyFlag::Transform);

  void set_transform(const Mat4 &world, bool capture_prev = true) {
    // Compute derived matrices before mutating any member (strong exception safety).
    Mat4 inv = world.inverse();
    Mat4 nm = inv.transpose();
    nm.at(0, 3) = nm.at(1, 3) = nm.at(2, 3) = 0.f;
    nm.at(3, 0) = nm.at(3, 1) = nm.at(3, 2) = 0.f;
    nm.at(3, 3) = 1.f;
    if (capture_prev)
      prev_transform = transform;
    transform = world;
    inverse_transform = inv;
    normal_matrix = nm;
    dirty |= dirtyBit(DirtyFlag::Transform);
    ++version;
  }

  Box world_bounds(const Box &local) const {
    Box out;
    for (int i = 0; i < 8; ++i) {
      V corner{(i & 1) ? local.hi.x : local.lo.x, (i & 2) ? local.hi.y : local.lo.y,
               (i & 4) ? local.hi.z : local.lo.z};
      out.add(transform.transform_point(corner));
    }
    return out;
  }
};

// ---------- Material (OpenPBR Surface + Legacy Studio bridge) ----------

// Mirrors workbench::Ink in studio/scene.hpp without coupling include/prisma/ to studio/.
struct LegacyInk {
  V color{0.8f, 0.8f, 0.8f};
  float metal = 0.f;
  float rough = 0.5f;
  float ior = 1.f;
  float grain = 0.f;
  float coat = 0.f;
  float anisotropy = 0.f;
};

struct Material {
  MaterialId id = kInvalidId;
  std::string name;

  // Base
  V base_color{0.8f, 0.8f, 0.8f};
  float base_weight = 1.f;
  float metalness = 0.f;

  // Specular
  float specular_roughness = 0.5f;
  float specular_ior = 1.5f;
  float specular_anisotropy = 0.f;
  float specular_rotation = 0.f;

  // Clearcoat
  float coat_weight = 0.f;
  float coat_roughness = 0.08f;
  float coat_ior = 1.5f;
  V coat_color{1.f, 1.f, 1.f};

  // Sheen (microfiber / fabric)
  float sheen_weight = 0.f;
  float sheen_roughness = 0.3f;
  V sheen_color{1.f, 1.f, 1.f};

  // Thin-film interference
  float thin_film_weight = 0.f;
  float thin_film_thickness_nm = 500.f;
  float thin_film_ior = 1.5f;

  // Transmission & nested dielectrics
  float transmission_weight = 0.f;
  V transmission_color{1.f, 1.f, 1.f};
  float transmission_depth = 0.f;
  int32_t transmission_priority = 0;

  // Subsurface scattering
  float subsurface_weight = 0.f;
  V subsurface_color{1.f, 1.f, 1.f};
  float subsurface_radius = 1.f;

  // Emission
  V emission_color{1.f, 1.f, 1.f};
  float emission_luminance = 0.f;

  // Opacity & legacy Studio grain preservation
  float opacity = 1.f;
  float legacy_grain = 0.f;

  // Texture references by channel
  TextureId base_color_tex = kInvalidId;
  TextureId roughness_tex = kInvalidId;
  TextureId normal_tex = kInvalidId;
  TextureId height_tex = kInvalidId;
  TextureId metallic_tex = kInvalidId;
  TextureId emission_tex = kInvalidId;
  TextureId opacity_tex = kInvalidId;
  float displacement_scale = 0.f;
  float normal_scale = 1.f;

  Version version = 1;
  DirtyMask dirty = dirtyBit(DirtyFlag::Material);

  static Material from_legacy(const LegacyInk &ink, MaterialId id = kInvalidId,
                              std::string name = {}) {
    Material m;
    m.id = id;
    m.name = std::move(name);
    m.base_color = ink.color;
    m.base_weight = 1.f;
    m.metalness = ink.metal;
    m.specular_roughness = ink.rough;
    // Opaque Studio materials use F0 = 0.04 (OpenPBR dielectric IOR 1.5).
    m.specular_ior = ink.ior > 1.f ? ink.ior : 1.5f;
    m.specular_anisotropy = ink.anisotropy;
    m.coat_weight = ink.coat;
    m.legacy_grain = ink.grain;
    if (ink.ior > 1.f) {
      m.transmission_weight = 1.f;
      m.transmission_color = ink.color;
      m.transmission_depth = 0.5f;
    }
    return m;
  }

  LegacyInk to_legacy() const {
    const bool transmissive = transmission_weight > 0.f && specular_ior > 1.f;
    return LegacyInk{transmissive ? transmission_color : base_color,
                     metalness,
                     specular_roughness,
                     transmissive ? specular_ior : 1.f,
                     legacy_grain,
                     coat_weight,
                     specular_anisotropy};
  }
};

// ---------- Texture ----------

enum class TextureFormat : uint8_t { RGB8 = 0, RGBA8 = 1, F32 = 2 };
enum class ColorSpace : uint8_t { Linear = 0, sRGB = 1 };
enum class WrapMode : uint8_t { Repeat = 0, ClampToEdge = 1, MirroredRepeat = 2 };
enum class FilterMode : uint8_t { Nearest = 0, Linear = 1 };

struct UvTransform {
  Vec2 offset{0.f, 0.f};
  Vec2 scale{1.f, 1.f};
  float rotation_rad = 0.f;
};

struct Texture {
  TextureId id = kInvalidId;
  std::string name;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t channels = 4; // 3 for RGB8, 4 for RGBA8, 1/3/4 for F32
  TextureFormat format = TextureFormat::RGBA8;
  ColorSpace color_space = ColorSpace::sRGB;
  WrapMode wrap_u = WrapMode::Repeat;
  WrapMode wrap_v = WrapMode::Repeat;
  FilterMode filter = FilterMode::Linear;
  std::string path;
  // Optional decoded linear floating-point buffer (width * height * channels).
  std::vector<float> linear_data;
  UvTransform uv_transform{};
  Version version = 1;
  DirtyMask dirty = dirtyBit(DirtyFlag::Texture);
};

// ---------- Camera ----------

struct Camera {
  CameraId id = kInvalidId;
  std::string name;
  V eye{0.f, 1.f, 5.f};
  V target{0.f, 0.f, 0.f};
  V up{0.f, 1.f, 0.f};
  float fov_deg = 45.f;
  // 0 means derive from fov_deg using a 36 mm full-frame sensor width.
  float focal_mm = 0.f;
  // 0 means pinhole camera (zero aperture radius).
  float f_stop = 0.f;
  // 0 means focus on target distance.
  float focus_mm = 0.f;
  float shutter_open = 0.f;
  float shutter_close = 0.f;

  // Previous frame pose for motion blur and temporal reprojection.
  V prev_eye{0.f, 1.f, 5.f};
  V prev_target{0.f, 0.f, 0.f};
  V prev_up{0.f, 1.f, 0.f};

  Version version = 1;
  DirtyMask dirty = dirtyBit(DirtyFlag::Camera);

  void set_pose(V new_eye, V new_target, V new_up = {0.f, 1.f, 0.f}, bool capture_prev = true) {
    if (capture_prev) {
      prev_eye = eye;
      prev_target = target;
      prev_up = up;
    }
    eye = new_eye;
    target = new_target;
    up = new_up;
    dirty |= dirtyBit(DirtyFlag::Camera);
    ++version;
  }

  // unit_scale converts eye/target from caller units to Lens units (e.g. 0.01f for Studio cm->dm).
  // focus_mm_scale converts millimetres to Lens units (0.001f for metres; 0.01f for Studio dm).
  Lens to_lens(float unit_scale = 1.f, float focus_mm_scale = 0.001f) const {
    float eff_fov = focal_mm > 0.f ? 2.f * std::atan(18.f / focal_mm) * 180.f / pi : fov_deg;
    float eff_mm = focal_mm > 0.f ? focal_mm : 18.f / std::tan(rad(fov_deg) * 0.5f);
    V e = eye * unit_scale;
    V t = target * unit_scale;
    if (focus_mm > 0.f)
      t = e + unit(t - e) * (focus_mm * focus_mm_scale);
    float aperture = f_stop > 0.f ? (0.5f * focus_mm_scale * eff_mm / f_stop) : 0.f;
    return Lens(e, t, eff_fov, aperture, up);
  }
};

// ---------- Light ----------

enum class LightType : uint8_t {
  AreaRect = 0,
  AreaDisc = 1,
  Point = 2,
  Directional = 3,
  EnvironmentHDRI = 4
};

enum LightFlags : uint32_t {
  LightFlagNone = 0,
  LightVisibleToCamera = 1u << 0,
  LightVisibleToDiffuse = 1u << 1,
  LightVisibleToSpecular = 1u << 2,
  LightEnableMIS = 1u << 3,
  LightCastShadow = 1u << 4,
  LightFlagsDefault = LightVisibleToCamera | LightVisibleToDiffuse | LightVisibleToSpecular |
                      LightEnableMIS | LightCastShadow
};

struct Light {
  LightId id = kInvalidId;
  std::string name;
  LightType type = LightType::AreaRect;
  V position{0.f, 3.f, 0.f};
  V direction{0.f, -1.f, 0.f};
  V up{0.f, 0.f, 1.f};
  Vec2 size{1.f, 1.f}; // width, height for AreaRect; radius in x for AreaDisc
  V radiance{1.f, 1.f, 1.f};
  float rotation_rad = 0.f; // tilt for area lights, azimuth for EnvironmentHDRI
  float gain = 1.f;
  TextureId environment_tex = kInvalidId;
  uint32_t flags = LightFlagsDefault;
  Version version = 1;
  DirtyMask dirty = dirtyBit(DirtyFlag::Light);
};

// ---------- Animation ----------

enum class Interpolation : uint8_t { Step = 0, Linear = 1, CubicSpline = 2 };

struct KeyframeVec3 {
  float time = 0.f;
  V value{};
  V in_tangent{};
  V out_tangent{};
};

struct KeyframeQuat {
  float time = 0.f;
  Quat value{};
  Quat in_tangent{0.f, 0.f, 0.f, 0.f};
  Quat out_tangent{0.f, 0.f, 0.f, 0.f};
};

struct KeyframeScalar {
  float time = 0.f;
  float value = 0.f;
  float in_tangent = 0.f;
  float out_tangent = 0.f;
};

namespace detail {
inline float hermite_scalar(float p0, float m0, float p1, float m1, float u, float dt) {
  const float u2 = u * u;
  const float u3 = u2 * u;
  const float h00 = 2.f * u3 - 3.f * u2 + 1.f;
  const float h10 = u3 - 2.f * u2 + u;
  const float h01 = -2.f * u3 + 3.f * u2;
  const float h11 = u3 - u2;
  return h00 * p0 + h10 * (dt * m0) + h01 * p1 + h11 * (dt * m1);
}

inline V hermite_vec3(V p0, V m0, V p1, V m1, float u, float dt) {
  return {hermite_scalar(p0.x, m0.x, p1.x, m1.x, u, dt),
          hermite_scalar(p0.y, m0.y, p1.y, m1.y, u, dt),
          hermite_scalar(p0.z, m0.z, p1.z, m1.z, u, dt)};
}

inline Quat hermite_quat(Quat p0, Quat m0, Quat p1, Quat m1, float u, float dt) {
  return normalize({hermite_scalar(p0.x, m0.x, p1.x, m1.x, u, dt),
                    hermite_scalar(p0.y, m0.y, p1.y, m1.y, u, dt),
                    hermite_scalar(p0.z, m0.z, p1.z, m1.z, u, dt),
                    hermite_scalar(p0.w, m0.w, p1.w, m1.w, u, dt)});
}

template <class Key, class Fn>
inline auto sample_track(const std::vector<Key> &keys, float t, auto fallback, Fn interp) {
  if (keys.empty())
    return fallback;
  if (keys.size() == 1 || t <= keys.front().time)
    return keys.front().value;
  if (t >= keys.back().time)
    return keys.back().value;
  auto it = std::upper_bound(keys.begin(), keys.end(), t,
                             [](float v, const Key &k) { return v < k.time; });
  const Key &a = *(it - 1);
  const Key &b = *it;
  float span = b.time - a.time;
  float u = span > 1e-8f ? std::clamp((t - a.time) / span, 0.f, 1.f) : 0.f;
  return interp(a, b, u, span);
}
} // namespace detail

struct TransformTrack {
  InstanceId target_instance = kInvalidId;
  // kInvalidJoint targets the instance root transform directly.
  uint32_t target_joint = kInvalidJoint;
  Interpolation interpolation = Interpolation::Linear;
  std::vector<KeyframeVec3> translations;
  std::vector<KeyframeQuat> rotations;
  std::vector<KeyframeVec3> scales;

  V sample_translation(float t, V fallback = {}) const {
    return detail::sample_track(translations, t, fallback,
                                [this](const KeyframeVec3 &a, const KeyframeVec3 &b, float u,
                                       float dt) {
                                  if (interpolation == Interpolation::Step)
                                    return a.value;
                                  if (interpolation == Interpolation::CubicSpline)
                                    return detail::hermite_vec3(a.value, a.out_tangent, b.value,
                                                                b.in_tangent, u, dt);
                                  return mix(a.value, b.value, u);
                                });
  }

  Quat sample_rotation(float t, Quat fallback = {}) const {
    return detail::sample_track(rotations, t, fallback,
                                [this](const KeyframeQuat &a, const KeyframeQuat &b, float u,
                                       float dt) {
                                  if (interpolation == Interpolation::Step)
                                    return normalize(a.value);
                                  if (interpolation == Interpolation::CubicSpline)
                                    return detail::hermite_quat(a.value, a.out_tangent, b.value,
                                                                b.in_tangent, u, dt);
                                  return slerp(a.value, b.value, u);
                                });
  }

  V sample_scale(float t, V fallback = V(1.f)) const {
    return detail::sample_track(scales, t, fallback,
                                [this](const KeyframeVec3 &a, const KeyframeVec3 &b, float u,
                                       float dt) {
                                  if (interpolation == Interpolation::Step)
                                    return a.value;
                                  if (interpolation == Interpolation::CubicSpline)
                                    return detail::hermite_vec3(a.value, a.out_tangent, b.value,
                                                                b.in_tangent, u, dt);
                                  return mix(a.value, b.value, u);
                                });
  }
};

struct MorphTrack {
  InstanceId target_instance = kInvalidId;
  uint32_t target_index = 0;
  Interpolation interpolation = Interpolation::Linear;
  std::vector<KeyframeScalar> weights;

  float sample(float t, float fallback = 0.f) const {
    return detail::sample_track(weights, t, fallback,
                                [this](const KeyframeScalar &a, const KeyframeScalar &b, float u,
                                       float dt) {
                                  if (interpolation == Interpolation::Step)
                                    return a.value;
                                  if (interpolation == Interpolation::CubicSpline)
                                    return detail::hermite_scalar(a.value, a.out_tangent, b.value,
                                                                  b.in_tangent, u, dt);
                                  return a.value + (b.value - a.value) * u;
                                });
  }
};

struct Joint {
  std::string name;
  int32_t parent = -1;
  Mat4 local_bind = Mat4::identity();
  Mat4 inverse_bind = Mat4::identity();
};

struct Skeleton {
  SkeletonId id = kInvalidId;
  std::string name;
  std::vector<Joint> joints;
  Version version = 1;
  DirtyMask dirty = dirtyBit(DirtyFlag::Animation);
};

struct AnimationClip {
  AnimationId id = kInvalidId;
  std::string name;
  float duration = 0.f;
  bool loop = true;
  std::vector<TransformTrack> transform_tracks;
  std::vector<MorphTrack> morph_tracks;
  Version version = 1;
  DirtyMask dirty = dirtyBit(DirtyFlag::Animation);
};

// ---------- ResourcePool & Scene ----------

// Contiguous vector storage with O(1) ResourceId lookup (low RSS for 10k+ instances).
// Pointers/references returned by find() may be invalidated by upsert() or remove().
template <class T> class ResourcePool {
  std::vector<T> items_;
  std::unordered_map<ResourceId, size_t> index_;

public:
  T &upsert(T value, ResourceId &next_id, Version &scene_version) {
    if (value.id == kInvalidId)
      value.id = next_id++;
    else if (value.id >= next_id)
      next_id = value.id + 1;

    ++scene_version;
    if (auto it = index_.find(value.id); it != index_.end()) {
      T &slot = items_[it->second];
      value.version = slot.version + 1;
      slot = std::move(value);
      return slot;
    }
    value.version = std::max<Version>(value.version, 1);
    index_[value.id] = items_.size();
    items_.push_back(std::move(value));
    return items_.back();
  }

  bool remove(ResourceId id, Version &scene_version) {
    auto it = index_.find(id);
    if (it == index_.end())
      return false;
    const size_t pos = it->second;
    const size_t last = items_.size() - 1;
    if (pos != last) {
      items_[pos] = std::move(items_[last]);
      index_[items_[pos].id] = pos;
    }
    items_.pop_back();
    index_.erase(it);
    ++scene_version;
    return true;
  }

  T *find(ResourceId id) {
    auto it = index_.find(id);
    return it == index_.end() ? nullptr : &items_[it->second];
  }

  const T *find(ResourceId id) const {
    auto it = index_.find(id);
    return it == index_.end() ? nullptr : &items_[it->second];
  }

  bool contains(ResourceId id) const { return index_.find(id) != index_.end(); }
  size_t size() const { return items_.size(); }
  bool empty() const { return items_.empty(); }
  void reserve(size_t n) {
    items_.reserve(n);
    index_.reserve(n);
  }
  void clear() {
    items_.clear();
    index_.clear();
  }
  void clear_dirty() {
    for (auto &item : items_)
      item.dirty = 0;
  }

  std::vector<T> &items() { return items_; }
  const std::vector<T> &items() const { return items_; }
  auto begin() { return items_.begin(); }
  auto end() { return items_.end(); }
  auto begin() const { return items_.begin(); }
  auto end() const { return items_.end(); }
};

class Scene {
  ResourceId next_id_ = 1;
  Version version_ = 1;
  DirtyMask dirty_mask_ = 0;

  ResourcePool<Geometry> geometries_;
  ResourcePool<Instance> instances_;
  ResourcePool<Material> materials_;
  ResourcePool<Texture> textures_;
  ResourcePool<Light> lights_;
  ResourcePool<Camera> cameras_;
  ResourcePool<AnimationClip> animations_;
  ResourcePool<Skeleton> skeletons_;

  FilmConfig film_{};
  CameraId active_camera_id_ = kInvalidId;
  double time_sec_ = 0.0;

public:
  Version version() const { return version_; }
  DirtyMask dirty_mask() const { return dirty_mask_; }
  bool is_dirty(DirtyFlag flag) const { return hasDirty(dirty_mask_, flag); }
  void mark_dirty(DirtyFlag flag) { dirty_mask_ |= dirtyBit(flag); }

  double time_sec() const { return time_sec_; }
  void set_time(double seconds) {
    if (seconds != time_sec_) {
      time_sec_ = seconds;
      dirty_mask_ |= dirtyBit(DirtyFlag::Animation);
      ++version_;
    }
  }

  CameraId active_camera_id() const { return active_camera_id_; }
  void set_active_camera(CameraId id) {
    if (id != active_camera_id_) {
      active_camera_id_ = id;
      dirty_mask_ |= dirtyBit(DirtyFlag::Camera);
      ++version_;
    }
  }

  const FilmConfig &film() const { return film_; }
  void set_film(const FilmConfig &cfg) {
    if (!cfg.validate())
      throw std::invalid_argument("invalid FilmConfig");
    film_ = cfg;
    dirty_mask_ |= dirtyBit(DirtyFlag::Film);
    ++version_;
  }

  // ---- Geometry ----
  Geometry &upsert_geometry(Geometry g) {
    g.dirty |= dirtyBit(DirtyFlag::Geometry);
    dirty_mask_ |= dirtyBit(DirtyFlag::Geometry);
    return geometries_.upsert(std::move(g), next_id_, version_);
  }
  bool remove_geometry(GeometryId id) {
    if (!geometries_.remove(id, version_))
      return false;
    dirty_mask_ |= dirtyBit(DirtyFlag::Geometry);
    return true;
  }
  Geometry *geometry(GeometryId id) { return geometries_.find(id); }
  const Geometry *geometry(GeometryId id) const { return geometries_.find(id); }
  const ResourcePool<Geometry> &geometries() const { return geometries_; }
  void reserve_instances(size_t n) { instances_.reserve(n); }

  // ---- Instance ----
  Instance &upsert_instance(Instance inst) {
    inst.dirty |= dirtyBit(DirtyFlag::Transform);
    dirty_mask_ |= dirtyBit(DirtyFlag::Transform);
    return instances_.upsert(std::move(inst), next_id_, version_);
  }
  bool remove_instance(InstanceId id) {
    if (!instances_.remove(id, version_))
      return false;
    dirty_mask_ |= dirtyBit(DirtyFlag::Transform);
    return true;
  }
  Instance *instance(InstanceId id) { return instances_.find(id); }
  const Instance *instance(InstanceId id) const { return instances_.find(id); }
  const ResourcePool<Instance> &instances() const { return instances_; }

  bool set_instance_transform(InstanceId id, const Mat4 &world, bool capture_prev = true) {
    Instance *inst = instances_.find(id);
    if (!inst)
      return false;
    inst->set_transform(world, capture_prev);
    dirty_mask_ |= dirtyBit(DirtyFlag::Transform);
    ++version_;
    return true;
  }

  // ---- Material ----
  Material &upsert_material(Material mat) {
    mat.dirty |= dirtyBit(DirtyFlag::Material);
    dirty_mask_ |= dirtyBit(DirtyFlag::Material);
    return materials_.upsert(std::move(mat), next_id_, version_);
  }
  bool remove_material(MaterialId id) {
    if (!materials_.remove(id, version_))
      return false;
    dirty_mask_ |= dirtyBit(DirtyFlag::Material);
    return true;
  }
  Material *material(MaterialId id) { return materials_.find(id); }
  const Material *material(MaterialId id) const { return materials_.find(id); }
  const ResourcePool<Material> &materials() const { return materials_; }

  // ---- Texture ----
  Texture &upsert_texture(Texture tex) {
    tex.dirty |= dirtyBit(DirtyFlag::Texture);
    dirty_mask_ |= dirtyBit(DirtyFlag::Texture);
    return textures_.upsert(std::move(tex), next_id_, version_);
  }
  bool remove_texture(TextureId id) {
    if (!textures_.remove(id, version_))
      return false;
    dirty_mask_ |= dirtyBit(DirtyFlag::Texture);
    return true;
  }
  Texture *texture(TextureId id) { return textures_.find(id); }
  const Texture *texture(TextureId id) const { return textures_.find(id); }
  const ResourcePool<Texture> &textures() const { return textures_; }

  // ---- Light ----
  Light &upsert_light(Light light) {
    light.dirty |= dirtyBit(DirtyFlag::Light);
    dirty_mask_ |= dirtyBit(DirtyFlag::Light);
    return lights_.upsert(std::move(light), next_id_, version_);
  }
  bool remove_light(LightId id) {
    if (!lights_.remove(id, version_))
      return false;
    dirty_mask_ |= dirtyBit(DirtyFlag::Light);
    return true;
  }
  Light *light(LightId id) { return lights_.find(id); }
  const Light *light(LightId id) const { return lights_.find(id); }
  const ResourcePool<Light> &lights() const { return lights_; }

  // ---- Camera ----
  Camera &upsert_camera(Camera cam) {
    cam.dirty |= dirtyBit(DirtyFlag::Camera);
    dirty_mask_ |= dirtyBit(DirtyFlag::Camera);
    Camera &stored = cameras_.upsert(std::move(cam), next_id_, version_);
    if (active_camera_id_ == kInvalidId)
      active_camera_id_ = stored.id;
    return stored;
  }
  bool remove_camera(CameraId id) {
    if (!cameras_.remove(id, version_))
      return false;
    if (active_camera_id_ == id)
      active_camera_id_ = cameras_.empty() ? kInvalidId : cameras_.items().front().id;
    dirty_mask_ |= dirtyBit(DirtyFlag::Camera);
    return true;
  }
  Camera *camera(CameraId id) { return cameras_.find(id); }
  const Camera *camera(CameraId id) const { return cameras_.find(id); }
  const ResourcePool<Camera> &cameras() const { return cameras_; }

  // ---- Animation & Skeleton ----
  AnimationClip &upsert_animation(AnimationClip clip) {
    clip.dirty |= dirtyBit(DirtyFlag::Animation);
    dirty_mask_ |= dirtyBit(DirtyFlag::Animation);
    return animations_.upsert(std::move(clip), next_id_, version_);
  }
  bool remove_animation(AnimationId id) {
    if (!animations_.remove(id, version_))
      return false;
    dirty_mask_ |= dirtyBit(DirtyFlag::Animation);
    return true;
  }
  AnimationClip *animation(AnimationId id) { return animations_.find(id); }
  const AnimationClip *animation(AnimationId id) const { return animations_.find(id); }
  const ResourcePool<AnimationClip> &animations() const { return animations_; }

  Skeleton &upsert_skeleton(Skeleton skel) {
    skel.dirty |= dirtyBit(DirtyFlag::Animation);
    dirty_mask_ |= dirtyBit(DirtyFlag::Animation);
    return skeletons_.upsert(std::move(skel), next_id_, version_);
  }
  bool remove_skeleton(SkeletonId id) {
    if (!skeletons_.remove(id, version_))
      return false;
    dirty_mask_ |= dirtyBit(DirtyFlag::Animation);
    return true;
  }
  Skeleton *skeleton(SkeletonId id) { return skeletons_.find(id); }
  const Skeleton *skeleton(SkeletonId id) const { return skeletons_.find(id); }
  const ResourcePool<Skeleton> &skeletons() const { return skeletons_; }

  void clear_dirty() {
    dirty_mask_ = 0;
    geometries_.clear_dirty();
    instances_.clear_dirty();
    materials_.clear_dirty();
    textures_.clear_dirty();
    lights_.clear_dirty();
    cameras_.clear_dirty();
    animations_.clear_dirty();
    skeletons_.clear_dirty();
  }

  // Unique triangle count across stored geometries (no instancing multiplication).
  size_t total_unique_triangles() const {
    size_t total = 0;
    for (const auto &g : geometries_)
      total += g.triangle_count();
    return total;
  }

  // Total triangles expanded across visible instances (for BVH/throughput reporting).
  size_t total_instanced_triangles() const {
    size_t total = 0;
    for (const auto &inst : instances_) {
      if (!inst.visible)
        continue;
      if (const auto *g = geometries_.find(inst.geometry_id))
        total += g->triangle_count();
    }
    return total;
  }

  // Validates all cross-entity references. Returns false and populates *error on failure.
  bool validate(std::string *error = nullptr) const {
    auto fail = [&](const std::string &msg) {
      if (error)
        *error = msg;
      return false;
    };
    if (!film_.validate())
      return fail("invalid film configuration");
    if (active_camera_id_ != kInvalidId && !cameras_.contains(active_camera_id_))
      return fail("active_camera_id references missing camera");
    for (const auto &inst : instances_) {
      if (!geometries_.contains(inst.geometry_id))
        return fail("instance references missing geometry");
      if (inst.material_id != kInvalidId && !materials_.contains(inst.material_id))
        return fail("instance references missing material");
      if (inst.skeleton_id != kInvalidId && !skeletons_.contains(inst.skeleton_id))
        return fail("instance references missing skeleton");
    }
    for (const auto &mat : materials_) {
      for (TextureId tid : {mat.base_color_tex, mat.roughness_tex, mat.normal_tex, mat.height_tex,
                            mat.metallic_tex, mat.emission_tex, mat.opacity_tex}) {
        if (tid != kInvalidId && !textures_.contains(tid))
          return fail("material references missing texture");
      }
    }
    for (const auto &l : lights_) {
      if (l.environment_tex != kInvalidId && !textures_.contains(l.environment_tex))
        return fail("light references missing environment texture");
    }
    return true;
  }
};

} // namespace prisma::scene
