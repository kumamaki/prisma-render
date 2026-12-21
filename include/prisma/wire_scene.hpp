#pragma once
#include "scene_ir.hpp"
#include "wire.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <istream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

// Header-only C++20 decoder for PRMW v1 / PWS1 binary scene wire streams
// emitted by studio/gltf_import.py and studio/obj_import.py.
// Compiles standalone with zero external dependencies.
namespace prisma::wire {

inline constexpr uint32_t kFlagEncodedImage = 1u << 8;
inline constexpr uint32_t kMaxWireStringBytes = 16u * 1024u * 1024u;
inline constexpr uint32_t kMaxWireElementCount = 60u * 1024u * 1024u;

namespace detail {

class ByteReader {
  const uint8_t *data_ = nullptr;
  size_t size_ = 0;
  size_t pos_ = 0;

public:
  explicit ByteReader(std::span<const uint8_t> s) : data_(s.data()), size_(s.size()) {}

  size_t remaining() const { return size_ - pos_; }
  bool eof() const { return pos_ == size_; }

  void require(size_t n, const char *label) const {
    if (n > remaining())
      throw std::runtime_error(std::string("wire_scene: truncated ") + label);
  }

  template <class T> T read_pod(const char *label) {
    static_assert(std::is_trivially_copyable_v<T>);
    require(sizeof(T), label);
    T v{};
    std::memcpy(&v, data_ + pos_, sizeof(T));
    pos_ += sizeof(T);
    return v;
  }

  std::span<const uint8_t> read_bytes(size_t n, const char *label) {
    require(n, label);
    std::span<const uint8_t> out(data_ + pos_, n);
    pos_ += n;
    return out;
  }

  bool match_tag(const char tag[4]) const {
    return remaining() >= 4 && std::memcmp(data_ + pos_, tag, 4) == 0;
  }

  void skip_tag(const char tag[4], const char *label) {
    if (!match_tag(tag))
      throw std::runtime_error(std::string("wire_scene: unexpected tag for ") + label);
    pos_ += 4;
  }

  std::string read_str(const char *label) {
    uint32_t len = read_pod<uint32_t>(label);
    if (len > kMaxWireStringBytes)
      throw std::runtime_error(std::string("wire_scene: string too large for ") + label);
    auto bytes = read_bytes(len, label);
    return std::string(reinterpret_cast<const char *>(bytes.data()), bytes.size());
  }

  V read_vec3(const char *label) {
    float x = read_pod<float>(label);
    float y = read_pod<float>(label);
    float z = read_pod<float>(label);
    return {x, y, z};
  }

  scene::Quat read_quat(const char *label) {
    float x = read_pod<float>(label);
    float y = read_pod<float>(label);
    float z = read_pod<float>(label);
    float w = read_pod<float>(label);
    return {x, y, z, w};
  }

  scene::Mat4 read_mat4(const char *label) {
    scene::Mat4 m;
    for (int i = 0; i < 16; ++i)
      m.m[i] = read_pod<float>(label);
    return m;
  }
};

inline float srgb_to_linear(uint8_t c) {
  float x = float(c) * (1.f / 255.f);
  return x <= 0.04045f ? x * (1.f / 12.92f) : std::pow((x + 0.055f) * (1.f / 1.055f), 2.4f);
}

inline void ensure_geometry(scene::Scene &dst, scene::GeometryId gid) {
  if (gid == scene::kInvalidId)
    throw std::runtime_error("wire_scene: geometry resource_id cannot be 0");
  if (!dst.geometry(gid)) {
    scene::Geometry g;
    g.id = gid;
    g.type = scene::GeometryType::TriangleMesh;
    g.mesh = std::make_shared<Mesh>();
    dst.upsert_geometry(std::move(g));
  }
  scene::Geometry *g = dst.geometry(gid);
  if (!g->mesh)
    g->mesh = std::make_shared<Mesh>();
}

inline void check_count(uint32_t count, const char *label) {
  if (count > kMaxWireElementCount)
    throw std::runtime_error(std::string("wire_scene: element count too large for ") + label);
}

inline bool is_finite_mat4(const scene::Mat4 &m) {
  for (float v : m.m)
    if (!std::isfinite(v))
      return false;
  return true;
}

inline void decode_hello(scene::Scene &dst, std::span<const uint8_t> payload,
                         scene::CameraId &pending_active_cam, double &pending_time,
                         bool &saw_hello) {
  ByteReader r(payload);
  r.skip_tag("PWS1", "Hello");
  (void)r.read_pod<uint64_t>("scene.version");
  pending_active_cam = r.read_pod<uint32_t>("scene.active_camera_id");
  pending_time = r.read_pod<double>("scene.time_sec");
  (void)r.read_str("scene.name");
  if (!std::isfinite(pending_time))
    throw std::runtime_error("wire_scene: non-finite scene time");
  dst.set_time(pending_time);
  saw_hello = true;
}

inline void decode_texture(scene::Scene &dst, uint32_t resource_id, uint32_t flags,
                           std::span<const uint8_t> payload) {
  if (resource_id == scene::kInvalidId)
    throw std::runtime_error("wire_scene: texture resource_id cannot be 0");
  ByteReader r(payload);
  TextureHeaderPayload hdr = r.read_pod<TextureHeaderPayload>("texture header");
  uint8_t wrap_u = r.read_pod<uint8_t>("texture.wrap_u");
  uint8_t wrap_v = r.read_pod<uint8_t>("texture.wrap_v");
  uint8_t filter = r.read_pod<uint8_t>("texture.filter");
  (void)r.read_pod<uint8_t>("texture.has_uv_transform");
  float off_x = r.read_pod<float>("texture.uv_offset.x");
  float off_y = r.read_pod<float>("texture.uv_offset.y");
  float scl_x = r.read_pod<float>("texture.uv_scale.x");
  float scl_y = r.read_pod<float>("texture.uv_scale.y");
  float rot = r.read_pod<float>("texture.uv_rotation");
  std::string name = r.read_str("texture.name");
  std::string path = r.read_str("texture.path");
  auto raw = r.read_bytes(hdr.byte_length, "texture.data");

  scene::Texture tex;
  tex.id = resource_id;
  tex.name = std::move(name);
  tex.path = std::move(path);
  tex.width = hdr.width;
  tex.height = hdr.height;
  tex.channels = hdr.channels;
  tex.format = static_cast<scene::TextureFormat>(std::min<uint8_t>(hdr.format, 2));
  tex.color_space = static_cast<scene::ColorSpace>(std::min<uint8_t>(hdr.color_space, 1));
  tex.wrap_u = static_cast<scene::WrapMode>(std::min<uint8_t>(wrap_u, 2));
  tex.wrap_v = static_cast<scene::WrapMode>(std::min<uint8_t>(wrap_v, 2));
  tex.filter = static_cast<scene::FilterMode>(std::min<uint8_t>(filter, 1));
  tex.uv_transform.offset = {off_x, off_y};
  tex.uv_transform.scale = {scl_x, scl_y};
  tex.uv_transform.rotation_rad = rot;

  const bool encoded = (flags & kFlagEncodedImage) != 0u;
  if (!encoded && hdr.width > 0 && hdr.height > 0 && hdr.channels > 0 && !raw.empty()) {
    const uint64_t px_count = uint64_t(hdr.width) * uint64_t(hdr.height) * uint64_t(hdr.channels);
    if (px_count > kMaxWireElementCount)
      throw std::runtime_error("wire_scene: texture pixel count exceeds limit");
    if (tex.format == scene::TextureFormat::F32) {
      if (raw.size() != px_count * sizeof(float))
        throw std::runtime_error("wire_scene: F32 texture byte length mismatch");
      tex.linear_data.resize(static_cast<size_t>(px_count));
      std::memcpy(tex.linear_data.data(), raw.data(), raw.size());
    } else {
      if (raw.size() != px_count)
        throw std::runtime_error("wire_scene: 8-bit texture byte length mismatch");
      tex.linear_data.resize(static_cast<size_t>(px_count));
      const bool srgb = tex.color_space == scene::ColorSpace::sRGB;
      for (size_t i = 0; i < tex.linear_data.size(); ++i) {
        const uint32_t ch = static_cast<uint32_t>(i % hdr.channels);
        const bool is_alpha = hdr.channels == 4 && ch == 3;
        tex.linear_data[i] =
            (srgb && !is_alpha) ? srgb_to_linear(raw[i]) : float(raw[i]) * (1.f / 255.f);
      }
    }
  }
  dst.upsert_texture(std::move(tex));
}

inline void decode_materials(scene::Scene &dst, std::span<const uint8_t> payload) {
  ByteReader r(payload);
  r.skip_tag("MAT1", "MaterialBatch");
  uint32_t count = r.read_pod<uint32_t>("material.count");
  check_count(count, "material.count");
  for (uint32_t i = 0; i < count; ++i) {
    scene::Material m;
    m.id = r.read_pod<uint32_t>("material.id");
    m.name = r.read_str("material.name");
    m.base_color = r.read_vec3("material.base_color");
    m.base_weight = r.read_pod<float>("material.base_weight");
    m.metalness = r.read_pod<float>("material.metalness");
    m.specular_roughness = r.read_pod<float>("material.specular_roughness");
    m.specular_ior = r.read_pod<float>("material.specular_ior");
    m.specular_anisotropy = r.read_pod<float>("material.specular_anisotropy");
    m.specular_rotation = r.read_pod<float>("material.specular_rotation");
    m.coat_weight = r.read_pod<float>("material.coat_weight");
    m.coat_roughness = r.read_pod<float>("material.coat_roughness");
    m.coat_ior = r.read_pod<float>("material.coat_ior");
    m.coat_color = r.read_vec3("material.coat_color");
    m.sheen_weight = r.read_pod<float>("material.sheen_weight");
    m.sheen_roughness = r.read_pod<float>("material.sheen_roughness");
    m.sheen_color = r.read_vec3("material.sheen_color");
    m.thin_film_weight = r.read_pod<float>("material.thin_film_weight");
    m.thin_film_thickness_nm = r.read_pod<float>("material.thin_film_thickness_nm");
    m.thin_film_ior = r.read_pod<float>("material.thin_film_ior");
    m.transmission_weight = r.read_pod<float>("material.transmission_weight");
    m.transmission_color = r.read_vec3("material.transmission_color");
    m.transmission_depth = r.read_pod<float>("material.transmission_depth");
    m.transmission_priority = r.read_pod<int32_t>("material.transmission_priority");
    m.subsurface_weight = r.read_pod<float>("material.subsurface_weight");
    m.subsurface_color = r.read_vec3("material.subsurface_color");
    m.subsurface_radius = r.read_pod<float>("material.subsurface_radius");
    m.emission_color = r.read_vec3("material.emission_color");
    m.emission_luminance = r.read_pod<float>("material.emission_luminance");
    m.opacity = r.read_pod<float>("material.opacity");
    m.legacy_grain = r.read_pod<float>("material.legacy_grain");
    m.base_color_tex = r.read_pod<uint32_t>("material.base_color_tex");
    m.roughness_tex = r.read_pod<uint32_t>("material.roughness_tex");
    m.normal_tex = r.read_pod<uint32_t>("material.normal_tex");
    m.height_tex = r.read_pod<uint32_t>("material.height_tex");
    m.metallic_tex = r.read_pod<uint32_t>("material.metallic_tex");
    m.emission_tex = r.read_pod<uint32_t>("material.emission_tex");
    m.opacity_tex = r.read_pod<uint32_t>("material.opacity_tex");
    m.displacement_scale = r.read_pod<float>("material.displacement_scale");
    m.normal_scale = r.read_pod<float>("material.normal_scale");
    dst.upsert_material(std::move(m));
  }
  if (!r.eof())
    throw std::runtime_error("wire_scene: trailing bytes in MaterialBatch");
}

inline void decode_geometry_meta(scene::Scene &dst, uint32_t gid,
                                 std::span<const uint8_t> payload) {
  ensure_geometry(dst, gid);
  scene::Geometry *g = dst.geometry(gid);
  ByteReader r(payload);
  if (r.match_tag("GMET")) {
    r.skip_tag("GMET", "GMET");
    g->name = r.read_str("geometry.name");
    g->local_bounds.lo = r.read_vec3("geometry.bounds_min");
    g->local_bounds.hi = r.read_vec3("geometry.bounds_max");
  } else if (r.match_tag("GSKN")) {
    r.skip_tag("GSKN", "GSKN");
    uint32_t count = r.read_pod<uint32_t>("skin_weight.count");
    check_count(count, "skin_weight.count");
    g->skin_weights.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
      for (int k = 0; k < 4; ++k)
        g->skin_weights[i].joints[k] = r.read_pod<uint16_t>("skin.joint");
      for (int k = 0; k < 4; ++k)
        g->skin_weights[i].weights[k] = r.read_pod<float>("skin.weight");
    }
  } else if (r.match_tag("GMRP")) {
    r.skip_tag("GMRP", "GMRP");
    scene::MorphTarget mt;
    mt.name = r.read_str("morph.name");
    uint32_t count = r.read_pod<uint32_t>("morph.count");
    uint32_t flags = r.read_pod<uint32_t>("morph.flags");
    check_count(count, "morph.count");
    if (flags & 1u) {
      mt.position_deltas.resize(count);
      for (uint32_t i = 0; i < count; ++i)
        mt.position_deltas[i] = r.read_vec3("morph.pos");
    }
    if (flags & 2u) {
      mt.normal_deltas.resize(count);
      for (uint32_t i = 0; i < count; ++i)
        mt.normal_deltas[i] = r.read_vec3("morph.norm");
    }
    if (flags & 4u) {
      mt.tangent_deltas.resize(count);
      for (uint32_t i = 0; i < count; ++i)
        mt.tangent_deltas[i] = r.read_vec3("morph.tan");
    }
    g->morph_targets.push_back(std::move(mt));
  } else {
    throw std::runtime_error("wire_scene: unknown GeometryCurves sub-tag");
  }
}

inline void decode_geometry_vertices(scene::Scene &dst, uint32_t gid,
                                     std::span<const uint8_t> payload) {
  if (payload.size() % (3 * sizeof(float)) != 0)
    throw std::runtime_error("wire_scene: GeometryVertices size not divisible by 12");
  ensure_geometry(dst, gid);
  scene::Geometry *g = dst.geometry(gid);
  const size_t n = payload.size() / (3 * sizeof(float));
  g->mesh->points.resize(n, Vertex{V{}});
  ByteReader r(payload);
  for (size_t i = 0; i < n; ++i) {
    V p = r.read_vec3("vertex.pos");
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
      throw std::runtime_error("wire_scene: non-finite vertex position");
    g->mesh->points[i].p = p;
  }
}

inline void decode_geometry_normals(scene::Scene &dst, uint32_t gid,
                                    std::span<const uint8_t> payload) {
  if (payload.size() % (3 * sizeof(float)) != 0)
    throw std::runtime_error("wire_scene: GeometryNormals size not divisible by 12");
  ensure_geometry(dst, gid);
  scene::Geometry *g = dst.geometry(gid);
  const size_t n = payload.size() / (3 * sizeof(float));
  if (g->mesh->points.size() != n)
    throw std::runtime_error("wire_scene: GeometryNormals count mismatch");
  ByteReader r(payload);
  for (size_t i = 0; i < n; ++i)
    g->mesh->points[i].n = r.read_vec3("vertex.norm");
}

inline void decode_geometry_uvs(scene::Scene &dst, uint32_t gid,
                                std::span<const uint8_t> payload) {
  if (payload.size() % (2 * sizeof(float)) != 0)
    throw std::runtime_error("wire_scene: GeometryUvs size not divisible by 8");
  ensure_geometry(dst, gid);
  scene::Geometry *g = dst.geometry(gid);
  const size_t n = payload.size() / (2 * sizeof(float));
  g->uvs.resize(n);
  ByteReader r(payload);
  for (size_t i = 0; i < n; ++i)
    g->uvs[i] = {r.read_pod<float>("uv.u"), r.read_pod<float>("uv.v")};
}

inline void decode_geometry_tangents(scene::Scene &dst, uint32_t gid,
                                     std::span<const uint8_t> payload) {
  if (payload.size() % (4 * sizeof(float)) != 0)
    throw std::runtime_error("wire_scene: GeometryTangents size not divisible by 16");
  ensure_geometry(dst, gid);
  scene::Geometry *g = dst.geometry(gid);
  const size_t n = payload.size() / (4 * sizeof(float));
  g->tangents.resize(n);
  ByteReader r(payload);
  for (size_t i = 0; i < n; ++i) {
    float x = r.read_pod<float>("tan.x");
    float y = r.read_pod<float>("tan.y");
    float z = r.read_pod<float>("tan.z");
    float w = r.read_pod<float>("tan.w");
    g->tangents[i] = {x, y, z, w};
  }
}

inline void decode_geometry_indices(scene::Scene &dst, uint32_t gid,
                                    std::span<const uint8_t> payload) {
  if (payload.size() % (3 * sizeof(uint32_t)) != 0)
    throw std::runtime_error("wire_scene: GeometryIndices size not divisible by 12");
  ensure_geometry(dst, gid);
  scene::Geometry *g = dst.geometry(gid);
  const size_t vcount = g->mesh->points.size();
  const size_t tri_count = payload.size() / (3 * sizeof(uint32_t));
  g->mesh->faces.clear();
  g->mesh->faces.reserve(tri_count);
  ByteReader r(payload);
  for (size_t i = 0; i < tri_count; ++i) {
    uint32_t a = r.read_pod<uint32_t>("idx.a");
    uint32_t b = r.read_pod<uint32_t>("idx.b");
    uint32_t c = r.read_pod<uint32_t>("idx.c");
    if (a >= vcount || b >= vcount || c >= vcount)
      throw std::runtime_error("wire_scene: triangle index out of bounds");
    g->mesh->faces.push_back(Face{static_cast<int>(a), static_cast<int>(b), static_cast<int>(c), Solid});
  }
  g->compute_local_bounds();
}

inline void decode_skeletons(scene::Scene &dst, ByteReader &r) {
  r.skip_tag("SKL1", "SkeletonBatch");
  uint32_t count = r.read_pod<uint32_t>("skeleton.count");
  check_count(count, "skeleton.count");
  for (uint32_t i = 0; i < count; ++i) {
    scene::Skeleton sk;
    sk.id = r.read_pod<uint32_t>("skeleton.id");
    sk.name = r.read_str("skeleton.name");
    uint32_t jcount = r.read_pod<uint32_t>("skeleton.joint_count");
    check_count(jcount, "skeleton.joint_count");
    sk.joints.resize(jcount);
    for (uint32_t j = 0; j < jcount; ++j) {
      sk.joints[j].name = r.read_str("joint.name");
      sk.joints[j].parent = r.read_pod<int32_t>("joint.parent");
      sk.joints[j].local_bind = r.read_mat4("joint.local_bind");
      sk.joints[j].inverse_bind = r.read_mat4("joint.inverse_bind");
    }
    dst.upsert_skeleton(std::move(sk));
  }
}

inline void decode_instances(scene::Scene &dst, ByteReader &r) {
  r.skip_tag("INS1", "InstanceBatch");
  uint32_t count = r.read_pod<uint32_t>("instance.count");
  check_count(count, "instance.count");
  dst.reserve_instances(dst.instances().size() + count);
  for (uint32_t i = 0; i < count; ++i) {
    scene::Instance inst;
    inst.id = r.read_pod<uint32_t>("instance.id");
    inst.geometry_id = r.read_pod<uint32_t>("instance.geometry_id");
    inst.material_id = r.read_pod<uint32_t>("instance.material_id");
    inst.skeleton_id = r.read_pod<uint32_t>("instance.skeleton_id");
    inst.ray_mask = r.read_pod<uint32_t>("instance.ray_mask");
    uint8_t vis = r.read_pod<uint8_t>("instance.visible");
    (void)r.read_bytes(3, "instance.pad");
    inst.visible = vis != 0;
    inst.name = r.read_str("instance.name");
    scene::Mat4 world = r.read_mat4("instance.transform");
    scene::Mat4 prev = r.read_mat4("instance.prev_transform");
    if (!is_finite_mat4(world) || !is_finite_mat4(prev))
      throw std::runtime_error("wire_scene: non-finite instance matrix");
    try {
      inst.set_transform(world, false);
    } catch (const std::invalid_argument &) {
      // Preserve degenerate zero-scale nodes without crashing the loader.
      inst.transform = world;
      inst.inverse_transform = scene::Mat4::identity();
      inst.normal_matrix = scene::Mat4::identity();
    }
    inst.prev_transform = prev;
    uint32_t mw_count = r.read_pod<uint32_t>("instance.morph_weight_count");
    check_count(mw_count, "instance.morph_weight_count");
    inst.morph_weights.resize(mw_count);
    for (uint32_t k = 0; k < mw_count; ++k)
      inst.morph_weights[k] = r.read_pod<float>("instance.morph_weight");
    dst.upsert_instance(std::move(inst));
  }
}

inline void decode_animations(scene::Scene &dst, ByteReader &r) {
  r.skip_tag("ANM1", "AnimationBatch");
  uint32_t count = r.read_pod<uint32_t>("animation.count");
  check_count(count, "animation.count");
  for (uint32_t i = 0; i < count; ++i) {
    scene::AnimationClip clip;
    clip.id = r.read_pod<uint32_t>("animation.id");
    clip.name = r.read_str("animation.name");
    clip.duration = r.read_pod<float>("animation.duration");
    uint8_t loop = r.read_pod<uint8_t>("animation.loop");
    (void)r.read_bytes(3, "animation.pad");
    clip.loop = loop != 0;
    uint32_t tcount = r.read_pod<uint32_t>("animation.transform_track_count");
    uint32_t mcount = r.read_pod<uint32_t>("animation.morph_track_count");
    check_count(tcount, "animation.transform_track_count");
    check_count(mcount, "animation.morph_track_count");
    clip.transform_tracks.resize(tcount);
    for (uint32_t t = 0; t < tcount; ++t) {
      auto &tr = clip.transform_tracks[t];
      tr.target_instance = r.read_pod<uint32_t>("track.target_instance");
      tr.target_joint = r.read_pod<uint32_t>("track.target_joint");
      uint8_t interp = r.read_pod<uint8_t>("track.interpolation");
      (void)r.read_bytes(3, "track.pad");
      tr.interpolation = static_cast<scene::Interpolation>(std::min<uint8_t>(interp, 2));
      uint32_t nt = r.read_pod<uint32_t>("track.nt");
      uint32_t nr = r.read_pod<uint32_t>("track.nr");
      uint32_t ns = r.read_pod<uint32_t>("track.ns");
      check_count(nt, "track.nt");
      check_count(nr, "track.nr");
      check_count(ns, "track.ns");
      tr.translations.resize(nt);
      for (uint32_t k = 0; k < nt; ++k) {
        tr.translations[k].time = r.read_pod<float>("kf.t");
        tr.translations[k].value = r.read_vec3("kf.v");
        tr.translations[k].in_tangent = r.read_vec3("kf.in");
        tr.translations[k].out_tangent = r.read_vec3("kf.out");
      }
      tr.rotations.resize(nr);
      for (uint32_t k = 0; k < nr; ++k) {
        tr.rotations[k].time = r.read_pod<float>("kf.t");
        tr.rotations[k].value = r.read_quat("kf.q");
        tr.rotations[k].in_tangent = r.read_quat("kf.qin");
        tr.rotations[k].out_tangent = r.read_quat("kf.qout");
      }
      tr.scales.resize(ns);
      for (uint32_t k = 0; k < ns; ++k) {
        tr.scales[k].time = r.read_pod<float>("kf.t");
        tr.scales[k].value = r.read_vec3("kf.s");
        tr.scales[k].in_tangent = r.read_vec3("kf.sin");
        tr.scales[k].out_tangent = r.read_vec3("kf.sout");
      }
    }
    clip.morph_tracks.resize(mcount);
    for (uint32_t m = 0; m < mcount; ++m) {
      auto &mt = clip.morph_tracks[m];
      mt.target_instance = r.read_pod<uint32_t>("mtrack.target_instance");
      mt.target_index = r.read_pod<uint32_t>("mtrack.target_index");
      uint8_t interp = r.read_pod<uint8_t>("mtrack.interpolation");
      (void)r.read_bytes(3, "mtrack.pad");
      mt.interpolation = static_cast<scene::Interpolation>(std::min<uint8_t>(interp, 2));
      uint32_t nk = r.read_pod<uint32_t>("mtrack.nk");
      check_count(nk, "mtrack.nk");
      mt.weights.resize(nk);
      for (uint32_t k = 0; k < nk; ++k) {
        mt.weights[k].time = r.read_pod<float>("mkf.t");
        mt.weights[k].value = r.read_pod<float>("mkf.v");
        mt.weights[k].in_tangent = r.read_pod<float>("mkf.in");
        mt.weights[k].out_tangent = r.read_pod<float>("mkf.out");
      }
    }
    dst.upsert_animation(std::move(clip));
  }
}

inline void decode_cameras(scene::Scene &dst, std::span<const uint8_t> payload) {
  ByteReader r(payload);
  r.skip_tag("CAM1", "CameraState");
  uint32_t count = r.read_pod<uint32_t>("camera.count");
  check_count(count, "camera.count");
  for (uint32_t i = 0; i < count; ++i) {
    scene::Camera c;
    c.id = r.read_pod<uint32_t>("camera.id");
    c.name = r.read_str("camera.name");
    c.eye = r.read_vec3("camera.eye");
    c.target = r.read_vec3("camera.target");
    c.up = r.read_vec3("camera.up");
    c.fov_deg = r.read_pod<float>("camera.fov_deg");
    c.focal_mm = r.read_pod<float>("camera.focal_mm");
    c.f_stop = r.read_pod<float>("camera.f_stop");
    c.focus_mm = r.read_pod<float>("camera.focus_mm");
    c.shutter_open = r.read_pod<float>("camera.shutter_open");
    c.shutter_close = r.read_pod<float>("camera.shutter_close");
    c.prev_eye = r.read_vec3("camera.prev_eye");
    c.prev_target = r.read_vec3("camera.prev_target");
    c.prev_up = r.read_vec3("camera.prev_up");
    dst.upsert_camera(std::move(c));
  }
}

inline void decode_lights(scene::Scene &dst, std::span<const uint8_t> payload) {
  ByteReader r(payload);
  r.skip_tag("LGT1", "LightBatch");
  uint32_t count = r.read_pod<uint32_t>("light.count");
  check_count(count, "light.count");
  for (uint32_t i = 0; i < count; ++i) {
    scene::Light lt;
    lt.id = r.read_pod<uint32_t>("light.id");
    uint8_t ltype = r.read_pod<uint8_t>("light.type");
    (void)r.read_bytes(3, "light.pad");
    lt.type = static_cast<scene::LightType>(std::min<uint8_t>(ltype, 4));
    lt.flags = r.read_pod<uint32_t>("light.flags");
    lt.environment_tex = r.read_pod<uint32_t>("light.environment_tex");
    lt.name = r.read_str("light.name");
    lt.position = r.read_vec3("light.position");
    lt.direction = r.read_vec3("light.direction");
    lt.up = r.read_vec3("light.up");
    lt.size = {r.read_pod<float>("light.size.x"), r.read_pod<float>("light.size.y")};
    lt.radiance = r.read_vec3("light.radiance");
    lt.rotation_rad = r.read_pod<float>("light.rotation_rad");
    lt.gain = r.read_pod<float>("light.gain");
    dst.upsert_light(std::move(lt));
  }
}

} // namespace detail

struct SceneStreamStats {
  size_t frames_read = 0;
  bool saw_hello = false;
  bool saw_sync = false;
};

// Decode a PRMW v1 / PWS1 binary stream into a prisma::scene::Scene.
// Validates frame headers, CRC-32, bounds, and cross-entity scene references.
inline SceneStreamStats read_scene_stream(std::istream &in, scene::Scene &scene) {
  SceneStreamStats stats{};
  scene::CameraId pending_active_cam = scene::kInvalidId;
  double pending_time = 0.0;
  Frame frame;

  while (read_frame(in, frame)) {
    ++stats.frames_read;
    const auto op = frame.opcode();
    const uint32_t rid = frame.header.resource_id;
    const uint32_t flags = frame.header.flags;
    const std::span<const uint8_t> payload(frame.payload);

    switch (op) {
    case Opcode::Hello:
      detail::decode_hello(scene, payload, pending_active_cam, pending_time, stats.saw_hello);
      break;
    case Opcode::TextureData:
      detail::decode_texture(scene, rid, flags, payload);
      break;
    case Opcode::MaterialBatch:
      detail::decode_materials(scene, payload);
      break;
    case Opcode::GeometryCurves:
      detail::decode_geometry_meta(scene, rid, payload);
      break;
    case Opcode::GeometryVertices:
      detail::decode_geometry_vertices(scene, rid, payload);
      break;
    case Opcode::GeometryNormals:
      detail::decode_geometry_normals(scene, rid, payload);
      break;
    case Opcode::GeometryUvs:
      detail::decode_geometry_uvs(scene, rid, payload);
      break;
    case Opcode::GeometryTangents:
      detail::decode_geometry_tangents(scene, rid, payload);
      break;
    case Opcode::GeometryIndices:
      detail::decode_geometry_indices(scene, rid, payload);
      break;
    case Opcode::InstanceBatch: {
      detail::ByteReader r(payload);
      if (r.match_tag("SKL1"))
        detail::decode_skeletons(scene, r);
      else if (r.match_tag("INS1"))
        detail::decode_instances(scene, r);
      else if (r.match_tag("ANM1"))
        detail::decode_animations(scene, r);
      else
        throw std::runtime_error("wire_scene: unknown InstanceBatch sub-tag");
      if (!r.eof())
        throw std::runtime_error("wire_scene: trailing bytes in InstanceBatch");
      break;
    }
    case Opcode::CameraState:
      detail::decode_cameras(scene, payload);
      break;
    case Opcode::LightBatch:
      detail::decode_lights(scene, payload);
      break;
    case Opcode::SceneSync: {
      (void)unpack_pod<SceneSyncPayload>(payload);
      stats.saw_sync = true;
      break;
    }
    default:
      throw std::runtime_error("wire_scene: unsupported opcode");
    }
  }

  if (!stats.saw_hello)
    throw std::runtime_error("wire_scene: missing PWS1 Hello frame");
  if (!stats.saw_sync)
    throw std::runtime_error("wire_scene: missing SceneSync terminator frame");

  if (pending_active_cam != scene::kInvalidId && scene.camera(pending_active_cam))
    scene.set_active_camera(pending_active_cam);

  std::string err;
  if (!scene.validate(&err))
    throw std::runtime_error("wire_scene: invalid scene graph: " + err);

  return stats;
}

} // namespace prisma::wire
