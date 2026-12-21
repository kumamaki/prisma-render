#pragma once
#include "scene_ir.hpp"
#include <bit>
#include <cstddef>
#include <cstdint>
#include <type_traits>

// Shared 16-byte aligned std430 / WGSL binary ABI.
// Counterpart shader definitions: examples/compute/scene_abi.wgsl.
namespace prisma::abi {

static_assert(std::endian::native == std::endian::little && sizeof(float) == 4,
              "Prisma GPU ABI requires little-endian IEEE 754 float32");

inline constexpr uint32_t kAbiMagic = 0x41425250u; // "PRBA" little-endian
inline constexpr uint32_t kAbiVersion = 1u;

// 288 bytes (18 x 16)
struct alignas(16) GpuInstance {
  float transform[16];      // offset 0:   column-major local -> world (mat4x4f)
  float inv_transform[16];  // offset 64:  column-major world -> local (mat4x4f)
  float normal_matrix[16];  // offset 128: column-major normal matrix (mat4x4f)
  float prev_transform[16]; // offset 192: previous frame local -> world (mat4x4f)
  uint32_t ids[4];          // offset 256: {instance_id, geometry_id, material_id, ray_mask}
  uint32_t flags[4];        // offset 272: {visible, skeleton_id, blas_index, reserved}
};

// 208 bytes (13 x 16)
struct alignas(16) GpuMaterial {
  float base_color_weight[4];  // offset 0:   {base_color.rgb, base_weight}
  float spec_params[4];        // offset 16:  {metalness, specular_roughness, specular_ior, specular_anisotropy}
  float coat_color_weight[4];  // offset 32:  {coat_color.rgb, coat_weight}
  float coat_spec_params[4];   // offset 48:  {coat_roughness, coat_ior, specular_rotation, opacity}
  float sheen_color_weight[4]; // offset 64:  {sheen_color.rgb, sheen_weight}
  float sheen_thin_film[4];    // offset 80:  {sheen_roughness, thin_film_weight, thin_film_thickness_nm, thin_film_ior}
  float trans_color_weight[4]; // offset 96:  {transmission_color.rgb, transmission_weight}
  float trans_sss_params[4];   // offset 112: {transmission_depth, subsurface_weight, subsurface_radius, legacy_grain}
  float sss_color_disp[4];     // offset 128: {subsurface_color.rgb, displacement_scale}
  float emission_color_lum[4]; // offset 144: {emission_color.rgb, emission_luminance}
  uint32_t tex_ids_0[4];       // offset 160: {base_color_tex, roughness_tex, normal_tex, height_tex}
  uint32_t tex_ids_1[4];       // offset 176: {metallic_tex, emission_tex, opacity_tex, bit_cast<u32>(transmission_priority)}
  float surface_scales[4];     // offset 192: {normal_scale, reserved, reserved, reserved}
};

// 80 bytes (5 x 16)
struct alignas(16) GpuLight {
  float position_gain[4];   // offset 0:  {position.xyz, gain}
  float direction_rot[4];   // offset 16: {direction.xyz, rotation_rad}
  float up_size_x[4];       // offset 32: {up.xyz, size.x}
  float radiance_size_y[4]; // offset 48: {radiance.xyz, size.y}
  uint32_t meta[4];         // offset 64: {id, type, flags, environment_tex}
};

// 112 bytes (7 x 16)
struct alignas(16) GpuCamera {
  float eye_fov[4];          // offset 0:  {eye.xyz, fov_deg}
  float target_focal[4];     // offset 16: {target.xyz, focal_mm}
  float up_fstop[4];         // offset 32: {up.xyz, f_stop}
  float prev_eye_focus[4];   // offset 48: {prev_eye.xyz, focus_mm}
  float prev_target_open[4]; // offset 64: {prev_target.xyz, shutter_open}
  float prev_up_close[4];    // offset 80: {prev_up.xyz, shutter_close}
  uint32_t meta[4];          // offset 96: {id, width, height, frame_index}
};

// 64 bytes (4 x 16)
struct alignas(16) GpuFilmHeader {
  uint32_t dims[4];    // offset 0:  {width, height, start_spp, end_spp}
  uint32_t config[4];  // offset 16: {target_spp, aov_mask, min_adaptive_spp, flags (bit 0 = denoise)}
  float params[4];     // offset 32: {exposure_ev, max_sample_luminance, adaptive_threshold, time_sec}
  uint32_t runtime[4]; // offset 48: {seed, frame_index, sample_count_lo, sample_count_hi}
};

// 64 bytes (4 x 16) — describes either a BLAS (level = 0) or TLAS (level = 1).
struct alignas(16) GpuBvhHeader {
  float bounds_min_pad[4]; // offset 0:  {bounds_min.xyz, 0}
  float bounds_max_pad[4]; // offset 16: {bounds_max.xyz, 0}
  uint32_t counts[4];      // offset 32: {node_offset, node_count, prim_offset, prim_count}
  uint32_t meta[4];        // offset 48: {level, geometry_or_scene_id, version_lo, version_hi}
};

// 32 bytes (2 x 16) — matches Node in examples/compute/common.wgsl.
struct alignas(16) GpuBvhNode {
  float lo[3];
  uint32_t first;
  float hi[3];
  uint32_t count;
};

// Compile-time ABI contract guarantees.
#define PRISMA_ABI_CHECK(Type, Size)                                                               \
  static_assert(std::is_standard_layout_v<Type>, #Type " must be standard layout");                \
  static_assert(std::is_trivially_copyable_v<Type>, #Type " must be trivially copyable");          \
  static_assert(sizeof(Type) == (Size), #Type " size mismatch");                                   \
  static_assert(sizeof(Type) % 16 == 0, #Type " size must be multiple of 16");                     \
  static_assert(alignof(Type) == 16, #Type " must be 16-byte aligned")

PRISMA_ABI_CHECK(GpuInstance, 288);
PRISMA_ABI_CHECK(GpuMaterial, 208);
PRISMA_ABI_CHECK(GpuLight, 80);
PRISMA_ABI_CHECK(GpuCamera, 112);
PRISMA_ABI_CHECK(GpuFilmHeader, 64);
PRISMA_ABI_CHECK(GpuBvhHeader, 64);
PRISMA_ABI_CHECK(GpuBvhNode, 32);

#undef PRISMA_ABI_CHECK

static_assert(offsetof(GpuInstance, transform) == 0);
static_assert(offsetof(GpuInstance, inv_transform) == 64);
static_assert(offsetof(GpuInstance, normal_matrix) == 128);
static_assert(offsetof(GpuInstance, prev_transform) == 192);
static_assert(offsetof(GpuInstance, ids) == 256);
static_assert(offsetof(GpuInstance, flags) == 272);

static_assert(offsetof(GpuMaterial, base_color_weight) == 0);
static_assert(offsetof(GpuMaterial, spec_params) == 16);
static_assert(offsetof(GpuMaterial, coat_color_weight) == 32);
static_assert(offsetof(GpuMaterial, coat_spec_params) == 48);
static_assert(offsetof(GpuMaterial, sheen_color_weight) == 64);
static_assert(offsetof(GpuMaterial, sheen_thin_film) == 80);
static_assert(offsetof(GpuMaterial, trans_color_weight) == 96);
static_assert(offsetof(GpuMaterial, trans_sss_params) == 112);
static_assert(offsetof(GpuMaterial, sss_color_disp) == 128);
static_assert(offsetof(GpuMaterial, emission_color_lum) == 144);
static_assert(offsetof(GpuMaterial, tex_ids_0) == 160);
static_assert(offsetof(GpuMaterial, tex_ids_1) == 176);
static_assert(offsetof(GpuMaterial, surface_scales) == 192);

static_assert(offsetof(GpuLight, position_gain) == 0);
static_assert(offsetof(GpuLight, direction_rot) == 16);
static_assert(offsetof(GpuLight, up_size_x) == 32);
static_assert(offsetof(GpuLight, radiance_size_y) == 48);
static_assert(offsetof(GpuLight, meta) == 64);

static_assert(offsetof(GpuCamera, eye_fov) == 0);
static_assert(offsetof(GpuCamera, target_focal) == 16);
static_assert(offsetof(GpuCamera, up_fstop) == 32);
static_assert(offsetof(GpuCamera, prev_eye_focus) == 48);
static_assert(offsetof(GpuCamera, prev_target_open) == 64);
static_assert(offsetof(GpuCamera, prev_up_close) == 80);
static_assert(offsetof(GpuCamera, meta) == 96);

static_assert(offsetof(GpuFilmHeader, dims) == 0);
static_assert(offsetof(GpuFilmHeader, config) == 16);
static_assert(offsetof(GpuFilmHeader, params) == 32);
static_assert(offsetof(GpuFilmHeader, runtime) == 48);

static_assert(offsetof(GpuBvhHeader, bounds_min_pad) == 0);
static_assert(offsetof(GpuBvhHeader, bounds_max_pad) == 16);
static_assert(offsetof(GpuBvhHeader, counts) == 32);
static_assert(offsetof(GpuBvhHeader, meta) == 48);

static_assert(offsetof(GpuBvhNode, lo) == 0);
static_assert(offsetof(GpuBvhNode, first) == 12);
static_assert(offsetof(GpuBvhNode, hi) == 16);
static_assert(offsetof(GpuBvhNode, count) == 28);

// ---------- Packing helpers ----------

inline GpuInstance pack_instance(const scene::Instance &inst, uint32_t blas_index = 0) {
  GpuInstance out{};
  for (int i = 0; i < 16; ++i) {
    out.transform[i] = inst.transform.m[i];
    out.inv_transform[i] = inst.inverse_transform.m[i];
    out.normal_matrix[i] = inst.normal_matrix.m[i];
    out.prev_transform[i] = inst.prev_transform.m[i];
  }
  out.ids[0] = inst.id;
  out.ids[1] = inst.geometry_id;
  out.ids[2] = inst.material_id;
  out.ids[3] = inst.ray_mask;
  out.flags[0] = inst.visible ? 1u : 0u;
  out.flags[1] = inst.skeleton_id;
  out.flags[2] = blas_index;
  out.flags[3] = 0u;
  return out;
}

inline GpuMaterial pack_material(const scene::Material &m) {
  GpuMaterial out{};
  out.base_color_weight[0] = m.base_color.x;
  out.base_color_weight[1] = m.base_color.y;
  out.base_color_weight[2] = m.base_color.z;
  out.base_color_weight[3] = m.base_weight;

  out.spec_params[0] = m.metalness;
  out.spec_params[1] = m.specular_roughness;
  out.spec_params[2] = m.specular_ior;
  out.spec_params[3] = m.specular_anisotropy;

  out.coat_color_weight[0] = m.coat_color.x;
  out.coat_color_weight[1] = m.coat_color.y;
  out.coat_color_weight[2] = m.coat_color.z;
  out.coat_color_weight[3] = m.coat_weight;

  out.coat_spec_params[0] = m.coat_roughness;
  out.coat_spec_params[1] = m.coat_ior;
  out.coat_spec_params[2] = m.specular_rotation;
  out.coat_spec_params[3] = m.opacity;

  out.sheen_color_weight[0] = m.sheen_color.x;
  out.sheen_color_weight[1] = m.sheen_color.y;
  out.sheen_color_weight[2] = m.sheen_color.z;
  out.sheen_color_weight[3] = m.sheen_weight;

  out.sheen_thin_film[0] = m.sheen_roughness;
  out.sheen_thin_film[1] = m.thin_film_weight;
  out.sheen_thin_film[2] = m.thin_film_thickness_nm;
  out.sheen_thin_film[3] = m.thin_film_ior;

  out.trans_color_weight[0] = m.transmission_color.x;
  out.trans_color_weight[1] = m.transmission_color.y;
  out.trans_color_weight[2] = m.transmission_color.z;
  out.trans_color_weight[3] = m.transmission_weight;

  out.trans_sss_params[0] = m.transmission_depth;
  out.trans_sss_params[1] = m.subsurface_weight;
  out.trans_sss_params[2] = m.subsurface_radius;
  out.trans_sss_params[3] = m.legacy_grain;

  out.sss_color_disp[0] = m.subsurface_color.x;
  out.sss_color_disp[1] = m.subsurface_color.y;
  out.sss_color_disp[2] = m.subsurface_color.z;
  out.sss_color_disp[3] = m.displacement_scale;

  out.emission_color_lum[0] = m.emission_color.x;
  out.emission_color_lum[1] = m.emission_color.y;
  out.emission_color_lum[2] = m.emission_color.z;
  out.emission_color_lum[3] = m.emission_luminance;

  out.tex_ids_0[0] = m.base_color_tex;
  out.tex_ids_0[1] = m.roughness_tex;
  out.tex_ids_0[2] = m.normal_tex;
  out.tex_ids_0[3] = m.height_tex;

  out.tex_ids_1[0] = m.metallic_tex;
  out.tex_ids_1[1] = m.emission_tex;
  out.tex_ids_1[2] = m.opacity_tex;
  out.tex_ids_1[3] = std::bit_cast<uint32_t>(m.transmission_priority);

  out.surface_scales[0] = m.normal_scale;
  out.surface_scales[1] = 0.f;
  out.surface_scales[2] = 0.f;
  out.surface_scales[3] = 0.f;
  return out;
}

inline GpuLight pack_light(const scene::Light &l) {
  GpuLight out{};
  out.position_gain[0] = l.position.x;
  out.position_gain[1] = l.position.y;
  out.position_gain[2] = l.position.z;
  out.position_gain[3] = l.gain;

  out.direction_rot[0] = l.direction.x;
  out.direction_rot[1] = l.direction.y;
  out.direction_rot[2] = l.direction.z;
  out.direction_rot[3] = l.rotation_rad;

  out.up_size_x[0] = l.up.x;
  out.up_size_x[1] = l.up.y;
  out.up_size_x[2] = l.up.z;
  out.up_size_x[3] = l.size.x;

  out.radiance_size_y[0] = l.radiance.x;
  out.radiance_size_y[1] = l.radiance.y;
  out.radiance_size_y[2] = l.radiance.z;
  out.radiance_size_y[3] = l.size.y;

  out.meta[0] = l.id;
  out.meta[1] = static_cast<uint32_t>(l.type);
  out.meta[2] = l.flags;
  out.meta[3] = l.environment_tex;
  return out;
}

inline GpuCamera pack_camera(const scene::Camera &c, uint32_t width, uint32_t height,
                             uint32_t frame_index = 0) {
  GpuCamera out{};
  out.eye_fov[0] = c.eye.x;
  out.eye_fov[1] = c.eye.y;
  out.eye_fov[2] = c.eye.z;
  out.eye_fov[3] = c.fov_deg;

  out.target_focal[0] = c.target.x;
  out.target_focal[1] = c.target.y;
  out.target_focal[2] = c.target.z;
  out.target_focal[3] = c.focal_mm;

  out.up_fstop[0] = c.up.x;
  out.up_fstop[1] = c.up.y;
  out.up_fstop[2] = c.up.z;
  out.up_fstop[3] = c.f_stop;

  out.prev_eye_focus[0] = c.prev_eye.x;
  out.prev_eye_focus[1] = c.prev_eye.y;
  out.prev_eye_focus[2] = c.prev_eye.z;
  out.prev_eye_focus[3] = c.focus_mm;

  out.prev_target_open[0] = c.prev_target.x;
  out.prev_target_open[1] = c.prev_target.y;
  out.prev_target_open[2] = c.prev_target.z;
  out.prev_target_open[3] = c.shutter_open;

  out.prev_up_close[0] = c.prev_up.x;
  out.prev_up_close[1] = c.prev_up.y;
  out.prev_up_close[2] = c.prev_up.z;
  out.prev_up_close[3] = c.shutter_close;

  out.meta[0] = c.id;
  out.meta[1] = width;
  out.meta[2] = height;
  out.meta[3] = frame_index;
  return out;
}

inline GpuFilmHeader pack_film_header(const aov::FilmConfig &cfg, uint32_t start_spp,
                                      uint32_t end_spp, uint32_t seed = 0, uint32_t frame_index = 0,
                                      float time_sec = 0.f, uint64_t sample_count_total = 0) {
  GpuFilmHeader out{};
  out.dims[0] = cfg.width;
  out.dims[1] = cfg.height;
  out.dims[2] = start_spp;
  out.dims[3] = end_spp;

  out.config[0] = cfg.target_spp;
  out.config[1] = cfg.aovs;
  out.config[2] = cfg.min_adaptive_spp;
  out.config[3] = cfg.denoise ? 1u : 0u;

  out.params[0] = cfg.exposure_ev;
  out.params[1] = cfg.max_sample_luminance;
  out.params[2] = cfg.adaptive_threshold;
  out.params[3] = time_sec;

  out.runtime[0] = seed;
  out.runtime[1] = frame_index;
  out.runtime[2] = static_cast<uint32_t>(sample_count_total & 0xFFFFFFFFull);
  out.runtime[3] = static_cast<uint32_t>(sample_count_total >> 32);
  return out;
}

inline GpuBvhHeader pack_bvh_header(const Box &bounds, uint32_t level, uint32_t id,
                                    uint32_t node_offset, uint32_t node_count, uint32_t prim_offset,
                                    uint32_t prim_count, uint64_t version = 1) {
  GpuBvhHeader out{};
  out.bounds_min_pad[0] = bounds.lo.x;
  out.bounds_min_pad[1] = bounds.lo.y;
  out.bounds_min_pad[2] = bounds.lo.z;
  out.bounds_min_pad[3] = 0.f;

  out.bounds_max_pad[0] = bounds.hi.x;
  out.bounds_max_pad[1] = bounds.hi.y;
  out.bounds_max_pad[2] = bounds.hi.z;
  out.bounds_max_pad[3] = 0.f;

  out.counts[0] = node_offset;
  out.counts[1] = node_count;
  out.counts[2] = prim_offset;
  out.counts[3] = prim_count;

  out.meta[0] = level; // 0 = BLAS, 1 = TLAS
  out.meta[1] = id;
  out.meta[2] = static_cast<uint32_t>(version & 0xFFFFFFFFull);
  out.meta[3] = static_cast<uint32_t>(version >> 32);
  return out;
}

} // namespace prisma::abi
