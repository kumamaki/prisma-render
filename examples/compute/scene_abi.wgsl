// Prisma Engine v2 shared GPU binary ABI (WGSL reference).
// CPU counterpart: include/prisma/gpu_abi.hpp (ABI version 1).
// All structs use strictly 16-byte vec4/mat4x4 rows to guarantee identical
// byte layout between C++20 std430 and WGSL storage/uniform buffers.

const PRISMA_ABI_VERSION: u32 = 1u;
const PRISMA_INVALID_ID: u32 = 0u;

const PRISMA_AOV_BEAUTY: u32 = 1u << 0u;
const PRISMA_AOV_ALBEDO: u32 = 1u << 1u;
const PRISMA_AOV_SHADING_NORMAL: u32 = 1u << 2u;
const PRISMA_AOV_GEO_NORMAL: u32 = 1u << 3u;
const PRISMA_AOV_DEPTH: u32 = 1u << 4u;
const PRISMA_AOV_MOTION_VECTOR: u32 = 1u << 5u;
const PRISMA_AOV_INSTANCE_ID: u32 = 1u << 6u;
const PRISMA_AOV_SAMPLE_COUNT: u32 = 1u << 7u;
const PRISMA_AOV_VARIANCE: u32 = 1u << 8u;

// 288 bytes (18 x 16)
struct GpuInstance {
  transform: mat4x4f,      // offset 0
  inv_transform: mat4x4f,  // offset 64
  normal_matrix: mat4x4f,  // offset 128
  prev_transform: mat4x4f, // offset 192
  ids: vec4u,              // offset 256: (instance_id, geometry_id, material_id, ray_mask)
  flags: vec4u,            // offset 272: (visible, skeleton_id, blas_index, reserved)
}

// 208 bytes (13 x 16)
struct GpuMaterial {
  base_color_weight: vec4f,  // offset 0:   (base_color.rgb, base_weight)
  spec_params: vec4f,        // offset 16:  (metalness, specular_roughness, specular_ior, specular_anisotropy)
  coat_color_weight: vec4f,  // offset 32:  (coat_color.rgb, coat_weight)
  coat_spec_params: vec4f,   // offset 48:  (coat_roughness, coat_ior, specular_rotation, opacity)
  sheen_color_weight: vec4f, // offset 64:  (sheen_color.rgb, sheen_weight)
  sheen_thin_film: vec4f,    // offset 80:  (sheen_roughness, thin_film_weight, thin_film_thickness_nm, thin_film_ior)
  trans_color_weight: vec4f, // offset 96:  (transmission_color.rgb, transmission_weight)
  trans_sss_params: vec4f,   // offset 112: (transmission_depth, subsurface_weight, subsurface_radius, legacy_grain)
  sss_color_disp: vec4f,     // offset 128: (subsurface_color.rgb, displacement_scale)
  emission_color_lum: vec4f, // offset 144: (emission_color.rgb, emission_luminance)
  tex_ids_0: vec4u,          // offset 160: (base_color_tex, roughness_tex, normal_tex, height_tex)
  tex_ids_1: vec4u,          // offset 176: (metallic_tex, emission_tex, opacity_tex, bitcast<u32>(transmission_priority))
  surface_scales: vec4f,     // offset 192: (normal_scale, reserved, reserved, reserved)
}

// 80 bytes (5 x 16)
struct GpuLight {
  position_gain: vec4f,   // offset 0:  (position.xyz, gain)
  direction_rot: vec4f,   // offset 16: (direction.xyz, rotation_rad)
  up_size_x: vec4f,       // offset 32: (up.xyz, size.x)
  radiance_size_y: vec4f, // offset 48: (radiance.xyz, size.y)
  meta: vec4u,            // offset 64: (id, type, flags, environment_tex)
}

// 112 bytes (7 x 16)
struct GpuCamera {
  eye_fov: vec4f,          // offset 0:  (eye.xyz, fov_deg)
  target_focal: vec4f,     // offset 16: (target.xyz, focal_mm)
  up_fstop: vec4f,         // offset 32: (up.xyz, f_stop)
  prev_eye_focus: vec4f,   // offset 48: (prev_eye.xyz, focus_mm)
  prev_target_open: vec4f, // offset 64: (prev_target.xyz, shutter_open)
  prev_up_close: vec4f,    // offset 80: (prev_up.xyz, shutter_close)
  meta: vec4u,             // offset 96: (id, width, height, frame_index)
}

// 64 bytes (4 x 16)
struct GpuFilmHeader {
  dims: vec4u,    // offset 0:  (width, height, start_spp, end_spp)
  config: vec4u,  // offset 16: (target_spp, aov_mask, min_adaptive_spp, flags)
  params: vec4f,  // offset 32: (exposure_ev, max_sample_luminance, adaptive_threshold, time_sec)
  runtime: vec4u, // offset 48: (seed, frame_index, sample_count_lo, sample_count_hi)
}

// 64 bytes (4 x 16) — describes a BLAS (meta.x == 0) or TLAS (meta.x == 1).
struct GpuBvhHeader {
  bounds_min_pad: vec4f, // offset 0:  (bounds_min.xyz, 0)
  bounds_max_pad: vec4f, // offset 16: (bounds_max.xyz, 0)
  counts: vec4u,         // offset 32: (node_offset, node_count, prim_offset, prim_count)
  meta: vec4u,           // offset 48: (level, geometry_or_scene_id, version_lo, version_hi)
}

// 32 bytes (2 x 16) — matches Node in examples/compute/common.wgsl.
struct GpuBvhNode {
  lo: vec3f,
  first: u32,
  hi: vec3f,
  count: u32,
}
