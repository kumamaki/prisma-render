// Prisma Engine v2 Phase A interactive instanced PBR rasterizer.
// Exact ABI counterpart: examples/compute/scene_abi.wgsl (ABI version 1).
// Supports OpenPBR base/metal/rough/clearcoat/sheen/emission + optional InstanceId picking MRT.

const PRISMA_ABI_VERSION: u32 = 1u;
const PI: f32 = 3.14159265359;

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
  meta_info: vec4u,       // offset 64: (id, type, flags, environment_tex) — ABI 'meta' (reserved WGSL keyword)
}

// 112 bytes (7 x 16)
struct GpuCamera {
  eye_fov: vec4f,          // offset 0:  (eye.xyz, fov_deg)
  target_focal: vec4f,     // offset 16: (target.xyz, focal_mm)
  up_fstop: vec4f,         // offset 32: (up.xyz, f_stop)
  prev_eye_focus: vec4f,   // offset 48: (prev_eye.xyz, focus_mm)
  prev_target_open: vec4f, // offset 64: (prev_target.xyz, shutter_open)
  prev_up_close: vec4f,    // offset 80: (prev_up.xyz, shutter_close)
  meta_info: vec4u,        // offset 96: (id, width, height, frame_index) — ABI 'meta' (reserved WGSL keyword)
}

// 64 bytes (4 x 16)
struct GpuFilmHeader {
  dims: vec4u,    // offset 0:  (width, height, start_spp, end_spp)
  config: vec4u,  // offset 16: (target_spp, aov_mask, min_adaptive_spp, flags)
  params: vec4f,  // offset 32: (exposure_ev, max_sample_luminance, adaptive_threshold, time_sec)
  runtime: vec4u, // offset 48: (seed, frame_index, sample_count_lo, sample_count_hi)
}

// scene_counts: x = instance_count, y = material_count, z = light_count, w = flags (bit 0 = pick, bit 1 = tonemap)
@group(0) @binding(0) var<uniform> camera: GpuCamera;
@group(0) @binding(1) var<uniform> film: GpuFilmHeader;
@group(0) @binding(2) var<uniform> scene_counts: vec4u;
@group(0) @binding(3) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(4) var<storage, read> materials: array<GpuMaterial>;
@group(0) @binding(5) var<storage, read> lights: array<GpuLight>;

struct VertexIn {
  @location(0) pos: vec3f,
  @location(1) normal: vec3f,
  @location(2) inst_slot: u32,
}

struct VertexOut {
  @builtin(position) clip_pos: vec4f,
  @location(0) world_pos: vec3f,
  @location(1) world_normal: vec3f,
  @location(2) @interpolate(flat) instance_id: u32,
  @location(3) @interpolate(flat) material_slot: u32,
}

struct FragOut {
  @location(0) color: vec4f,
  @location(1) pick_id: u32,
}

fn safe_unit(v: vec3f) -> vec3f {
  return v * (1.0 / max(sqrt(dot(v, v)), 1e-12));
}

fn project_world(world_pos: vec3f) -> vec4f {
  let eye = camera.eye_fov.xyz;
  let cam_target = camera.target_focal.xyz;
  let up_ref = safe_unit(camera.up_fstop.xyz);
  let fwd = safe_unit(cam_target - eye);
  let right = safe_unit(cross(fwd, up_ref));
  let up = cross(right, fwd);

  let rel = world_pos - eye;
  let vx = dot(rel, right);
  let vy = dot(rel, up);
  let vz = dot(rel, fwd); // positive forward

  let w = f32(max(camera.meta_info.y, 1u));
  let h = f32(max(camera.meta_info.z, 1u));
  let aspect = w / h;
  let eff_fov = select(
    camera.eye_fov.w,
    2.0 * atan(18.0 / max(camera.target_focal.w, 1e-4)) * (180.0 / PI),
    camera.target_focal.w > 0.0
  );
  let half_tan = tan(clamp(eff_fov, 5.0, 150.0) * (PI / 360.0));
  let f = 1.0 / max(half_tan, 1e-4);

  let near_z = 0.05;
  let far_z = 2000.0;
  let clip_x = (f / aspect) * vx;
  let clip_y = f * vy;
  let clip_z = (far_z / (far_z - near_z)) * (vz - near_z);
  return vec4f(clip_x, clip_y, clip_z, vz);
}

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
  var out: VertexOut;
  let max_inst = max(scene_counts.x, 1u);
  let slot = min(in.inst_slot, max_inst - 1u);
  let inst = instances[slot];
  if (inst.flags.x == 0u) {
    out.clip_pos = vec4f(2.0, 2.0, 2.0, 1.0);
    out.world_pos = vec3f(0.0);
    out.world_normal = vec3f(0.0, 1.0, 0.0);
    out.instance_id = 0u;
    out.material_slot = 0u;
    return out;
  }
  let wp = (inst.transform * vec4f(in.pos, 1.0)).xyz;
  let wn = safe_unit((inst.normal_matrix * vec4f(in.normal, 0.0)).xyz);
  out.clip_pos = project_world(wp);
  out.world_pos = wp;
  out.world_normal = wn;
  out.instance_id = inst.ids.x;
  out.material_slot = inst.ids.z;
  return out;
}

fn fresnel_schlick(cos_theta: f32, f0: vec3f) -> vec3f {
  let k = pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
  return f0 + (vec3f(1.0) - f0) * k;
}

fn d_ggx(ndh: f32, alpha: f32) -> f32 {
  let a2 = alpha * alpha;
  let denom = ndh * ndh * (a2 - 1.0) + 1.0;
  return a2 / max(PI * denom * denom, 1e-7);
}

fn g_smith_ggx(ndv: f32, ndl: f32, alpha: f32) -> f32 {
  let a2 = alpha * alpha;
  let gv = ndl * sqrt(ndv * ndv * (1.0 - a2) + a2);
  let gl = ndv * sqrt(ndl * ndl * (1.0 - a2) + a2);
  return 0.5 / max(gv + gl, 1e-6);
}

fn charlie_sheen(ndh: f32, rough: f32) -> f32 {
  let r = clamp(rough, 0.04, 1.0);
  let inv_r = 1.0 / r;
  let sin2 = max(1.0 - ndh * ndh, 0.0);
  return (2.0 + inv_r) * pow(sin2, inv_r * 0.5) / (2.0 * PI);
}

fn studio_env(dir: vec3f, rough: f32) -> vec3f {
  let d = safe_unit(dir);
  let horizon = smoothstep(-0.35, 0.65, d.y);
  let base_sky = mix(vec3f(0.035, 0.042, 0.058), vec3f(0.24, 0.27, 0.33), horizon);
  let softbox_a = pow(max(dot(d, safe_unit(vec3f(-0.55, 0.62, 0.56))), 0.0), mix(18.0, 2.0, rough));
  let softbox_b = pow(max(dot(d, safe_unit(vec3f(0.68, 0.35, -0.64))), 0.0), mix(14.0, 2.0, rough));
  return base_sky + vec3f(1.35, 1.28, 1.18) * softbox_a + vec3f(0.42, 0.55, 0.78) * softbox_b;
}

fn aces_tonemap(x: vec3f) -> vec3f {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

fn linear_to_srgb(c: vec3f) -> vec3f {
  let lo = c * 12.92;
  let hi = 1.055 * pow(max(c, vec3f(0.0)), vec3f(1.0 / 2.4)) - vec3f(0.055);
  return select(hi, lo, c < vec3f(0.0031308));
}

fn shade_openpbr(world_pos: vec3f, world_normal: vec3f, mat_slot: u32) -> vec3f {
  let mat_count = max(scene_counts.y, 1u);
  let mat = materials[min(mat_slot, mat_count - 1u)];
  let n = safe_unit(world_normal);
  let v = safe_unit(camera.eye_fov.xyz - world_pos);
  let ndv = max(dot(n, v), 1e-4);

  let base_color = mat.base_color_weight.rgb * mat.base_color_weight.w;
  let metal = clamp(mat.spec_params.x, 0.0, 1.0);
  let rough = clamp(mat.spec_params.y, 0.04, 1.0);
  let alpha = rough * rough;
  let ior = max(mat.spec_params.z, 1.01);
  let f0_dielectric = pow((ior - 1.0) / (ior + 1.0), 2.0);
  let f0 = mix(vec3f(f0_dielectric), base_color, metal);
  let diffuse_albedo = base_color * (1.0 - metal);

  let coat_w = clamp(mat.coat_color_weight.w, 0.0, 1.0);
  let coat_color = mat.coat_color_weight.rgb;
  let coat_rough = clamp(mat.coat_spec_params.x, 0.03, 1.0);
  let coat_ior = max(mat.coat_spec_params.y, 1.01);
  let coat_f0 = pow((coat_ior - 1.0) / (coat_ior + 1.0), 2.0);
  let coat_alpha = coat_rough * coat_rough;

  let sheen_w = clamp(mat.sheen_color_weight.w, 0.0, 1.0);
  let sheen_color = mat.sheen_color_weight.rgb;
  let sheen_rough = clamp(mat.sheen_thin_film.x, 0.05, 1.0);

  let emission = mat.emission_color_lum.rgb * mat.emission_color_lum.w;
  var radiance = emission;

  let light_count = scene_counts.z;
  for (var i = 0u; i < light_count; i++) {
    let lt = lights[i];
    let lt_type = lt.meta_info.y;
    var l_dir = vec3f(0.0, 1.0, 0.0);
    var attenuation = 1.0;

    if (lt_type == 3u) {
      // Directional light
      l_dir = safe_unit(-lt.direction_rot.xyz);
      attenuation = 1.0;
    } else {
      // Point / AreaRect / AreaDisc approximation
      let to_light = lt.position_gain.xyz - world_pos;
      let dist2 = max(dot(to_light, to_light), 0.25);
      l_dir = to_light * inverseSqrt(dist2);
      attenuation = 1.0 / dist2;
    }

    let ndl = max(dot(n, l_dir), 0.0);
    if (ndl <= 0.0) { continue; }
    let li = lt.radiance_size_y.rgb * lt.position_gain.w * attenuation;

    let h = safe_unit(v + l_dir);
    let ndh = max(dot(n, h), 0.0);
    let vdh = max(dot(v, h), 0.0);

    let f_base = fresnel_schlick(vdh, f0);
    let spec_base = d_ggx(ndh, alpha) * g_smith_ggx(ndv, ndl, alpha) * f_base;
    let diff_base = (vec3f(1.0) - f_base) * diffuse_albedo * (1.0 / PI);
    var brdf = diff_base + spec_base;

    if (sheen_w > 0.0) {
      let sheen_lobe = sheen_color * sheen_w * charlie_sheen(ndh, sheen_rough) * 0.25;
      brdf += sheen_lobe;
    }

    if (coat_w > 0.0) {
      let fc = fresnel_schlick(vdh, vec3f(coat_f0)) * coat_w;
      let spec_coat = d_ggx(ndh, coat_alpha) * g_smith_ggx(ndv, ndl, coat_alpha) * fc;
      brdf = brdf * (vec3f(1.0) - fc) * mix(vec3f(1.0), coat_color, coat_w * 0.35) + spec_coat;
    }

    radiance += brdf * li * ndl;
  }

  // Studio IBL ambient + specular approximation
  let refl = reflect(-v, n);
  let f_env = fresnel_schlick(ndv, f0);
  let env_diff = studio_env(n, 0.9) * diffuse_albedo * (vec3f(1.0) - f_env) * 0.32;
  let env_spec = studio_env(refl, rough) * f_env * (1.0 - rough * 0.45);
  var ibl = env_diff + env_spec;
  if (coat_w > 0.0) {
    let fc_env = fresnel_schlick(ndv, vec3f(coat_f0)) * coat_w;
    ibl = ibl * (vec3f(1.0) - fc_env) + studio_env(refl, coat_rough) * fc_env;
  }
  radiance += ibl;

  let exposure = exp2(film.params.x);
  var color = radiance * exposure;
  if ((scene_counts.w & 2u) != 0u) {
    color = linear_to_srgb(aces_tonemap(color));
  }
  return color;
}

@fragment
fn fs_main(in: VertexOut) -> FragOut {
  var out: FragOut;
  let col = shade_openpbr(in.world_pos, in.world_normal, in.material_slot);
  out.color = vec4f(col, 1.0);
  out.pick_id = in.instance_id;
  return out;
}

@fragment
fn fs_main_color(in: VertexOut) -> @location(0) vec4f {
  let col = shade_openpbr(in.world_pos, in.world_normal, in.material_slot);
  return vec4f(col, 1.0);
}
