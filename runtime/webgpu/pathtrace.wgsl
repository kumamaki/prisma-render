// Prisma Engine v2 Phase B progressive TLAS/BLAS path tracer.
// Exact ABI counterpart: examples/compute/scene_abi.wgsl (ABI version 1).
// Guarantees <= 8 storage buffers per stage (WebGPU core limit compatible).
// Separates linear progressive accumulation (trace_main) from display tone mapping (tonemap_main).

const PRISMA_ABI_VERSION: u32 = 1u;
const PI: f32 = 3.14159265359;
const MISS: u32 = 0xffffffffu;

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

// 64 bytes (4 x 16)
struct GpuBvhHeader {
  bounds_min_pad: vec4f, // offset 0:  (bounds_min.xyz, 0)
  bounds_max_pad: vec4f, // offset 16: (bounds_max.xyz, 0)
  counts: vec4u,         // offset 32: (node_offset, node_count, prim_offset, prim_count)
  meta_info: vec4u,      // offset 48: (level, geometry_or_scene_id, version_lo, version_hi) — ABI 'meta' (reserved WGSL keyword)
}

// 32 bytes (2 x 16)
struct GpuBvhNode {
  lo: vec3f,
  first: u32,
  hi: vec3f,
  count: u32,
}

// 96 bytes (6 x 16)
struct GpuTriangle {
  a: vec4f,
  b: vec4f,
  c: vec4f,
  na: vec4f,
  nb: vec4f,
  nc: vec4f,
}

struct Hit {
  t: f32,
  u: f32,
  v: f32,
  inst_slot: u32,
  tri_id: u32,
}

// Uniforms (3)
@group(0) @binding(0) var<uniform> camera: GpuCamera;
@group(0) @binding(1) var<uniform> film: GpuFilmHeader;
@group(0) @binding(2) var<uniform> scene_counts: vec4u; // (inst_count, mat_count, light_count, max_bounces)

// Storage buffers used by trace_main (8 total — within WebGPU core spec minimum).
@group(0) @binding(3) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(4) var<storage, read> materials: array<GpuMaterial>;
@group(0) @binding(5) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(6) var<storage, read> bvh_nodes: array<GpuBvhNode>; // TLAS at [0..tlas_end), then BLAS nodes
@group(0) @binding(7) var<storage, read> blas_headers: array<GpuBvhHeader>;
@group(0) @binding(8) var<storage, read> triangles: array<GpuTriangle>;
@group(0) @binding(9) var<storage, read_write> accum: array<vec4f>; // rgb = linear sum, a = sample count
@group(0) @binding(10) var<storage, read_write> pick_ids: array<u32>;

// Storage buffer used only by tonemap_main (does not count against trace_main).
@group(0) @binding(11) var<storage, read_write> display_rgba: array<u32>;

fn safe_unit(v: vec3f) -> vec3f {
  return v * (1.0 / max(sqrt(dot(v, v)), 1e-12));
}

fn hash32(value: u32) -> u32 {
  var h = (value ^ (value >> 16u)) * 0x7feb352du;
  h = (h ^ (h >> 15u)) * 0x846ca68bu;
  return h ^ (h >> 16u);
}

fn rng_float(state: ptr<function, u32>) -> f32 {
  *state = hash32(*state + 0x9e3779b9u);
  return f32(*state >> 8u) / 16777216.0;
}

fn slab_hit(lo_b: vec3f, hi_b: vec3f, o: vec3f, inv_d: vec3f, t_max: f32) -> bool {
  let x = (lo_b - o) * inv_d;
  let y = (hi_b - o) * inv_d;
  let mn = min(x, y);
  let mx = max(x, y);
  let enter = max(max(mn.x, mn.y), max(mn.z, 0.0));
  let exit_t = min(min(mx.x, mx.y), min(mx.z, t_max));
  return enter <= exit_t && enter < t_max;
}

fn trace_blas(blas_idx: u32, lo_o: vec3f, lo_d: vec3f, t_max: f32, any_hit: bool) -> vec4f {
  // Returns (t, u, v, bitcast<f32>(tri_id)); tri_id == MISS on miss.
  let hdr = blas_headers[blas_idx];
  let start = hdr.counts.x;
  let end = start + hdr.counts.y;
  let inv_d = select(vec3f(-1.0), vec3f(1.0), lo_d >= vec3f(0.0)) / max(abs(lo_d), vec3f(1e-18));
  var best_t = t_max;
  var best_u = 0.0;
  var best_v = 0.0;
  var best_tri = MISS;

  var i = start;
  while (i < end) {
    let node = bvh_nodes[i];
    if (!slab_hit(node.lo, node.hi, lo_o, inv_d, best_t)) {
      i = select(i + 1u, node.first, node.count == 0u);
      continue;
    }
    i = i + 1u;
    if (node.count > 0u) {
      let tri_end = node.first + node.count;
      for (var j = node.first; j < tri_end; j = j + 1u) {
        let tri = triangles[j];
        let ab = tri.b.xyz - tri.a.xyz;
        let ac = tri.c.xyz - tri.a.xyz;
        let p = cross(lo_d, ac);
        let det = dot(ab, p);
        if (abs(det) < 1e-14) { continue; }
        let inv_det = 1.0 / det;
        let s = lo_o - tri.a.xyz;
        let u = dot(s, p) * inv_det;
        if (u < 0.0 || u > 1.0) { continue; }
        let q = cross(s, ab);
        let v = dot(lo_d, q) * inv_det;
        if (v < 0.0 || u + v > 1.0) { continue; }
        let t = dot(ac, q) * inv_det;
        if (t > 1e-4 && t < best_t) {
          best_t = t;
          best_u = u;
          best_v = v;
          best_tri = j;
          if (any_hit) {
            return vec4f(best_t, best_u, best_v, bitcast<f32>(best_tri));
          }
        }
      }
    }
  }
  return vec4f(best_t, best_u, best_v, bitcast<f32>(best_tri));
}

fn trace_scene(o: vec3f, d: vec3f, t_max: f32, any_hit: bool) -> Hit {
  var hit = Hit(t_max, 0.0, 0.0, MISS, MISS);
  if (scene_counts.x == 0u || arrayLength(&bvh_nodes) == 0u) {
    return hit;
  }
  let root = bvh_nodes[0u];
  let tlas_end = select(1u, root.first, root.count == 0u);
  let inv_d = select(vec3f(-1.0), vec3f(1.0), d >= vec3f(0.0)) / max(abs(d), vec3f(1e-18));

  var i = 0u;
  while (i < tlas_end) {
    let node = bvh_nodes[i];
    if (!slab_hit(node.lo, node.hi, o, inv_d, hit.t)) {
      i = select(i + 1u, node.first, node.count == 0u);
      continue;
    }
    i = i + 1u;
    if (node.count > 0u) {
      let leaf_end = node.first + node.count;
      for (var k = node.first; k < leaf_end; k = k + 1u) {
        if (k >= scene_counts.x) { continue; }
        let inst = instances[k];
        if (inst.flags.x == 0u) { continue; }
        let lo_o = (inst.inv_transform * vec4f(o, 1.0)).xyz;
        let lo_d = (inst.inv_transform * vec4f(d, 0.0)).xyz;
        let bh = trace_blas(inst.flags.z, lo_o, lo_d, hit.t, any_hit);
        let tri_id = bitcast<u32>(bh.w);
        if (tri_id != MISS && bh.x < hit.t) {
          hit = Hit(bh.x, bh.y, bh.z, k, tri_id);
          if (any_hit) { return hit; }
        }
      }
    }
  }
  return hit;
}

fn environment(d: vec3f) -> vec3f {
  let dir = safe_unit(d);
  let t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
  var sky = mix(vec3f(0.03, 0.036, 0.052), vec3f(0.28, 0.34, 0.44), t);
  let sun_dir = safe_unit(vec3f(-0.55, 0.65, 0.52));
  sky += vec3f(1.8, 1.65, 1.45) * pow(max(dot(dir, sun_dir), 0.0), 18.0);
  return sky;
}

fn make_basis(n: vec3f) -> mat3x3f {
  let ref_v = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(n.y) > 0.99);
  let t = safe_unit(cross(ref_v, n));
  let b = cross(n, t);
  return mat3x3f(t, b, n);
}

fn sample_cosine_hemisphere(n: vec3f, u1: f32, u2: f32) -> vec3f {
  let r = sqrt(u1);
  let phi = 2.0 * PI * u2;
  let local = vec3f(r * cos(phi), r * sin(phi), sqrt(max(1.0 - u1, 0.0)));
  return safe_unit(make_basis(n) * local);
}

fn sample_ggx_half(n: vec3f, alpha: f32, u1: f32, u2: f32) -> vec3f {
  let a2 = alpha * alpha;
  let cos_t = sqrt(max((1.0 - u1) / max(1.0 + (a2 - 1.0) * u1, 1e-6), 0.0));
  let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
  let phi = 2.0 * PI * u2;
  let local = vec3f(sin_t * cos(phi), sin_t * sin(phi), cos_t);
  return safe_unit(make_basis(n) * local);
}

fn fresnel_schlick(cos_t: f32, f0: vec3f) -> vec3f {
  let k = pow(clamp(1.0 - cos_t, 0.0, 1.0), 5.0);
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

fn power_heuristic(pdf_a: f32, pdf_b: f32) -> f32 {
  let a2 = pdf_a * pdf_a;
  let b2 = pdf_b * pdf_b;
  return a2 / max(a2 + b2, 1e-8);
}

fn eval_nee(
  p: vec3f,
  n: vec3f,
  v: vec3f,
  diffuse_albedo: vec3f,
  f0: vec3f,
  alpha: f32,
  spec_prob: f32,
  rng: ptr<function, u32>
) -> vec3f {
  let count = scene_counts.z;
  if (count == 0u) { return vec3f(0.0); }
  let light_idx = min(u32(rng_float(rng) * f32(count)), count - 1u);
  let lt = lights[light_idx];
  let lt_type = lt.meta_info.y;

  var l_dir = vec3f(0.0, 1.0, 0.0);
  var dist = 1e6;
  var li = lt.radiance_size_y.rgb * lt.position_gain.w * f32(count);
  var light_pdf = 1.0;

  if (lt_type == 3u) {
    // Directional light (delta)
    l_dir = safe_unit(-lt.direction_rot.xyz);
    dist = 1e6;
    light_pdf = 1.0;
  } else if (lt_type == 0u || lt_type == 1u) {
    // Area light sample
    let l_fwd = safe_unit(lt.direction_rot.xyz);
    let l_right = safe_unit(cross(lt.up_size_x.xyz, l_fwd));
    let l_up = cross(l_fwd, l_right);
    let sx = lt.up_size_x.w;
    let sy = lt.radiance_size_y.w;
    let u = rng_float(rng) - 0.5;
    let w = rng_float(rng) - 0.5;
    let lp = lt.position_gain.xyz + l_right * (u * sx) + l_up * (w * sy);
    let to_l = lp - p;
    let dist2 = max(dot(to_l, to_l), 1e-4);
    dist = sqrt(dist2);
    l_dir = to_l / dist;
    let area = max(sx * sy, 1e-3);
    let cos_l = max(dot(-l_dir, l_fwd), 0.05);
    light_pdf = dist2 / max(area * cos_l, 1e-4);
    li = li / max(dist2, 0.25);
  } else {
    // Point light
    let to_l = lt.position_gain.xyz - p;
    let dist2 = max(dot(to_l, to_l), 0.25);
    dist = sqrt(dist2);
    l_dir = to_l / dist;
    li = li / dist2;
    light_pdf = 1.0;
  }

  let ndl = max(dot(n, l_dir), 0.0);
  if (ndl <= 0.0) { return vec3f(0.0); }
  let shadow = trace_scene(p + n * 1e-3, l_dir, dist - 2e-3, true);
  if (shadow.tri_id != MISS) { return vec3f(0.0); }

  let ndv = max(dot(n, v), 1e-4);
  let h = safe_unit(v + l_dir);
  let ndh = max(dot(n, h), 0.0);
  let vdh = max(dot(v, h), 1e-4);
  let f = fresnel_schlick(vdh, f0);
  let spec = d_ggx(ndh, alpha) * g_smith_ggx(ndv, ndl, alpha) * f;
  let diff = (vec3f(1.0) - f) * diffuse_albedo * (1.0 / PI);

  let diff_pdf = ndl / PI;
  let spec_pdf = d_ggx(ndh, alpha) * ndh / max(4.0 * vdh, 1e-4);
  let bsdf_pdf = mix(diff_pdf, spec_pdf, spec_prob);
  let mis = select(1.0, power_heuristic(light_pdf, bsdf_pdf), lt_type == 0u || lt_type == 1u);
  return (diff + spec) * li * ndl * mis;
}

fn generate_camera_ray(px: vec2f, width: f32, height: f32) -> array<vec3f, 2> {
  let eye = camera.eye_fov.xyz;
  let cam_target = camera.target_focal.xyz;
  let up_ref = safe_unit(camera.up_fstop.xyz);
  let fwd = safe_unit(cam_target - eye);
  let right = safe_unit(cross(fwd, up_ref));
  let up = cross(right, fwd);
  let aspect = width / max(height, 1.0);
  let eff_fov = select(
    camera.eye_fov.w,
    2.0 * atan(18.0 / max(camera.target_focal.w, 1e-4)) * (180.0 / PI),
    camera.target_focal.w > 0.0
  );
  let half_tan = tan(clamp(eff_fov, 5.0, 150.0) * (PI / 360.0));
  let ndc_x = (px.x / width) * 2.0 - 1.0;
  let ndc_y = 1.0 - (px.y / height) * 2.0;
  let dir = safe_unit(fwd + right * (ndc_x * aspect * half_tan) + up * (ndc_y * half_tan));
  return array<vec3f, 2>(eye, dir);
}

fn clamp_sample(c: vec3f) -> vec3f {
  let max_lum = film.params.y;
  if (max_lum <= 0.0) { return c; }
  let peak = max(c.x, max(c.y, c.z));
  if (peak <= max_lum || peak <= 0.0) { return c; }
  return c * (max_lum / peak);
}

@compute @workgroup_size(8, 8)
fn trace_main(@builtin(global_invocation_id) gid: vec3u) {
  let width = film.dims.x;
  let height = film.dims.y;
  if (gid.x >= width || gid.y >= height) { return; }

  let idx = gid.y * width + gid.x;
  let start_spp = film.dims.z;
  let end_spp = film.dims.w;
  if (end_spp <= start_spp) { return; }

  var sum = vec3f(0.0);
  var count = 0.0;
  if (start_spp > 0u) {
    let prev = accum[idx];
    sum = prev.rgb;
    count = prev.a;
  }

  let base_seed = film.runtime.x;
  let max_bounces = max(scene_counts.w, 1u);
  var first_pick = 0u;

  for (var s = start_spp; s < end_spp; s = s + 1u) {
    // Strictly deterministic per (pixel, sample_index, seed):
    // dispatching (0..1) then (1..4) matches (0..4) bit-for-bit.
    var rng = hash32(idx ^ hash32(s * 0x85ebca6bu + 0xc2b2ae35u) ^ hash32(base_seed));
    let jx = rng_float(&rng);
    let jy = rng_float(&rng);
    let ray = generate_camera_ray(vec2f(f32(gid.x) + jx, f32(gid.y) + jy), f32(width), f32(height));

    var o = ray[0];
    var d = ray[1];
    var throughput = vec3f(1.0);
    var sample_rad = vec3f(0.0);

    for (var bounce = 0u; bounce < max_bounces; bounce = bounce + 1u) {
      let hit = trace_scene(o, d, 1e12, false);
      if (hit.tri_id == MISS) {
        sample_rad += throughput * environment(d);
        break;
      }

      let inst = instances[hit.inst_slot];
      if (s == 0u && bounce == 0u) {
        first_pick = inst.ids.x;
      }

      let tri = triangles[hit.tri_id];
      let w0 = 1.0 - hit.u - hit.v;
      let local_n = safe_unit(tri.na.xyz * w0 + tri.nb.xyz * hit.u + tri.nc.xyz * hit.v);
      var n = safe_unit((inst.normal_matrix * vec4f(local_n, 0.0)).xyz);
      if (dot(n, d) > 0.0) { n = -n; }
      let p = o + d * hit.t;
      let v = -d;

      let mat_count = max(scene_counts.y, 1u);
      let mat = materials[min(inst.ids.z, mat_count - 1u)];
      let base_color = mat.base_color_weight.rgb * mat.base_color_weight.w;
      let metal = clamp(mat.spec_params.x, 0.0, 1.0);
      let rough = clamp(mat.spec_params.y, 0.04, 1.0);
      let alpha = rough * rough;
      let ior = max(mat.spec_params.z, 1.01);
      let f0_d = pow((ior - 1.0) / (ior + 1.0), 2.0);
      let f0 = mix(vec3f(f0_d), base_color, metal);
      let diffuse_albedo = base_color * (1.0 - metal);
      let emission = mat.emission_color_lum.rgb * mat.emission_color_lum.w;
      sample_rad += throughput * emission;

      let ndv = max(dot(n, v), 1e-4);
      let fres = fresnel_schlick(ndv, f0);
      let spec_energy = (fres.x + fres.y + fres.z) / 3.0;
      let diff_energy = (diffuse_albedo.x + diffuse_albedo.y + diffuse_albedo.z) / 3.0 * (1.0 - spec_energy);
      let coat_w = clamp(mat.coat_color_weight.w, 0.0, 1.0);
      let spec_prob = clamp(max(spec_energy, coat_w * 0.25) / max(spec_energy + diff_energy, 1e-4), 0.1, 0.9);

      // Direct lighting with NEE + MIS
      sample_rad += throughput * eval_nee(p, n, v, diffuse_albedo, f0, alpha, spec_prob, &rng);

      // Indirect bounce sampling
      let choice = rng_float(&rng);
      let u1 = rng_float(&rng);
      let u2 = rng_float(&rng);
      var next_d = d;
      if (choice < spec_prob) {
        let coat_pick = rng_float(&rng);
        let eff_alpha = select(alpha, clamp(mat.coat_spec_params.x * mat.coat_spec_params.x, 0.01, 1.0), coat_w > 0.35 && coat_pick < 0.5);
        let h = sample_ggx_half(n, eff_alpha, u1, u2);
        next_d = safe_unit(reflect(-v, h));
        let ndl = dot(n, next_d);
        if (ndl <= 0.0) { break; }
        let ndh = max(dot(n, h), 1e-4);
        let vdh = max(dot(v, h), 1e-4);
        let f = fresnel_schlick(vdh, f0);
        let g = g_smith_ggx(ndv, ndl, eff_alpha);
        throughput *= (f * g * 4.0 * vdh * ndl) / max(ndh * spec_prob, 1e-4);
      } else {
        next_d = sample_cosine_hemisphere(n, u1, u2);
        throughput *= diffuse_albedo * (vec3f(1.0) - fres) / max(1.0 - spec_prob, 1e-4);
      }

      if (bounce >= 2u) {
        let survive = clamp(max(throughput.x, max(throughput.y, throughput.z)), 0.1, 0.95);
        if (rng_float(&rng) > survive) { break; }
        throughput /= survive;
      }
      o = p + n * 1e-3;
      d = next_d;
    }

    sum += clamp_sample(sample_rad);
    count += 1.0;
  }

  accum[idx] = vec4f(sum, count);
  if (start_spp == 0u) {
    pick_ids[idx] = first_pick;
  }
}

fn aces_tonemap(x: vec3f) -> vec3f {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3f(0.0), vec3f(1.0));
}

fn channel_srgb_u8(v: f32) -> u32 {
  let x = max(v, 0.0);
  let s = select(1.055 * pow(x, 1.0 / 2.4) - 0.055, 12.92 * x, x < 0.0031308);
  return u32(clamp(s, 0.0, 1.0) * 255.0 + 0.5);
}

@compute @workgroup_size(8, 8)
fn tonemap_main(@builtin(global_invocation_id) gid: vec3u) {
  let width = film.dims.x;
  let height = film.dims.y;
  if (gid.x >= width || gid.y >= height) { return; }
  let idx = gid.y * width + gid.x;
  let entry = accum[idx];
  let exposure = exp2(film.params.x);
  let mean_linear = (entry.rgb / max(entry.a, 1.0)) * exposure;
  let mapped = aces_tonemap(mean_linear);
  let r = channel_srgb_u8(mapped.r);
  let g = channel_srgb_u8(mapped.g);
  let b = channel_srgb_u8(mapped.b);
  display_rgba[idx] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}
