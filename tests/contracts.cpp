#include <prisma/aov.hpp>
#include <prisma/gpu_abi.hpp>
#include <prisma/scene_ir.hpp>
#include <prisma/wire.hpp>
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using namespace prisma;
using namespace prisma::scene;

static bool approx(float a, float b, float tol = 1e-5f) { return std::abs(a - b) <= tol; }

static std::shared_ptr<Mesh> make_unit_triangle_mesh() {
  auto m = std::make_shared<Mesh>();
  int a = m->put({{0.f, 0.f, 0.f}, {0.f, 0.f, 1.f}});
  int b = m->put({{1.f, 0.f, 0.f}, {0.f, 0.f, 1.f}});
  int c = m->put({{0.f, 1.f, 0.f}, {0.f, 0.f, 1.f}});
  m->face(a, b, c, Solid);
  m->build();
  return m;
}

static void test_mat4_and_quat() {
  Quat q0{0.f, 0.f, 0.f, 1.f};
  // Opposite hemisphere representation of same/nearby rotation exercises shortest-arc slerp.
  Quat q1{0.f, 0.f, -std::sin(rad(45.f)), -std::cos(rad(45.f))};
  Quat mid = slerp(q0, q1, 0.5f);
  assert(dot(q0, mid) > 0.f);
  assert(approx(length(V{mid.x, mid.y, mid.z}) * length(V{mid.x, mid.y, mid.z}) + mid.w * mid.w,
                1.f, 1e-4f));

  Mat4 m = Mat4::from_trs({2.f, 3.f, -4.f}, q0, {2.f, 4.f, 0.5f});
  Mat4 inv = m.inverse();
  Mat4 id = m * inv;
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c)
      assert(approx(id.at(r, c), r == c ? 1.f : 0.f, 1e-4f));

  // Non-uniform scale normal matrix preserves perpendicularity.
  V tangent{1.f, 1.f, 0.f};
  V normal{-1.f, 1.f, 0.f};
  V wt = m.transform_vector(tangent);
  V wn = m.normal_matrix().transform_vector(normal);
  assert(approx(dot(wt, wn), 0.f, 1e-4f));

  auto rows = m.to_rows3x4();
  assert(approx(rows[3], 2.f) && approx(rows[7], 3.f) && approx(rows[11], -4.f));

  // Singular transform throws cleanly.
  Mat4 singular = Mat4::from_trs({0.f, 0.f, 0.f}, q0, {0.f, 1.f, 1.f});
  bool threw = false;
  try {
    (void)singular.inverse();
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  assert(threw);

  // Instance::set_transform has strong exception safety on singular input.
  Instance inst;
  Mat4 valid = Mat4::from_trs({1.f, 2.f, 3.f}, q0, {1.f, 1.f, 1.f});
  inst.set_transform(valid, false);
  inst.dirty = 0;
  const Mat4 saved_transform = inst.transform;
  const Mat4 saved_prev = inst.prev_transform;
  const Mat4 saved_inv = inst.inverse_transform;
  const Mat4 saved_nm = inst.normal_matrix;
  const Version saved_ver = inst.version;
  const DirtyMask saved_dirty = inst.dirty;
  threw = false;
  try {
    inst.set_transform(Mat4::from_trs({9.f, 9.f, 9.f}, q0, {0.f, 1.f, 1.f}), true);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  assert(threw);
  assert(inst.transform == saved_transform);
  assert(inst.prev_transform == saved_prev);
  assert(inst.inverse_transform == saved_inv);
  assert(inst.normal_matrix == saved_nm);
  assert(inst.version == saved_ver);
  assert(inst.dirty == saved_dirty);
}

static void test_instancing_and_dirty_mask() {
  Scene scene;
  assert(scene.dirty_mask() == 0);

  auto mesh = make_unit_triangle_mesh();
  Geometry g;
  g.name = "unit_tri";
  g.mesh = mesh;
  g.uvs = {{0.f, 0.f}, {1.f, 0.f}, {0.f, 1.f}};
  g.tangents = {{1.f, 0.f, 0.f, 1.f}, {1.f, 0.f, 0.f, 1.f}, {1.f, 0.f, 0.f, 1.f}};
  g.compute_local_bounds();
  GeometryId gid = scene.upsert_geometry(std::move(g)).id;
  assert(gid != kInvalidId);
  assert(scene.is_dirty(DirtyFlag::Geometry));

  Material mat;
  mat.name = "ceramic";
  mat.base_color = {0.9f, 0.85f, 0.8f};
  MaterialId mid = scene.upsert_material(std::move(mat)).id;
  assert(scene.is_dirty(DirtyFlag::Material));

  constexpr int kInstances = 10000;
  scene.reserve_instances(kInstances);
  InstanceId first_id = kInvalidId;
  for (int i = 0; i < kInstances; ++i) {
    Instance inst;
    inst.geometry_id = gid;
    inst.material_id = mid;
    inst.set_transform(Mat4::from_trs({float(i % 100), 0.f, float(i / 100)}, {}, V(1.f)), false);
    InstanceId id = scene.upsert_instance(std::move(inst)).id;
    if (i == 0)
      first_id = id;
  }
  assert(scene.instances().size() == kInstances);
  assert(scene.geometries().size() == 1);
  // Zero geometry duplication across 10,000 instances.
  assert(scene.total_unique_triangles() == 1);
  assert(scene.total_instanced_triangles() == kInstances);
  // Only test holder + Scene's single Geometry own the mesh shared_ptr.
  assert(mesh.use_count() == 2);

  std::string err;
  assert(scene.validate(&err));
  scene.clear_dirty();
  assert(scene.dirty_mask() == 0);
  assert(scene.instance(first_id)->dirty == 0);
  assert(scene.geometry(gid)->dirty == 0);

  // Transform mutation captures prev_transform and sets only Transform dirty bit.
  Mat4 before = scene.instance(first_id)->transform;
  Mat4 after = Mat4::from_trs({5.f, 6.f, 7.f}, {}, V(1.f));
  Version v_before = scene.version();
  assert(scene.set_instance_transform(first_id, after, true));
  assert(scene.version() > v_before);
  assert(scene.dirty_mask() == dirtyBit(DirtyFlag::Transform));
  assert(scene.instance(first_id)->prev_transform == before);
  assert(scene.instance(first_id)->transform == after);

  // Removal updates dirty mask and instance count.
  assert(scene.remove_instance(first_id));
  assert(!scene.remove_instance(first_id));
  assert(scene.instances().size() == kInstances - 1);
}

static void test_material_openpbr_legacy_bridge() {
  // Opaque brushed metal with clearcoat and grain.
  LegacyInk brass{{0.85f, 0.65f, 0.31f}, 1.f, 0.28f, 1.f, 0.14f, 0.35f, 0.6f};
  Material mp = Material::from_legacy(brass, 1, "brass");
  assert(approx(mp.transmission_weight, 0.f));
  LegacyInk rt_brass = mp.to_legacy();
  assert(approx(rt_brass.color.x, brass.color.x) && approx(rt_brass.color.y, brass.color.y) &&
         approx(rt_brass.color.z, brass.color.z));
  assert(approx(rt_brass.metal, brass.metal));
  assert(approx(rt_brass.rough, brass.rough));
  assert(approx(rt_brass.ior, brass.ior));
  assert(approx(rt_brass.grain, brass.grain));
  assert(approx(rt_brass.coat, brass.coat));
  assert(approx(rt_brass.anisotropy, brass.anisotropy));

  // Refractive dielectric glass / espresso liquid.
  LegacyInk glass{{0.92f, 0.96f, 0.98f}, 0.f, 0.02f, 1.52f, 0.f, 0.f, 0.f};
  Material mg = Material::from_legacy(glass, 2, "glass");
  assert(approx(mg.transmission_weight, 1.f));
  assert(approx(mg.specular_ior, 1.52f));
  LegacyInk rt_glass = mg.to_legacy();
  assert(approx(rt_glass.ior, 1.52f));
  assert(approx(rt_glass.color.x, glass.color.x));

  // Opaque Studio dielectric preserves OpenPBR F0 = 0.04 (specular_ior = 1.5).
  LegacyInk ceramic{{0.8f, 0.8f, 0.8f}, 0.f, 0.25f, 1.f, 0.f, 0.f, 0.f};
  Material mc = Material::from_legacy(ceramic, 3, "ceramic");
  assert(approx(mc.specular_ior, 1.5f));
  assert(approx(mc.transmission_weight, 0.f));
  LegacyInk rt_ceramic = mc.to_legacy();
  assert(approx(rt_ceramic.ior, 1.f));

  // Opaque OpenPBR dielectric with specular_ior=1.5 stays opaque in legacy conversion.
  Material plastic;
  plastic.base_color = {0.2f, 0.4f, 0.8f};
  plastic.specular_ior = 1.5f;
  plastic.transmission_weight = 0.f;
  LegacyInk lp = plastic.to_legacy();
  assert(approx(lp.ior, 1.f));
}

static void test_camera_light_texture_animation_curves() {
  Camera cam;
  cam.set_pose({0.f, 1.f, 4.f}, {0.f, 0.5f, 0.f}, {0.f, 1.f, 0.f}, false);
  cam.set_pose({0.f, 1.2f, 3.8f}, {0.f, 0.5f, 0.f}, {0.f, 1.f, 0.f}, true);
  assert(approx(cam.prev_eye.z, 4.f));
  assert(approx(cam.eye.z, 3.8f));
  Lens lens = cam.to_lens(1.f);
  Ray r = lens.ray(0.5f, 0.5f, Samples{1234u, 0});
  assert(approx(length(r.d), 1.f, 1e-4f));

  Light env;
  env.type = LightType::EnvironmentHDRI;
  env.gain = 2.f;
  env.rotation_rad = rad(90.f);
  assert((env.flags & LightEnableMIS) != 0);

  Texture tex;
  tex.width = 2;
  tex.height = 2;
  tex.channels = 4;
  tex.format = TextureFormat::F32;
  tex.color_space = ColorSpace::Linear;
  tex.linear_data.resize(2 * 2 * 4, 0.5f);

  TransformTrack track;
  track.target_instance = 1;
  track.translations = {{0.f, {0.f, 0.f, 0.f}}, {1.f, {10.f, 0.f, 0.f}}};
  track.rotations = {{0.f, {0.f, 0.f, 0.f, 1.f}}, {1.f, {0.f, 1.f, 0.f, 0.f}}};
  track.scales = {{0.f, {1.f, 1.f, 1.f}}, {1.f, {2.f, 2.f, 2.f}}};
  assert(approx(track.sample_translation(0.5f).x, 5.f));
  assert(approx(track.sample_scale(0.5f).y, 1.5f));
  Quat qr = track.sample_rotation(0.5f);
  assert(approx(dot(qr, qr), 1.f, 1e-4f));

  MorphTrack mt;
  mt.weights = {{0.f, 0.f}, {2.f, 1.f}};
  assert(approx(mt.sample(1.f), 0.5f));

  // CubicSpline evaluates true Hermite curve (differs from linear when tangents are non-linear).
  TransformTrack cubic_t;
  cubic_t.interpolation = Interpolation::CubicSpline;
  cubic_t.translations = {
      {0.f, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f}, {20.f, 0.f, 0.f}},
      {1.f, {10.f, 0.f, 0.f}, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f}},
  };
  TransformTrack linear_t = cubic_t;
  linear_t.interpolation = Interpolation::Linear;
  float cub_x = cubic_t.sample_translation(0.25f).x;
  float lin_x = linear_t.sample_translation(0.25f).x;
  assert(approx(lin_x, 2.5f));
  assert(std::abs(cub_x - lin_x) > 1.f);
  // Analytical Hermite check at u=0.25, dt=1: h10*20 + h01*10 = 0.140625*20 + 0.15625*10 = 4.375.
  assert(approx(cub_x, 4.375f, 1e-4f));

  TransformTrack cubic_r;
  cubic_r.interpolation = Interpolation::CubicSpline;
  cubic_r.rotations = {
      {0.f, {0.f, 0.f, 0.f, 1.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 2.f, 0.f, 0.f}},
      {1.f, {0.f, std::sin(rad(45.f)), 0.f, std::cos(rad(45.f))}, {0.f, 0.f, 0.f, 0.f},
       {0.f, 0.f, 0.f, 0.f}},
  };
  Quat cq = cubic_r.sample_rotation(0.25f);
  assert(approx(dot(cq, cq), 1.f, 1e-4f));

  MorphTrack cubic_m;
  cubic_m.interpolation = Interpolation::CubicSpline;
  cubic_m.weights = {{0.f, 0.f, 0.f, 2.f}, {1.f, 1.f, 0.f, 0.f}};
  assert(std::abs(cubic_m.sample(0.25f) - 0.25f) > 0.1f);

  CurveSet cs;
  cs.control_points = {{0.f, 0.f, 0.f}, {0.f, 1.f, 0.f}};
  cs.radii = {0.1f, 0.05f};
  cs.curve_offsets = {0, 2};
  assert(!cs.empty() && cs.strand_count() == 1);
  Box cb = cs.compute_bounds();
  assert(approx(cb.lo.x, -0.1f) && approx(cb.hi.y, 1.05f));
}

static void test_film_and_aovs() {
  using namespace prisma::aov;
  // Unclamped linear mode (max_sample_luminance <= 0.f) preserves HDR values > 10.
  FilmConfig cfg;
  cfg.width = 4;
  cfg.height = 4;
  cfg.target_spp = 4;
  cfg.max_sample_luminance = 0.f;
  cfg.aovs = kAllAovMask;
  Film film(cfg);

  AovSample s1{{50.f, 25.f, 12.5f}, {0.8f, 0.4f, 0.2f}, {0.f, 1.f, 0.f}, {0.f, 1.f, 0.f},
               2.5f,                {0.1f, -0.2f},      42u};
  AovSample s2{{10.f, 5.f, 2.5f}, {0.8f, 0.4f, 0.2f}, {0.f, 1.f, 0.f}, {0.f, 1.f, 0.f},
               3.5f,              {0.3f, -0.4f},      42u};
  film.add_sample(1, 2, s1);
  film.add_sample(1, 2, s2);
  size_t idx = 2 * 4 + 1;
  assert(film.sample_count(idx) == 2);
  assert(approx(film.beauty(idx).x, 30.f)); // unclamped: (50 + 10) / 2
  assert(approx(film.depth(idx), 3.0f));
  assert(approx(film.motion_vector(idx).x, 0.2f));
  assert(approx(film.motion_vector(idx).y, -0.3f));
  assert(film.instance_id(idx) == 42u);
  assert(film.variance(idx) > 0.f);
  auto beauty_buf = film.resolve_beauty(false);
  assert(beauty_buf.size() == 16 && approx(beauty_buf[idx].x, 30.f));

  // Clamped mode preserves chromaticity ratio while capping peak channel.
  cfg.max_sample_luminance = 10.f;
  Film clamped(cfg);
  clamped.add_sample(0, 0, s1);
  V cb = clamped.beauty(0);
  assert(approx(cb.x, 10.f) && approx(cb.y, 5.f) && approx(cb.z, 2.5f));

  // Invalid adaptive config is rejected when adaptive_threshold > 0.
  FilmConfig bad_cfg = cfg;
  bad_cfg.target_spp = 4;
  bad_cfg.min_adaptive_spp = 8;
  bad_cfg.adaptive_threshold = 0.05f;
  assert(!bad_cfg.validate());

  // Non-finite radiance throws without mutating pixel state.
  bool threw = false;
  try {
    AovSample bad;
    bad.beauty = {std::numeric_limits<float>::quiet_NaN(), 0.f, 0.f};
    film.add_sample(0, 0, bad);
  } catch (const std::runtime_error &) {
    threw = true;
  }
  assert(threw);
  assert(film.sample_count(0) == 0);

  // Non-finite non-beauty AOV (depth = NaN) leaves pixel and sample_count intact.
  const uint32_t prev_count = film.sample_count(idx);
  const V prev_beauty = film.beauty(idx);
  const float prev_depth = film.depth(idx);
  threw = false;
  try {
    AovSample bad_depth = s1;
    bad_depth.beauty = {999.f, 999.f, 999.f};
    bad_depth.depth = std::numeric_limits<float>::quiet_NaN();
    film.add_sample(1, 2, bad_depth);
  } catch (const std::runtime_error &) {
    threw = true;
  }
  assert(threw);
  assert(film.sample_count(idx) == prev_count);
  assert(approx(film.beauty(idx).x, prev_beauty.x));
  assert(approx(film.depth(idx), prev_depth));

  // InstanceId-only Film keeps the first deterministic non-zero sample.
  FilmConfig id_cfg;
  id_cfg.width = 2;
  id_cfg.height = 2;
  id_cfg.aovs = aovBit(Aov::InstanceId);
  Film id_film(id_cfg);
  AovSample id_s1;
  id_s1.instance_id = 42u;
  AovSample id_s2;
  id_s2.instance_id = 99u;
  id_film.add_sample(0, 0, id_s1);
  id_film.add_sample(0, 0, id_s2);
  assert(id_film.instance_id(0) == 42u);
  assert(id_film.sample_count(0) == 2u);
}

static void test_gpu_abi_packing() {
  Instance inst;
  inst.id = 7;
  inst.geometry_id = 3;
  inst.material_id = 5;
  inst.skeleton_id = 9;
  inst.set_transform(Mat4::from_trs({1.f, 2.f, 3.f}, {}, V(1.f)), false);
  auto gi = abi::pack_instance(inst, 11u);
  assert(gi.ids[0] == 7u && gi.ids[1] == 3u && gi.ids[2] == 5u);
  assert(gi.flags[0] == 1u && gi.flags[1] == 9u && gi.flags[2] == 11u);
  assert(approx(gi.transform[12], 1.f) && approx(gi.transform[13], 2.f) &&
         approx(gi.transform[14], 3.f));

  Material m;
  m.thin_film_weight = 0.7f;
  m.thin_film_thickness_nm = 420.f;
  m.transmission_priority = -2;
  m.normal_scale = 0.35f;
  auto gm = abi::pack_material(m);
  assert(approx(gm.sheen_thin_film[1], 0.7f));
  assert(approx(gm.sheen_thin_film[2], 420.f));
  assert(std::bit_cast<int32_t>(gm.tex_ids_1[3]) == -2);
  assert(approx(gm.surface_scales[0], 0.35f));

  Light l;
  l.id = 4;
  l.type = LightType::AreaDisc;
  l.gain = 3.5f;
  l.size = {1.2f, 2.4f};
  auto gl = abi::pack_light(l);
  assert(gl.meta[0] == 4u && gl.meta[1] == uint32_t(LightType::AreaDisc));
  assert(approx(gl.position_gain[3], 3.5f));
  assert(approx(gl.up_size_x[3], 1.2f) && approx(gl.radiance_size_y[3], 2.4f));

  Camera c;
  c.id = 2;
  c.fov_deg = 35.f;
  auto gc = abi::pack_camera(c, 1280, 720, 15);
  assert(gc.meta[0] == 2u && gc.meta[1] == 1280u && gc.meta[2] == 720u && gc.meta[3] == 15u);
  assert(approx(gc.eye_fov[3], 35.f));

  aov::FilmConfig fc;
  fc.width = 640;
  fc.height = 480;
  fc.target_spp = 64;
  fc.max_sample_luminance = 0.f;
  fc.denoise = true;
  auto gf = abi::pack_film_header(fc, 8, 16, 99u, 3u, 1.5f, 123456789012ull);
  assert(gf.dims[0] == 640u && gf.dims[1] == 480u && gf.dims[2] == 8u && gf.dims[3] == 16u);
  assert(gf.config[3] == 1u);
  assert(gf.runtime[0] == 99u && gf.runtime[1] == 3u);
  uint64_t total = uint64_t(gf.runtime[2]) | (uint64_t(gf.runtime[3]) << 32);
  assert(total == 123456789012ull);

  Box b{{0.f, 0.f, 0.f}, {1.f, 2.f, 3.f}};
  auto gb = abi::pack_bvh_header(b, 1u, 10u, 0u, 50u, 0u, 10000u, 42ull);
  assert(gb.meta[0] == 1u && gb.meta[1] == 10u && gb.counts[3] == 10000u);
}

static void test_wire_protocol() {
  using namespace prisma::wire;
  SceneSyncPayload sync{42ull, dirtyBit(DirtyFlag::Transform) | dirtyBit(DirtyFlag::Material), 0u};
  auto bytes = encode_frame(Opcode::SceneSync, 0u, pack_pod(sync), kFlagIncremental);
  assert(bytes.size() == sizeof(FrameHeader) + sizeof(SceneSyncPayload));

  Frame decoded = decode_frame(bytes);
  assert(decoded.opcode() == Opcode::SceneSync);
  assert((decoded.header.flags & kFlagIncremental) != 0);
  SceneSyncPayload out = unpack_pod<SceneSyncPayload>(decoded.payload);
  assert(out.version == 42ull && out.dirty_mask == sync.dirty_mask);

  // CRC corruption must fail.
  auto corrupt = bytes;
  corrupt.back() ^= 0xFFu;
  bool threw = false;
  try {
    (void)decode_frame(corrupt);
  } catch (const std::runtime_error &) {
    threw = true;
  }
  assert(threw);

  // Magic mismatch must fail.
  auto bad_magic = bytes;
  bad_magic[0] ^= 0x01u;
  threw = false;
  try {
    (void)decode_frame(bad_magic);
  } catch (const std::runtime_error &) {
    threw = true;
  }
  assert(threw);

  // Empty stream returns false cleanly.
  std::istringstream empty("");
  Frame f;
  assert(!read_frame(empty, f));
}

static int write_wire_fixture(const std::string &path) {
  using namespace prisma::wire;
  std::ofstream out(path, std::ios::binary);
  if (!out)
    return 2;
  SceneSyncPayload sync{77ull, dirtyBit(DirtyFlag::Geometry) | dirtyBit(DirtyFlag::Camera), 0u};
  auto sp = pack_pod(sync);
  write_frame(out, Opcode::SceneSync, 0u, sp, kFlagIncremental);

  std::vector<float> verts = {0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f};
  write_frame(out, Opcode::GeometryVertices, 101u, as_bytes<float>(verts), kFlagIncremental);

  std::vector<uint32_t> indices = {0u, 1u, 2u};
  write_frame(out, Opcode::GeometryIndices, 101u, as_bytes<uint32_t>(indices), kFlagEndOfBatch);

  Material m;
  m.base_color = {0.25f, 0.5f, 0.75f};
  m.thin_film_weight = 0.5f;
  m.transmission_priority = 3;
  auto gm = abi::pack_material(m);
  auto mp = pack_pod(gm);
  write_frame(out, Opcode::MaterialBatch, 202u, mp, kFlagEndOfBatch);
  return out ? 0 : 2;
}

static int read_wire_fixture(const std::string &path) {
  using namespace prisma::wire;
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return 2;
  Frame f;
  int count = 0;
  while (read_frame(in, f)) {
    ++count;
    if (f.opcode() == Opcode::SceneSync) {
      auto s = unpack_pod<SceneSyncPayload>(f.payload);
      assert(s.version == 99ull && s.dirty_mask == 5u);
    } else if (f.opcode() == Opcode::GeometryVertices) {
      assert(f.header.resource_id == 303u);
      assert(f.payload.size() == 6 * sizeof(float));
      float vals[6]{};
      std::memcpy(vals, f.payload.data(), sizeof(vals));
      assert(approx(vals[0], -1.5f) && approx(vals[5], 2.25f));
    } else {
      assert(false && "unexpected opcode in Python wire fixture");
    }
  }
  assert(count == 2);
  return 0;
}

int main(int argc, char **argv) {
  if (argc == 3 && std::string(argv[1]) == "--write-wire")
    return write_wire_fixture(argv[2]);
  if (argc == 3 && std::string(argv[1]) == "--read-wire")
    return read_wire_fixture(argv[2]);

  test_mat4_and_quat();
  test_instancing_and_dirty_mask();
  test_material_openpbr_legacy_bridge();
  test_camera_light_texture_animation_curves();
  test_film_and_aovs();
  test_gpu_abi_packing();
  test_wire_protocol();
  std::cout << "PASS scene contracts (IR, OpenPBR bridge, 10k instancing, Film/AOV, GPU ABI, wire)\n";
  return 0;
}
