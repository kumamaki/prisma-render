#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <prisma/curves.hpp>
#include <prisma/deform.hpp>
#include <prisma/wire_scene.hpp>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace prisma;

namespace {

void check(bool cond, const std::string &msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

bool near(float a, float b, float tol = 1e-4f) { return std::abs(a - b) <= tol; }

scene::Quat quat_axis_angle(V axis, float angle_rad) {
  axis = unit(axis);
  const float h = 0.5f * angle_rad;
  const float s = std::sin(h);
  return scene::normalize({axis.x * s, axis.y * s, axis.z * s, std::cos(h)});
}

// ---------- 1. Native Curves Tests ----------

void test_linear_and_cubic_curves() {
  // Linear tapered strand along +Y from (0,0,0) r=0.10 to (0,2,0) r=0.02
  auto lin = std::make_shared<scene::CurveSet>();
  lin->degree = 1;
  lin->control_points = {{0.f, 0.f, 0.f}, {0.f, 1.f, 0.f}, {0.f, 2.f, 0.f}};
  lin->radii = {0.10f, 0.06f, 0.02f};
  lin->curve_offsets = {0u, 3u};

  curves::CurveBlas lin_blas(lin);
  lin_blas.build();
  check(lin_blas.is_built() && lin_blas.segment_count() == 2 && lin_blas.strand_count() == 1,
        "linear CurveBlas counts");

  Ray r{{0.f, 0.5f, 1.f}, {0.f, 0.f, -1.f}};
  auto h = lin_blas.trace(r);
  check(static_cast<bool>(h), "linear curve ray must hit");
  check(h.strand_id == 0, "linear hit strand_id == 0");
  check(near(h.radius, 0.08f, 1e-3f), "tapered local radius at y=0.5 should be ~0.08");
  check(near(h.u, 0.25f, 1e-3f), "strand parameter u at y=0.5 should be ~0.25");
  check(near(h.t, 1.f - 0.08f, 2e-3f), "hit distance t should match front surface");
  check(near(dot(h.tangent, {0.f, 1.f, 0.f}), 1.f, 1e-4f), "linear tangent should be +Y");
  check(h.normal.z > 0.95f && near(length(h.normal), 1.f, 1e-3f),
        "linear normal should face +Z and be unit");
  check(std::abs(h.v) <= 0.05f, "center ray transverse v should be near 0");

  // Offset ray checks sign/magnitude of transverse v.
  auto h_off = lin_blas.trace(Ray{{0.04f, 0.5f, 1.f}, {0.f, 0.f, -1.f}});
  check(static_cast<bool>(h_off) && std::abs(h_off.v) > 0.4f && std::abs(h_off.v) <= 1.f,
        "offset ray should produce non-zero transverse v in [-1,1]");

  // Miss ray.
  auto h_miss = lin_blas.trace(Ray{{0.5f, 0.5f, 1.f}, {0.f, 0.f, -1.f}});
  check(!h_miss, "off-strand ray must miss");

  // Cubic B-spline curved strand.
  auto cub = std::make_shared<scene::CurveSet>();
  cub->degree = 3;
  cub->control_points = {
      {0.f, 0.f, 0.f}, {0.2f, 0.4f, 0.f}, {-0.2f, 0.8f, 0.1f},
      {0.1f, 1.2f, -0.1f}, {0.0f, 1.6f, 0.0f}};
  cub->radii = {0.04f, 0.035f, 0.03f, 0.025f, 0.02f};
  cub->curve_offsets = {0u, 5u};

  curves::BuildOptions bsp_opts;
  bsp_opts.cubic_basis = curves::CubicBasis::BSpline;
  bsp_opts.max_subdiv_depth = 7;
  auto cub_blas = std::make_shared<curves::CurveBlas>(cub, bsp_opts, 42u);
  cub_blas->build();
  check(cub_blas->segment_count() == 2, "5-CP cubic B-spline should yield 2 segments");

  // Sweep rays through the curve midpoint and verify hits with finite unit frames.
  int cubic_hits = 0;
  for (int i = 0; i < 40; ++i) {
    const float y = 0.35f + 0.025f * static_cast<float>(i);
    for (int j = -8; j <= 8; ++j) {
      const float x = 0.02f * static_cast<float>(j);
      auto ch = cub_blas->trace(Ray{{x, y, 2.f}, {0.f, 0.f, -1.f}});
      if (ch) {
        ++cubic_hits;
        check(std::isfinite(ch.t) && ch.t > 0.f, "cubic hit t finite");
        check(near(length(ch.tangent), 1.f, 1e-3f), "cubic tangent unit");
        check(near(length(ch.normal), 1.f, 1e-3f), "cubic normal unit");
        check(ch.u >= 0.f && ch.u <= 1.f, "cubic u in [0,1]");
        check(ch.v >= -1.f && ch.v <= 1.f, "cubic v in [-1,1]");
        check(ch.strand_id == 0, "cubic strand_id");
      }
    }
  }
  check(cubic_hits > 10, "cubic B-spline sweep should produce multiple hits");

  // Cubic Bezier mode: starts at p0 and ends at p3.
  auto bez = std::make_shared<scene::CurveSet>();
  bez->degree = 3;
  bez->control_points = {{0.f, 0.f, 0.f}, {0.5f, 0.33f, 0.f}, {0.5f, 0.66f, 0.f}, {0.f, 1.f, 0.f}};
  bez->radii = {0.03f, 0.03f, 0.03f, 0.03f};
  bez->curve_offsets = {0u, 4u};
  curves::BuildOptions bez_opts;
  bez_opts.cubic_basis = curves::CubicBasis::Bezier;
  curves::CurveBlas bez_blas(bez, bez_opts);
  bez_blas.build();
  // Exact Bezier midpoint at s=0.5 is (0.375, 0.5, 0).
  auto bh = bez_blas.trace(Ray{{0.375f, 0.5f, 1.f}, {0.f, 0.f, -1.f}});
  check(static_cast<bool>(bh), "cubic Bezier midpoint must hit");
  check(near(bh.u, 0.5f, 0.03f), "Bezier midpoint u should be ~0.5");
  check(near(bh.t, 1.f - 0.03f, 5e-3f), "Bezier midpoint t should match surface");

  // CurveInstance transformation preserving exact world-space t.
  curves::CurveInstance inst;
  inst.instance_id = 7;
  inst.material_id = 3;
  inst.blas = cub_blas;
  inst.set_transform(
      scene::Mat4::from_trs({2.f, 0.f, -3.f}, quat_axis_angle({0.f, 1.f, 0.f}, 0.5f), {2.f, 2.f, 2.f}));
  Ray local_ray{{0.f, 0.8f, 2.f}, {0.f, 0.f, -1.f}};
  // Transform local ray into world space with non-unit direction (scaled by 2).
  Ray world_ray{inst.transform.transform_point(local_ray.o),
                unit(inst.transform.transform_vector(local_ray.d))};
  auto h_local = cub_blas->trace(local_ray);
  auto h_world = inst.trace(world_ray);
  check(static_cast<bool>(h_local) == static_cast<bool>(h_world),
        "CurveInstance hit parity with local BLAS");
  if (h_local) {
    check(near(h_world.t, h_local.t * 2.f, 2e-3f), "CurveInstance world-space t scaled properly");
    check(h_world.instance_id == 7 && h_world.material_id == 3 && h_world.geometry_id == 42,
          "CurveInstance IDs propagated");
  }

  // Test refit after translating control points.
  auto refit_cs = std::make_shared<scene::CurveSet>(*lin);
  curves::CurveBlas refit_blas(refit_cs);
  refit_blas.build();
  for (auto &p : refit_cs->control_points)
    p.x += 5.f;
  refit_blas.refit();
  check(!refit_blas.trace(r), "refitted CurveBlas must miss old position");
  check(static_cast<bool>(refit_blas.trace(Ray{{5.f, 0.5f, 1.f}, {0.f, 0.f, -1.f}})),
        "refitted CurveBlas must hit new position");

  // Multi-strand BVH vs brute-force parity (200 strands).
  auto multi = std::make_shared<scene::CurveSet>();
  multi->degree = 1;
  std::mt19937 rng(12345u);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  multi->curve_offsets.push_back(0);
  for (uint32_t s = 0; s < 200; ++s) {
    V root{u(rng), u(rng), u(rng)};
    V dir = unit(V{u(rng) * 0.4f, 1.f, u(rng) * 0.4f});
    for (int k = 0; k < 4; ++k) {
      multi->control_points.push_back(root + dir * (0.2f * float(k)));
      multi->radii.push_back(0.015f - 0.002f * float(k));
    }
    multi->curve_offsets.push_back(static_cast<uint32_t>(multi->control_points.size()));
  }
  curves::CurveBlas multi_blas(multi);
  multi_blas.build();
  int parity_hits = 0;
  for (int i = 0; i < 400; ++i) {
    Ray q{{u(rng) * 1.4f, u(rng) * 1.4f, 2.f}, unit(V{u(rng) * 0.3f, u(rng) * 0.3f, -1.f})};
    auto bh_bvh = multi_blas.trace(q);
    // Brute-force check over all segments.
    float best_t = curves::kCurveMiss;
    curves::CurveHit bf;
    const auto rf = curves::detail::make_ray_frame(q.d);
    for (uint32_t s = 0; s < 200; ++s) {
      const uint32_t b = multi->curve_offsets[s];
      for (uint32_t k = 0; k < 3; ++k) {
        curves::detail::intersect_tapered_segment<false>(
            q, multi->control_points[b + k], multi->radii[b + k],
            multi->control_points[b + k + 1], multi->radii[b + k + 1],
            float(k) / 3.f, float(k + 1) / 3.f, curves::kCurveEps, best_t, true, true, rf.rz,
            nullptr, nullptr, bf);
      }
    }
    check(static_cast<bool>(bh_bvh) == static_cast<bool>(bf), "CurveBlas vs brute-force hit parity");
    if (bf) {
      ++parity_hits;
      check(near(bh_bvh.t, bf.t, 1e-4f), "CurveBlas vs brute-force t mismatch");
    }
  }
  check(parity_hits > 10, "CurveBlas parity test should have hits");
  std::cout << "PASS curves linear/cubic/instance/refit/BVH-parity (hits=" << parity_hits << ")\n";
}

// ---------- 2. HairBsdf Marschner/Chiang Tests ----------

void test_hair_bsdf_white_furnace_and_melanin() {
  struct Case {
    float beta_m;
    float beta_n;
    float alpha_deg;
    float h;
    V wo;
  };
  const std::vector<Case> cases = {
      {0.30f, 0.30f, 2.0f, 0.0f, unit({0.3f, 0.8f, 0.5f})},
      {0.15f, 0.20f, 3.0f, 0.45f, unit({-0.5f, 0.7f, 0.5f})},
      {0.55f, 0.45f, 2.0f, -0.7f, unit({0.1f, 0.99f, 0.1f})},
      {0.75f, 0.65f, 0.0f, 0.2f, unit({0.7f, 0.5f, -0.5f})},
  };

  float max_err = 0.f;
  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const auto &c = cases[ci];
    curves::HairParams white_p;
    white_p.sigma_a = V(0.f);
    white_p.beta_m = c.beta_m;
    white_p.beta_n = c.beta_n;
    white_p.alpha = rad(c.alpha_deg);
    white_p.ior = 1.55f;
    curves::HairBsdf bsdf(white_p, c.h);

    Stream rng{9001u + static_cast<uint32_t>(ci * 77)};
    const int N = 16384;
    V sum_imp(0.f);
    for (int i = 0; i < N; ++i) {
      auto hs = bsdf.sample(c.wo, rng.next(), rng.next(), rng.next(), rng.next());
      check(std::isfinite(hs.value.x) && std::isfinite(hs.value.y) && std::isfinite(hs.value.z),
            "HairBsdf sample value finite");
      check(hs.value.x >= 0.f && hs.value.y >= 0.f && hs.value.z >= 0.f,
            "HairBsdf sample value non-negative");
      check(std::isfinite(hs.pdf) && hs.pdf > 0.f, "HairBsdf pdf finite and positive");
      sum_imp += hs.value / hs.pdf;
    }
    const V avg = sum_imp * (1.f / static_cast<float>(N));
    const float err = max(abs(avg.x - 1.f), max(abs(avg.y - 1.f), abs(avg.z - 1.f)));
    max_err = max(max_err, err);
    check(err < 0.03f,
          "HairBsdf white furnace (imp) case " + std::to_string(ci) + " err=" + std::to_string(err));

    // Independent quadrature using stratified cylindrical (sin_theta_i, phi_i) grid
    // (d_omega = d_sin_theta_i * d_phi_i), verifying integral S(wo, wi) d_omega == 1
    // completely independently of sample() and pdf().
    const int n_theta = 64, n_phi = 128;
    const float d_omega = (2.f / float(n_theta)) * (tau / float(n_phi));
    V quad_sum(0.f);
    for (int it = 0; it < n_theta; ++it) {
      const float sin_ti = -1.f + 2.f * (float(it) + 0.5f) / float(n_theta);
      const float cos_ti = std::sqrt(max(0.f, 1.f - sin_ti * sin_ti));
      for (int ip = 0; ip < n_phi; ++ip) {
        const float phi = tau * (float(ip) + 0.5f) / float(n_phi);
        const V wi{sin_ti, cos_ti * std::cos(phi), cos_ti * std::sin(phi)};
        quad_sum += bsdf.eval(c.wo, wi) * d_omega;
      }
    }
    const float qerr = max(abs(quad_sum.x - 1.f), max(abs(quad_sum.y - 1.f), abs(quad_sum.z - 1.f)));
    max_err = max(max_err, qerr);
    check(qerr < 0.03f,
          "HairBsdf white furnace (quad) case " + std::to_string(ci) + " err=" + std::to_string(qerr));
  }

  // Melanin spectral absorption: eumelanin absorbs blue more than red; dark < blonde.
  const auto blonde = curves::HairParams::from_melanin(0.15f, 0.0f, 0.3f, 0.3f, 2.0f, 1.55f);
  const auto dark = curves::HairParams::from_melanin(2.5f, 0.0f, 0.3f, 0.3f, 2.0f, 1.55f);
  curves::HairBsdf b_bsdf(blonde, 0.1f);
  curves::HairBsdf d_bsdf(dark, 0.1f);
  const V wo = unit({0.2f, 0.9f, 0.3f});
  Stream rng{4242u};
  V avg_b(0.f), avg_d(0.f);
  for (int i = 0; i < 4096; ++i) {
    auto sb = b_bsdf.sample(wo, rng.next(), rng.next(), rng.next(), rng.next());
    auto sd = d_bsdf.sample(wo, rng.next(), rng.next(), rng.next(), rng.next());
    avg_b += sb.value / max(sb.pdf, 1e-6f);
    avg_d += sd.value / max(sd.pdf, 1e-6f);
  }
  avg_b = avg_b * (1.f / 4096.f);
  avg_d = avg_d * (1.f / 4096.f);
  check(avg_b.x > avg_b.z, "blonde melanin hair should transmit/reflect more red than blue");
  check(avg_d.x < avg_b.x && avg_d.y < avg_b.y && avg_d.z < avg_b.z,
        "high eumelanin hair must be darker than low eumelanin hair");

  // Confirm eval() is finite and non-negative on uniform sphere directions.
  for (int i = 0; i < 512; ++i) {
    const float z = 2.f * rng.next() - 1.f;
    const float phi = tau * rng.next();
    const float r = std::sqrt(max(0.f, 1.f - z * z));
    V wi{z, r * std::cos(phi), r * std::sin(phi)};
    V f = b_bsdf.eval(wo, wi);
    float p = b_bsdf.pdf(wo, wi);
    check(std::isfinite(f.x) && std::isfinite(f.y) && std::isfinite(f.z) && f.x >= 0.f &&
              f.y >= 0.f && f.z >= 0.f,
          "HairBsdf eval finite non-negative");
    check(std::isfinite(p) && p >= 0.f, "HairBsdf pdf finite non-negative");
  }

  std::cout << "PASS HairBsdf white-furnace (max_err=" << max_err
            << " < 0.03) + melanin absorption\n";
}

// ---------- 3. Animation Interpolation & TRS Decomposition ----------

void test_animation_and_trs() {
  // TRS round-trip including negative scale reflection.
  for (V s : {V{1.f, 1.f, 1.f}, V{2.f, 0.5f, 1.5f}, V{-1.f, 2.f, 1.f}}) {
    const V t{1.5f, -2.f, 3.25f};
    const scene::Quat q = quat_axis_angle({0.3f, 0.8f, -0.5f}, 1.2f);
    const scene::Mat4 m = scene::Mat4::from_trs(t, q, s);
    const auto d = deform::decompose_trs(m);
    const scene::Mat4 rt = d.to_mat4();
    for (int i = 0; i < 16; ++i)
      check(near(m.m[i], rt.m[i], 1e-4f), "TRS decompose round-trip mismatch");
  }

  // Test Step, Linear, CubicSpline tracks + topological joint order (child before parent).
  scene::Skeleton skel;
  skel.id = 1;
  skel.joints.resize(2);
  skel.joints[0].name = "Child";
  skel.joints[0].parent = 1; // Out-of-order parent!
  skel.joints[0].local_bind = scene::Mat4::from_trs({0.f, 1.f, 0.f}, {}, {1.f});
  skel.joints[0].inverse_bind = scene::Mat4::identity();
  skel.joints[1].name = "Root";
  skel.joints[1].parent = -1;
  skel.joints[1].local_bind = scene::Mat4::from_trs({1.f, 0.f, 0.f}, {}, {1.f});
  skel.joints[1].inverse_bind = scene::Mat4::identity();

  scene::AnimationClip clip;
  clip.duration = 2.f;
  clip.loop = false;

  scene::TransformTrack tr_step;
  tr_step.target_instance = 1;
  tr_step.target_joint = 1;
  tr_step.interpolation = scene::Interpolation::Step;
  tr_step.translations = {{0.f, {0.f, 0.f, 0.f}, {}, {}}, {1.f, {2.f, 0.f, 0.f}, {}, {}}};
  clip.transform_tracks.push_back(tr_step);

  scene::MorphTrack mt_lin;
  mt_lin.target_instance = 1;
  mt_lin.target_index = 0;
  mt_lin.interpolation = scene::Interpolation::Linear;
  mt_lin.weights = {{0.f, 0.f, 0.f, 0.f}, {2.f, 1.f, 0.f, 0.f}};
  clip.morph_tracks.push_back(mt_lin);

  scene::MorphTrack mt_cubic;
  mt_cubic.target_instance = 1;
  mt_cubic.target_index = 1;
  mt_cubic.interpolation = scene::Interpolation::CubicSpline;
  mt_cubic.weights = {{0.f, 0.f, 0.f, 2.f}, {1.f, 1.f, 0.f, 0.f}};
  clip.morph_tracks.push_back(mt_cubic);

  deform::ClipEvalResult ev;
  deform::evaluate_clip(clip, 0.5f, 1, &skel, 2, nullptr, ev);
  check(near(ev.joint_global[1].at(0, 3), 0.f, 1e-4f), "STEP holds value at t=0.5");
  check(near(ev.joint_global[0].at(1, 3), 1.f, 1e-4f), "Child inherits Root translation");
  check(near(ev.morph_weights[0], 0.5f * 0.5f, 1e-4f), "LINEAR morph weight at t=0.5");
  check(ev.morph_weights[1] > 0.5f, "CUBICSPLINE morph reflects positive out_tangent");

  deform::evaluate_clip(clip, 1.2f, 1, &skel, 2, nullptr, ev);
  check(near(ev.joint_global[1].at(0, 3), 2.f, 1e-4f), "STEP jumps at t=1.2");
  check(near(ev.joint_global[0].at(0, 3), 2.f, 1e-4f), "Child follows Root after STEP jump");

  std::cout << "PASS TRS round-trip + Step/Linear/CubicSpline + topological skeleton\n";
}

// ---------- 4. Motion Blur TLAS Tests ----------

std::shared_ptr<Mesh> make_unit_cube_mesh() {
  auto m = std::make_shared<Mesh>();
  const std::array<V, 8> p = {{{-0.5f, -0.5f, -0.5f}, {0.5f, -0.5f, -0.5f},
                               {0.5f, 0.5f, -0.5f},   {-0.5f, 0.5f, -0.5f},
                               {-0.5f, -0.5f, 0.5f},  {0.5f, -0.5f, 0.5f},
                               {0.5f, 0.5f, 0.5f},    {-0.5f, 0.5f, 0.5f}}};
  for (auto v : p)
    m->put(Vertex(v));
  // Outward CCW winding
  m->quad(0, 3, 2, 1, Solid); // -Z
  m->quad(4, 5, 6, 7, Solid); // +Z
  m->quad(0, 1, 5, 4, Solid); // -Y
  m->quad(3, 7, 6, 2, Solid); // +Y
  m->quad(0, 4, 7, 3, Solid); // -X
  m->quad(1, 2, 6, 5, Solid); // +X
  return m;
}

void test_motion_blur_tlas() {
  scene::Scene sc;
  scene::Geometry g;
  g.mesh = make_unit_cube_mesh();
  g.compute_local_bounds();
  const auto gid = sc.upsert_geometry(std::move(g)).id;

  // Translating + rotating cube: swept arc must NOT shrink or clip.
  scene::Instance inst;
  inst.geometry_id = gid;
  inst.material_id = 1;
  inst.set_transform(scene::Mat4::from_trs({-1.5f, 0.f, 0.f}, quat_axis_angle({0, 1, 0}, 0.f), {1.f}),
                     false);
  inst.set_transform(
      scene::Mat4::from_trs({1.5f, 0.f, 0.f}, quat_axis_angle({0, 0, 1}, rad(120.f)), {1.f}), true);
  const auto iid = sc.upsert_instance(std::move(inst)).id;

  deform::MotionTlas mtlas;
  mtlas.build(sc);
  const Box swept = mtlas.instance_swept_bounds(iid);
  check(swept.lo.x < -1.9f && swept.hi.x > 1.9f, "swept AABB covers full translation");
  // Check corners at intermediate times are inside swept bounds.
  const auto *stored = sc.instance(iid);
  for (int s = 0; s <= 32; ++s) {
    const float u = static_cast<float>(s) / 32.f;
    const auto m = deform::interpolate_transform(stored->prev_transform, stored->transform, u);
    for (int i = 0; i < 8; ++i) {
      V c{(i & 1) ? 0.5f : -0.5f, (i & 2) ? 0.5f : -0.5f, (i & 4) ? 0.5f : -0.5f};
      V wp = m.transform_point(c);
      check(wp.x >= swept.lo.x && wp.x <= swept.hi.x && wp.y >= swept.lo.y && wp.y <= swept.hi.y &&
                wp.z >= swept.lo.z && wp.z <= swept.hi.z,
            "swept AABB must strictly contain rotated cube at all shutter times");
    }
  }

  // Verify measurable blur width vs shutter_open == shutter_close (0.0 -> 0.0).
  const int W = 128;
  auto trace_strip = [&](float open_t, float close_t, int threads) {
    std::vector<float> buf(W, 0.f);
    auto worker = [&](int begin, int end) {
      for (int x = begin; x < end; ++x) {
        const float px = -2.5f + 5.f * (static_cast<float>(x) + 0.5f) / static_cast<float>(W);
        int hits = 0;
        const int spp = 16;
        for (int s = 0; s < spp; ++s) {
          const float u = (static_cast<float>(s) + 0.5f) / static_cast<float>(spp);
          auto h = mtlas.trace_shutter(Ray{{px, 0.f, 5.f}, {0.f, 0.f, -1.f}}, open_t, close_t, u);
          if (h)
            ++hits;
        }
        buf[x] = static_cast<float>(hits) / static_cast<float>(spp);
      }
    };
    if (threads <= 1) {
      worker(0, W);
    } else {
      std::vector<std::thread> pool;
      const int chunk = (W + threads - 1) / threads;
      for (int t = 0; t < threads; ++t) {
        const int b = t * chunk;
        const int e = std::min(W, b + chunk);
        if (b < e)
          pool.emplace_back(worker, b, e);
      }
      for (auto &th : pool)
        th.join();
    }
    return buf;
  };

  auto static_strip = trace_strip(1.f, 1.f, 1);
  auto blur_1t = trace_strip(0.f, 1.f, 1);
  auto blur_4t = trace_strip(0.f, 1.f, 4);

  // Bit-for-bit determinism across 1 vs 4 threads.
  for (int x = 0; x < W; ++x) {
    check(blur_1t[x] == blur_4t[x], "MotionTlas 1 vs 4 threads must be bit-for-bit deterministic");
  }
  int static_partial = 0, blur_partial = 0, static_nonzero = 0, blur_nonzero = 0;
  for (int x = 0; x < W; ++x) {
    if (static_strip[x] > 0.f)
      ++static_nonzero;
    if (blur_1t[x] > 0.f)
      ++blur_nonzero;
    if (static_strip[x] > 0.f && static_strip[x] < 1.f)
      ++static_partial;
    if (blur_1t[x] > 0.f && blur_1t[x] < 1.f)
      ++blur_partial;
  }
  check(blur_nonzero > static_nonzero && blur_partial > static_partial,
        "motion blur must widen footprint and produce partial coverage vs static shutter");
  std::cout << "PASS MotionTlas TRS/SLERP + swept AABB + determinism (static_cols="
            << static_nonzero << ", blur_cols=" << blur_nonzero << ")\n";
}

// ---------- 5. Adaptive Catmull-Clark Subdivision Tests ----------

void test_catmull_clark() {
  // Unit cube [-1,1]^3: exact Catmull-Clark limit position of corners is (0.5, 0.5, 0.5),
  // radius = 0.5 * sqrt(3) ~= 0.8660254 (error shrinks by 1/6 each subdivision level).
  deform::PolyMesh cube;
  cube.positions = {{-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1},
                    {-1, -1, 1},  {1, -1, 1},  {1, 1, 1},  {-1, 1, 1}};
  cube.faces = {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4},
                {3, 7, 6, 2}, {0, 4, 7, 3}, {1, 2, 6, 5}};
  const float expected_corner_r = 0.5f * std::sqrt(3.f);

  float prev_err = 1e9f;
  deform::PolyMesh cur = cube;
  for (int lvl = 1; lvl <= 4; ++lvl) {
    cur = deform::catmull_clark_step(cur);
    const double vol = cur.signed_volume();
    check(vol > 0.0, "Catmull-Clark cube must retain positive outward signed volume");
    // Corner vertex indices 0..7 converge monotonically toward expected_corner_r.
    float err = 0.f;
    for (int i = 0; i < 8; ++i)
      err = max(err, std::abs(length(cur.positions[i]) - expected_corner_r));
    check(err < prev_err, "Catmull-Clark corner radius must converge monotonically (lvl=" +
                              std::to_string(lvl) + " err=" + std::to_string(err) +
                              " prev=" + std::to_string(prev_err) + ")");
    prev_err = err;
  }
  check(prev_err < 1e-3f, "Catmull-Clark level 4 corner radius error must be < 1e-3");
  auto tri_mesh = cur.to_prisma_mesh(true);
  check(!tri_mesh->faces.empty() && cur.surface_area() > 0.0,
        "Catmull-Clark triangulated mesh has positive area");

  // Open planar grid with UVs: verify boundary preservation and UV range.
  deform::PolyMesh grid;
  grid.positions = {{0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {0, 1, 0}, {1, 1, 0},
                    {2, 1, 0}, {0, 2, 0}, {1, 2, 0}, {2, 2, 0}};
  grid.uvs = {{0, 0}, {0.5f, 0}, {1, 0}, {0, 0.5f}, {0.5f, 0.5f},
              {1, 0.5f}, {0, 1}, {0.5f, 1}, {1, 1}};
  grid.faces = {{0, 1, 4, 3}, {1, 2, 5, 4}, {3, 4, 7, 6}, {4, 5, 8, 7}};
  auto grid_sub = deform::subdivide_catmull_clark(grid, 2);
  check(grid_sub.has_uvs(), "Catmull-Clark preserves UVs");
  for (size_t i = 0; i < grid_sub.positions.size(); ++i) {
    check(near(grid_sub.positions[i].z, 0.f, 1e-5f), "planar grid stays flat");
    check(grid_sub.uvs[i].x >= -1e-4f && grid_sub.uvs[i].x <= 1.0001f &&
              grid_sub.uvs[i].y >= -1e-4f && grid_sub.uvs[i].y <= 1.0001f,
          "subdivided UVs stay in [0,1]");
  }

  // Adaptive subdivision on mixed flat + bumped patch: fewer faces than uniform level 2.
  deform::PolyMesh mixed = grid;
  mixed.positions[4].z = 1.0f; // Bump only center vertex -> left-bottom/top curved, outer edges flatter
  // Extend flat tail of 2 quads.
  mixed.positions.push_back({3, 0, 0}); // 9
  mixed.positions.push_back({3, 1, 0}); // 10
  mixed.positions.push_back({3, 2, 0}); // 11
  mixed.positions.push_back({4, 0, 0}); // 12
  mixed.positions.push_back({4, 1, 0}); // 13
  mixed.positions.push_back({4, 2, 0}); // 14
  mixed.uvs.resize(mixed.positions.size(), {0.f, 0.f});
  mixed.faces.push_back({2, 9, 10, 5});
  mixed.faces.push_back({5, 10, 11, 8});
  mixed.faces.push_back({9, 12, 13, 10});
  mixed.faces.push_back({10, 13, 14, 11});
  deform::SubdivStats stats;
  auto adap = deform::adaptive_subdivide(mixed, 0.08f, 2, &stats);
  auto unif = deform::subdivide_catmull_clark(mixed, 2);
  check(adap.faces.size() < unif.faces.size(),
        "adaptive subdivision should produce fewer faces than uniform refinement");
  check(adap.to_prisma_mesh(true)->faces.size() > mixed.faces.size(),
        "adaptive subdivision still refines curved region");
  std::cout << "PASS Catmull-Clark convergence (corner_err=" << prev_err
            << ", adaptive_faces=" << adap.faces.size() << " < uniform=" << unif.faces.size()
            << ")\n";
}

// ---------- 6. Official glTF Fixture Verification (via PRMW stream) ----------

void verify_deform_blas_parity(const deform::DeformWorkspace &ws, const std::string &label) {
  const Box b = ws.blas().local_bounds();
  const V center = (b.lo + b.hi) * 0.5f;
  const V ext = vmax(b.hi - b.lo, V(0.5f));
  std::mt19937 rng(777u);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  float max_t_err = 0.f;
  int hits = 0;
  for (int i = 0; i < 400; ++i) {
    V target = center + V{u(rng) * ext.x * 0.5f, u(rng) * ext.y * 0.5f, u(rng) * ext.z * 0.5f};
    V dir = unit(V{u(rng), u(rng), u(rng)});
    Ray q{target - dir * (length(ext) * 1.5f + 1.f), dir};
    Hit hb = ws.blas().trace(q);
    Hit hbf = ws.trace_brute_force(q);
    const bool b_hit = hb.id >= 0;
    const bool bf_hit = hbf.id >= 0;
    check(b_hit == bf_hit, label + ": Blas::refit hit/miss disagrees with brute-force");
    if (b_hit) {
      ++hits;
      const float err = std::abs(hb.t - hbf.t);
      max_t_err = max(max_t_err, err);
    }
  }
  check(hits > 0, label + ": expected non-zero ray hits on deformed mesh");
  check(max_t_err < 1e-4f, label + ": max_t_err=" + std::to_string(max_t_err) + " >= 1e-4");
}

void test_gltf_rigged(const std::string &prmw_path) {
  std::ifstream in(prmw_path, std::ios::binary);
  check(static_cast<bool>(in), "cannot open RiggedSimple PRMW: " + prmw_path);
  scene::Scene sc;
  (void)wire::read_scene_stream(in, sc);
  check(!sc.geometries().empty() && !sc.instances().empty() && !sc.skeletons().empty() &&
            !sc.animations().empty(),
        "RiggedSimple PRMW missing skeleton/animation data");

  const auto &inst = sc.instances().items().front();
  const auto *geo = sc.geometry(inst.geometry_id);
  const auto *skel = sc.skeleton(inst.skeleton_id);
  const auto &clip = sc.animations().items().front();
  check(geo && skel && !geo->skin_weights.empty(), "RiggedSimple missing skin_weights");

  deform::DeformWorkspace ws;
  ws.init(*geo);
  const Vertex *ptr0 = ws.points_data_ptr();
  deform::ClipEvalResult scratch;

  ws.update_from_clip(clip, 0.f, inst.id, skel, scratch);
  std::vector<V> frame0;
  for (const auto &v : ws.mesh()->points)
    frame0.push_back(v.p);

  float max_disp = 0.f;
  for (int f = 1; f <= 4; ++f) {
    const float t = clip.duration * (static_cast<float>(f) / 5.f);
    ws.update_from_clip(clip, t, inst.id, skel, scratch);
    check(ws.points_data_ptr() == ptr0, "RiggedSimple must reuse vertex buffer without realloc");
    check(ws.build_count() == 1, "RiggedSimple must not rebuild BLAS per frame");
    check(ws.refit_count() == static_cast<size_t>(f + 1), "RiggedSimple refit_count increments");
    for (size_t i = 0; i < frame0.size(); ++i)
      max_disp = max(max_disp, length(ws.mesh()->points[i].p - frame0[i]));
    verify_deform_blas_parity(ws, "RiggedSimple");
  }
  check(max_disp > 1e-2f, "RiggedSimple vertices must deform non-trivially over animation");
  std::cout << "PASS RiggedSimple.glb PRMW -> skinning + Blas::refit parity (max_disp=" << max_disp
            << ")\n";
}

void test_gltf_morph(const std::string &prmw_path) {
  std::ifstream in(prmw_path, std::ios::binary);
  check(static_cast<bool>(in), "cannot open SimpleMorph PRMW: " + prmw_path);
  scene::Scene sc;
  (void)wire::read_scene_stream(in, sc);
  check(!sc.geometries().empty() && !sc.instances().empty() && !sc.animations().empty(),
        "SimpleMorph PRMW missing animation data");

  const auto &inst = sc.instances().items().front();
  const auto *geo = sc.geometry(inst.geometry_id);
  const auto &clip = sc.animations().items().front();
  check(geo && !geo->morph_targets.empty(), "SimpleMorph missing morph targets");

  deform::DeformWorkspace ws;
  ws.init(*geo);
  const Vertex *ptr0 = ws.points_data_ptr();
  deform::ClipEvalResult scratch;

  ws.update_from_clip(clip, 0.f, inst.id, nullptr, scratch, true, &inst.morph_weights);
  std::vector<V> frame0;
  for (const auto &v : ws.mesh()->points)
    frame0.push_back(v.p);

  float max_disp = 0.f;
  for (float t : {1.f, 2.f, 3.f}) {
    ws.update_from_clip(clip, t, inst.id, nullptr, scratch, true, &inst.morph_weights);
    check(ws.points_data_ptr() == ptr0, "SimpleMorph must reuse vertex buffer without realloc");
    check(ws.build_count() == 1, "SimpleMorph must not rebuild BLAS per frame");
    for (size_t i = 0; i < frame0.size(); ++i)
      max_disp = max(max_disp, length(ws.mesh()->points[i].p - frame0[i]));
    verify_deform_blas_parity(ws, "SimpleMorph");
  }
  check(max_disp > 1e-2f, "SimpleMorph vertices must deform non-trivially over animation");
  std::cout << "PASS SimpleMorph.gltf PRMW -> morph + Blas::refit parity (max_disp=" << max_disp
            << ")\n";
}

} // namespace

int main(int argc, char **argv) {
  std::string rigged_prmw, morph_prmw;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--gltf-rigged" && i + 1 < argc)
      rigged_prmw = argv[++i];
    else if (arg == "--gltf-morph" && i + 1 < argc)
      morph_prmw = argv[++i];
  }

  if (rigged_prmw.empty() && morph_prmw.empty()) {
    test_linear_and_cubic_curves();
    test_hair_bsdf_white_furnace_and_melanin();
    test_animation_and_trs();
    test_motion_blur_tlas();
    test_catmull_clark();
    std::cout << "ALL geoanim unit tests passed\n";
    return 0;
  }

  if (!rigged_prmw.empty())
    test_gltf_rigged(rigged_prmw);
  if (!morph_prmw.empty())
    test_gltf_morph(morph_prmw);
  return 0;
}
