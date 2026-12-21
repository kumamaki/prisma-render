#include "prisma/accel.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

using namespace prisma;

namespace {

int g_failures = 0;

void check(bool cond, const char *expr, int line) {
  if (!cond) {
    std::cerr << "FAIL line " << line << ": " << expr << "\n";
    ++g_failures;
  }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

bool near_f(float a, float b, float tol = 1e-4f) {
  return std::abs(a - b) <= tol;
}

bool near_v(V a, V b, float tol = 1e-4f) {
  return length(a - b) <= tol;
}

scene::Quat quat_from_axis_angle(V axis, float angle_rad) {
  axis = unit(axis);
  const float half = angle_rad * 0.5f;
  const float s = std::sin(half);
  return scene::normalize({axis.x * s, axis.y * s, axis.z * s, std::cos(half)});
}

// Builds a closed beveled box-like torus mesh with exact smooth outward normals.
std::shared_ptr<Mesh> make_torus_mesh(int major_seg = 12, int minor_seg = 8,
                                      float major_r = 0.7f, float minor_r = 0.25f,
                                      Kind kind = Solid) {
  auto m = std::make_shared<Mesh>();
  for (int i = 0; i < major_seg; ++i) {
    const float u = tau * float(i) / float(major_seg);
    const float cu = std::cos(u), su = std::sin(u);
    for (int j = 0; j < minor_seg; ++j) {
      const float v = tau * float(j) / float(minor_seg);
      const float cv = std::cos(v), sv = std::sin(v);
      const float r = major_r + minor_r * cv;
      const V p{r * cu, minor_r * sv, r * su};
      const V n = unit(V{cv * cu, sv, cv * su});
      m->put(Vertex(p, n, p));
    }
  }
  for (int i = 0; i < major_seg; ++i) {
    const int ni = (i + 1) % major_seg;
    for (int j = 0; j < minor_seg; ++j) {
      const int nj = (j + 1) % minor_seg;
      const int a = i * minor_seg + j;
      const int b = ni * minor_seg + j;
      const int c = ni * minor_seg + nj;
      const int d = i * minor_seg + nj;
      m->quad(a, d, c, b, kind);
    }
  }
  m->build();
  return m;
}

// Builds a simple asymmetric tetrahedron-like prism with flat normals so winding & scale are clear.
std::shared_ptr<Mesh> make_box_mesh(V half = {0.5f, 0.5f, 0.5f}, Kind kind = Solid) {
  auto m = std::make_shared<Mesh>();
  auto add_quad = [&](V a, V b, V c, V d, V n) {
    int i0 = m->put(Vertex(a, n));
    int i1 = m->put(Vertex(b, n));
    int i2 = m->put(Vertex(c, n));
    int i3 = m->put(Vertex(d, n));
    m->quad(i0, i1, i2, i3, kind);
  };
  const float x = half.x, y = half.y, z = half.z;
  add_quad({x, -y, -z}, {x, y, -z}, {x, y, z}, {x, -y, z}, {1, 0, 0});
  add_quad({-x, -y, z}, {-x, y, z}, {-x, y, -z}, {-x, -y, -z}, {-1, 0, 0});
  add_quad({-x, y, -z}, {-x, y, z}, {x, y, z}, {x, y, -z}, {0, 1, 0});
  add_quad({-x, -y, z}, {-x, -y, -z}, {x, -y, -z}, {x, -y, z}, {0, -1, 0});
  add_quad({-x, -y, z}, {x, -y, z}, {x, y, z}, {-x, y, z}, {0, 0, 1});
  add_quad({x, -y, -z}, {-x, -y, -z}, {-x, y, -z}, {x, y, -z}, {0, 0, -1});
  m->build();
  return m;
}

// Flattens a set of instances referencing a shared mesh into a single world-space Mesh.
std::shared_ptr<Mesh> flatten_scene(const scene::Scene &sc) {
  auto flat = std::make_shared<Mesh>();
  for (const auto &inst : sc.instances()) {
    if (!inst.visible)
      continue;
    const auto *geo = sc.geometry(inst.geometry_id);
    if (!geo || !geo->mesh)
      continue;
    const bool mirrored = accel::upper3x3_det(inst.transform) < 0.f;
    const auto &src = *geo->mesh;
    const int base = int(flat->points.size());
    for (const auto &v : src.points) {
      V wp = inst.transform.transform_point(v.p);
      // Keep unnormalized so Mesh::normal() interpolates linearly before normalizing,
      // matching normal_matrix * interp(local_n) under non-uniform scale.
      V wn = dot(v.n, v.n) > 1e-12f ? inst.normal_matrix.transform_vector(v.n) : V{};
      flat->put(Vertex(wp, wn, v.local, v.attr));
    }
    for (const auto &f : src.faces) {
      if (mirrored)
        flat->face(base + f.a, base + f.c, base + f.b, f.kind);
      else
        flat->face(base + f.a, base + f.b, base + f.c, f.kind);
    }
  }
  flat->build();
  return flat;
}

// Reference stackless traversal of packed GpuBvhNode to confirm WGSL common.wgsl compatibility.
std::vector<uint32_t> stackless_collect_leaf_instances(
    const std::vector<abi::GpuBvhNode> &nodes, const Box &query_box) {
  std::vector<uint32_t> out;
  uint32_t i = 0;
  while (i < nodes.size()) {
    const auto &n = nodes[i];
    const bool overlap = (n.lo[0] <= query_box.hi.x && n.hi[0] >= query_box.lo.x) &&
                         (n.lo[1] <= query_box.hi.y && n.hi[1] >= query_box.lo.y) &&
                         (n.lo[2] <= query_box.hi.z && n.hi[2] >= query_box.lo.z);
    if (!overlap) {
      i = (n.count == 0u) ? n.first : (i + 1u);
      continue;
    }
    ++i;
    for (uint32_t j = 0; j < n.count; ++j)
      out.push_back(n.first + j);
  }
  return out;
}

void test_blas_zero_copy_and_const_wrap() {
  std::shared_ptr<Mesh> mutable_mesh = make_torus_mesh(12, 8);
  std::shared_ptr<const Mesh> const_mesh = mutable_mesh;
  const size_t expected_tris = const_mesh->faces.size();

  accel::Blas cblas(const_mesh, 7, 1);
  CHECK(cblas.is_built());
  CHECK(cblas.mesh().get() == const_mesh.get());
  CHECK(cblas.unique_triangles() == expected_tris);
  CHECK(cblas.geometry_id() == 7);
  cblas.build(); // validates cached bounds without copying triangles
  CHECK(cblas.unique_triangles() == expected_tris);

  auto hdr = cblas.pack_header(10, 20, 30);
  CHECK(hdr.meta[0] == 0u); // BLAS level
  CHECK(hdr.meta[1] == 7u);
  CHECK(hdr.counts[0] == 10u);
  CHECK(hdr.counts[1] == 20u);
  CHECK(hdr.counts[2] == 30u);
  CHECK(hdr.counts[3] == expected_tris);

  // Mutable BLAS refits in-place after vertex translation without copying triangles.
  auto def_mesh = make_box_mesh({0.5f, 0.5f, 0.5f});
  accel::Blas mblas(def_mesh, 9, 1);
  mblas.build();
  const Box before = mblas.local_bounds();
  for (auto &v : def_mesh->points)
    v.p += V{3.f, 0.f, 0.f};
  mblas.refit();
  const Box after = mblas.local_bounds();
  CHECK(near_f(after.lo.x, before.lo.x + 3.f, 1e-4f));
  CHECK(near_f(after.hi.x, before.hi.x + 3.f, 1e-4f));
}

void test_parity_with_flattened_mesh() {
  auto shared = make_torus_mesh(14, 10, 0.8f, 0.25f);
  scene::Scene sc;
  scene::Geometry geo;
  geo.name = "torus";
  geo.mesh = shared;
  geo.compute_local_bounds();
  const auto gid = sc.upsert_geometry(std::move(geo)).id;

  struct XformSpec {
    V pos;
    scene::Quat rot;
    V scale;
  };
  const std::vector<XformSpec> specs = {
      {{0.f, 0.f, 0.f}, {0, 0, 0, 1}, {1.f, 1.f, 1.f}},
      {{2.5f, 0.4f, -1.2f}, quat_from_axis_angle({1, 2, 0.5f}, 0.9f), {1.5f, 0.6f, 2.2f}},
      {{-2.8f, -0.7f, 1.1f}, quat_from_axis_angle({0, 1, -1}, 1.7f), {0.7f, 1.9f, 0.8f}},
      {{0.3f, 2.2f, 2.4f}, quat_from_axis_angle({1, -0.5f, 1}, 2.1f), {1.3f, 0.8f, 0.5f}},
      {{-1.4f, 1.5f, -2.5f}, quat_from_axis_angle({0.2f, 0.8f, 0.3f}, 0.4f), {0.9f, 1.4f, 1.7f}},
  };

  for (size_t i = 0; i < specs.size(); ++i) {
    scene::Instance inst;
    inst.geometry_id = gid;
    inst.material_id = uint32_t(i + 10);
    inst.set_transform(scene::Mat4::from_trs(specs[i].pos, specs[i].rot, specs[i].scale), false);
    sc.upsert_instance(std::move(inst));
  }

  auto flat = flatten_scene(sc);
  accel::Tlas tlas;
  auto stats = tlas.sync(sc);
  CHECK(stats.mode == accel::SyncMode::Rebuild);
  CHECK(stats.unique_triangles == shared->faces.size());
  CHECK(stats.instanced_triangles == specs.size() * shared->faces.size());

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-4.5f, 4.5f);
  int matched_hits = 0;
  int matched_misses = 0;
  float max_t_err = 0.f;
  float max_p_err = 0.f;
  float max_n_err = 0.f;

  for (int i = 0; i < 600; ++i) {
    V origin{dist(rng), dist(rng), dist(rng)};
    V target{dist(rng) * 0.4f, dist(rng) * 0.4f, dist(rng) * 0.4f};
    // Intentionally test both unit and non-unit ray directions.
    V dir = (i % 3 == 0) ? (target - origin) : unit(target - origin);
    Ray ray{origin, dir};
    const float tmax = (i % 5 == 0) ? 1.8f : 1e6f;

    Hit fh = flat->trace<false>(ray, visible, tmax);
    accel::InstanceHit th = tlas.trace(ray, 0xFFFFFFFFu, visible, tmax);

    const bool f_hit = fh.id >= 0;
    const bool t_hit = bool(th);
    if (f_hit != t_hit) {
      CHECK(f_hit == t_hit);
      continue;
    }
    if (!f_hit) {
      ++matched_misses;
      CHECK(!tlas.trace_any(ray, 0xFFFFFFFFu, visible, tmax));
      continue;
    }
    ++matched_hits;
    const V fp = ray.at(fh.t);
    const V fn = flat->normal(fh);
    const V fg = flat->geometricNormal(fh);
    max_t_err = std::max(max_t_err, std::abs(th.t - fh.t));
    max_p_err = std::max(max_p_err, length(th.world_pos - fp));
    max_n_err = std::max(max_n_err, length(th.world_normal - fn));
    max_n_err = std::max(max_n_err, length(th.geo_normal - fg));

    CHECK(near_f(th.t, fh.t, 1e-4f));
    CHECK(near_v(th.world_pos, fp, 1e-4f));
    CHECK(near_v(th.world_normal, fn, 1e-4f));
    CHECK(near_v(th.geo_normal, fg, 1e-4f));
    CHECK(tlas.trace_any(ray, 0xFFFFFFFFu, visible, tmax));
    // Verify truncated tmax shadow query does not report occlusion before hit.
    if (th.t > 0.05f)
      CHECK(!tlas.trace_any(ray, 0xFFFFFFFFu, visible, th.t * 0.5f));
  }
  CHECK(matched_hits > 50);
  CHECK(matched_misses > 50);
  std::cout << "  parity: hits=" << matched_hits << " misses=" << matched_misses
            << " max_t_err=" << max_t_err << " max_p_err=" << max_p_err
            << " max_n_err=" << max_n_err << "\n";
}

void test_10k_instances_no_duplication() {
  auto shared = make_torus_mesh(16, 12); // 384 triangles
  const size_t tris = shared->faces.size();
  CHECK(tris == 384u);

  scene::Scene sc;
  scene::Geometry geo;
  geo.name = "shared_torus";
  geo.mesh = shared;
  geo.compute_local_bounds();
  const auto gid = sc.upsert_geometry(std::move(geo)).id;

  constexpr size_t N = 10000;
  sc.reserve_instances(N);
  for (size_t i = 0; i < N; ++i) {
    const int x = int(i % 25);
    const int y = int((i / 25) % 20);
    const int z = int(i / 500);
    scene::Instance inst;
    inst.geometry_id = gid;
    inst.set_transform(scene::Mat4::from_trs({x * 3.f, y * 3.f, z * 3.f},
                                             quat_from_axis_angle({0, 1, 0}, float(i) * 0.07f),
                                             {1.f, 1.f, 1.f}),
                       false);
    sc.upsert_instance(std::move(inst));
  }

  accel::Tlas tlas;
  auto stats = tlas.sync(sc);
  CHECK(stats.mode == accel::SyncMode::Rebuild);
  CHECK(tlas.blas_count() == 1u);
  CHECK(tlas.instance_count() == N);
  CHECK(tlas.unique_triangles() == tris);
  CHECK(tlas.instanced_triangles() == N * tris);
  CHECK(sc.total_unique_triangles() == tris);
  CHECK(sc.total_instanced_triangles() == N * tris);
  CHECK(tlas.find_blas(gid)->mesh().get() == shared.get());

  // Probe center of instance (12, 10, 10) -> should hit torus rim.
  const V target{12 * 3.f + 0.7f, 10 * 3.f, 10 * 3.f};
  Ray ray{target + V{0.f, 2.f, 0.f}, {0.f, -1.f, 0.f}};
  auto hit = tlas.trace(ray);
  CHECK(bool(hit));
  CHECK(hit.geometry_id == gid);
  CHECK(near_f(length(hit.world_normal), 1.f, 1e-4f));
  std::cout << "  10k instancing: unique_tris=" << tlas.unique_triangles()
            << " instanced_tris=" << tlas.instanced_triangles()
            << " nodes=" << tlas.node_count() << " sah_cost=" << tlas.sah_cost() << "\n";
}

void test_reuse_refit_and_sah_rebuild() {
  auto shared = make_box_mesh({0.4f, 0.4f, 0.4f});
  scene::Scene sc;
  scene::Geometry geo;
  geo.name = "box";
  geo.mesh = shared;
  geo.compute_local_bounds();
  const auto gid = sc.upsert_geometry(std::move(geo)).id;

  constexpr size_t N = 512;
  std::vector<scene::InstanceId> ids;
  ids.reserve(N);
  sc.reserve_instances(N);
  for (size_t i = 0; i < N; ++i) {
    const int x = int(i % 8);
    const int y = int((i / 8) % 8);
    const int z = int(i / 64);
    scene::Instance inst;
    inst.geometry_id = gid;
    inst.set_transform(scene::Mat4::from_trs({x * 2.f, y * 2.f, z * 2.f}, {}, {1.f, 1.f, 1.f}),
                       false);
    ids.push_back(sc.upsert_instance(std::move(inst)).id);
  }

  accel::Tlas tlas;
  auto s_build = tlas.sync(sc);
  CHECK(s_build.mode == accel::SyncMode::Rebuild);
  const float baseline = tlas.baseline_sah_cost();
  CHECK(baseline > 0.f);

  // 1) Reuse when nothing changed.
  sc.clear_dirty();
  auto s_reuse = tlas.sync(sc);
  CHECK(s_reuse.mode == accel::SyncMode::Reuse);
  CHECK(s_reuse.updated_instances == 0u);
  CHECK(s_reuse.refitted_nodes == 0u);

  // Also Reuse when only a camera changes (without clear_dirty).
  scene::Camera cam;
  cam.set_pose({0, 5, 20}, {7, 7, 7});
  sc.upsert_camera(cam);
  auto s_reuse_cam = tlas.sync(sc);
  CHECK(s_reuse_cam.mode == accel::SyncMode::Reuse);

  // 2) Selective Refit when moving 1% (~5 instances) slightly.
  for (size_t i = 0; i < 5; ++i) {
    auto *inst = sc.instance(ids[i]);
    V p{inst->transform.at(0, 3) + 0.1f, inst->transform.at(1, 3), inst->transform.at(2, 3)};
    sc.set_instance_transform(ids[i], scene::Mat4::from_trs(p, {}, {1.f, 1.f, 1.f}));
  }
  auto s_refit = tlas.sync(sc);
  CHECK(s_refit.mode == accel::SyncMode::Refit);
  CHECK(s_refit.updated_instances == 5u);
  CHECK(s_refit.refitted_nodes > 0u);
  CHECK(s_refit.refitted_nodes < tlas.node_count());

  // Subsequent sync without changes -> Reuse again (even without clear_dirty).
  auto s_reuse2 = tlas.sync(sc);
  CHECK(s_reuse2.mode == accel::SyncMode::Reuse);

  // 3) Force severe SAH degradation by randomly permuting half the instances across the grid.
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> pos_dist(0.f, 14.f);
  for (size_t i = 0; i < N; i += 2) {
    sc.set_instance_transform(
        ids[i], scene::Mat4::from_trs({pos_dist(rng), pos_dist(rng), pos_dist(rng)}, {}, {1.f}));
  }
  accel::SyncOptions opts;
  opts.sah_rebuild_threshold = 1.35f;
  auto s_rebuild = tlas.sync(sc, opts);
  CHECK(s_rebuild.mode == accel::SyncMode::Rebuild);
  CHECK(s_rebuild.pre_rebuild_sah_ratio > opts.sah_rebuild_threshold);
  CHECK(s_rebuild.sah_cost < baseline * s_rebuild.pre_rebuild_sah_ratio);
  CHECK(near_f(s_rebuild.sah_ratio, 1.f, 1e-4f));

  // Verify ray-hit parity against flattened world mesh after automatic SAH rebuild.
  auto flat_after = flatten_scene(sc);
  int rebuild_hits = 0;
  for (int i = 0; i < 64; ++i) {
    V origin{pos_dist(rng), pos_dist(rng), 20.f};
    Ray ray{origin, {0.f, 0.f, -1.f}};
    Hit fh = flat_after->trace<false>(ray, visible, 1e6f);
    accel::InstanceHit th = tlas.trace(ray);
    CHECK((fh.id >= 0) == bool(th));
    if (fh.id >= 0 && th) {
      ++rebuild_hits;
      CHECK(near_f(th.t, fh.t, 1e-4f));
      CHECK(near_v(th.world_pos, ray.at(fh.t), 1e-4f));
      CHECK(near_v(th.world_normal, flat_after->normal(fh), 1e-4f));
    }
  }
  CHECK(rebuild_hits > 10);

  std::cout << "  sync lifecycle: baseline_sah=" << baseline
            << " refit_nodes=" << s_refit.refitted_nodes << "/" << tlas.node_count()
            << " pre_rebuild_ratio=" << s_rebuild.pre_rebuild_sah_ratio
            << " post_rebuild_sah=" << s_rebuild.sah_cost
            << " rebuild_parity_hits=" << rebuild_hits << "\n";
}

void test_mask_visibility_mirror_and_gpu_abi() {
  auto shared = make_box_mesh({0.5f, 0.5f, 0.5f});
  scene::Scene sc;
  scene::Geometry geo;
  geo.name = "cube";
  geo.mesh = shared;
  geo.compute_local_bounds();
  const auto gid = sc.upsert_geometry(std::move(geo)).id;

  // Instance A: mask 0x1, visible, at origin
  scene::Instance a;
  a.geometry_id = gid;
  a.ray_mask = 0x1u;
  a.visible = true;
  a.set_transform(scene::Mat4::from_trs({0.f, 0.f, 0.f}, {}, {1.f, 1.f, 1.f}), false);
  const auto id_a = sc.upsert_instance(std::move(a)).id;

  // Instance B: mask 0x2, visible, at z = +2 (in front of A along -Z)
  scene::Instance b;
  b.geometry_id = gid;
  b.ray_mask = 0x2u;
  b.visible = true;
  b.set_transform(scene::Mat4::from_trs({0.f, 0.f, 2.f}, {}, {1.f, 1.f, 1.f}), false);
  const auto id_b = sc.upsert_instance(std::move(b)).id;

  // Instance C: negative/mirror scale (-2, 1, 1) at x = 5
  scene::Instance c;
  c.geometry_id = gid;
  c.ray_mask = 0x4u;
  c.visible = true;
  c.set_transform(scene::Mat4::from_trs({5.f, 0.f, 0.f}, {}, {-2.f, 1.f, 1.f}), false);
  const auto id_c = sc.upsert_instance(std::move(c)).id;

  accel::Tlas tlas;
  (void)tlas.sync(sc);

  Ray front{V{0.f, 0.f, 5.f}, V{0.f, 0.f, -1.f}};
  // Mask all -> hits B at z = 2.5 (t = 2.5)
  auto h_all = tlas.trace(front, 0xFFFFFFFFu);
  CHECK(bool(h_all) && h_all.instance_id == id_b);
  CHECK(near_f(h_all.t, 2.5f, 1e-4f));

  // Mask 0x1 -> skips B, hits A at z = 0.5 (t = 4.5)
  auto h_a = tlas.trace(front, 0x1u);
  CHECK(bool(h_a) && h_a.instance_id == id_a);
  CHECK(near_f(h_a.t, 4.5f, 1e-4f));
  CHECK(!tlas.trace_any(front, 0x8u));

  // Negative/mirror scale normal must point outward (+Z for front face, +X for right face).
  auto h_m_z = tlas.trace(Ray{V{5.f, 0.f, 3.f}, V{0.f, 0.f, -1.f}}, 0x4u);
  CHECK(bool(h_m_z) && h_m_z.instance_id == id_c);
  CHECK(h_m_z.mirrored);
  CHECK(near_v(h_m_z.world_normal, V{0.f, 0.f, 1.f}, 1e-4f));
  CHECK(near_v(h_m_z.geo_normal, V{0.f, 0.f, 1.f}, 1e-4f));

  auto h_m_x = tlas.trace(Ray{V{8.f, 0.f, 0.f}, V{-1.f, 0.f, 0.f}}, 0x4u);
  CHECK(bool(h_m_x) && h_m_x.instance_id == id_c);
  CHECK(h_m_x.mirrored);
  CHECK(near_v(h_m_x.world_normal, V{1.f, 0.f, 0.f}, 1e-4f));
  CHECK(near_v(h_m_x.geo_normal, V{1.f, 0.f, 0.f}, 1e-4f));

  // Hide B via visible=false + refit -> full mask ray now hits A!
  {
    scene::Instance updated_b = *sc.instance(id_b);
    updated_b.visible = false;
    sc.upsert_instance(std::move(updated_b));
  }
  auto s_hide = tlas.sync(sc);
  CHECK(s_hide.mode == accel::SyncMode::Refit);
  CHECK(s_hide.instanced_triangles == 2u * shared->faces.size());
  auto h_after_hide = tlas.trace(front, 0xFFFFFFFFu);
  CHECK(bool(h_after_hide) && h_after_hide.instance_id == id_a);

  // GPU ABI packing check
  auto nodes = tlas.pack_tlas_nodes();
  auto hdr = tlas.pack_tlas_header(4u, 8u, 42u);
  auto packed_insts = tlas.pack_instances();
  CHECK(hdr.meta[0] == 1u); // TLAS level
  CHECK(hdr.meta[1] == 42u);
  CHECK(hdr.counts[0] == 4u);
  CHECK(hdr.counts[1] == nodes.size());
  CHECK(hdr.counts[2] == 8u);
  CHECK(hdr.counts[3] == 3u);
  CHECK(packed_insts.size() == 3u);

  // Verify stackless traversal finds instance C inside query box around x=5.
  auto found = stackless_collect_leaf_instances(nodes, Box{{4.5f, -0.1f, -0.1f}, {5.5f, 0.1f, 0.1f}});
  bool found_c = false;
  for (uint32_t idx : found) {
    if (packed_insts[idx].ids[0] == id_c)
      found_c = true;
  }
  CHECK(found_c);

  // Empty scene safety
  scene::Scene empty_sc;
  accel::Tlas empty_tlas;
  auto s_empty = empty_tlas.sync(empty_sc);
  CHECK(s_empty.mode == accel::SyncMode::Rebuild);
  CHECK(!empty_tlas.trace(front));
  CHECK(!empty_tlas.trace_any(front));
  CHECK(empty_tlas.pack_tlas_nodes().empty());
  CHECK(empty_tlas.pack_tlas_header().meta[0] == 1u);
}

void test_geometry_refit_propagates_to_tlas() {
  auto mesh = make_box_mesh({0.5f, 0.5f, 0.5f});
  scene::Scene sc;
  scene::Geometry geo;
  geo.name = "dynamic_box";
  geo.mesh = mesh;
  geo.compute_local_bounds();
  const auto gid = sc.upsert_geometry(std::move(geo)).id;

  scene::Instance inst;
  inst.geometry_id = gid;
  inst.set_transform(scene::Mat4::identity(), false);
  sc.upsert_instance(std::move(inst));

  accel::Tlas tlas;
  (void)tlas.sync(sc);
  CHECK(bool(tlas.trace(Ray{{0, 0, 3}, {0, 0, -1}})));
  CHECK(!tlas.trace(Ray{{10, 0, 3}, {0, 0, -1}}));

  // Deform shared mesh vertices and bump geometry version.
  for (auto &v : mesh->points)
    v.p += V{10.f, 0.f, 0.f};
  scene::Geometry updated_geo = *sc.geometry(gid);
  updated_geo.compute_local_bounds();
  sc.upsert_geometry(std::move(updated_geo));

  auto s_refit = tlas.sync(sc);
  CHECK(s_refit.mode == accel::SyncMode::Refit);
  CHECK(!tlas.trace(Ray{{0, 0, 3}, {0, 0, -1}}));
  CHECK(bool(tlas.trace(Ray{{10, 0, 3}, {0, 0, -1}})));
}

} // namespace

int main() {
  std::cout << "[test-accel]\n";
  test_blas_zero_copy_and_const_wrap();
  test_parity_with_flattened_mesh();
  test_10k_instances_no_duplication();
  test_reuse_refit_and_sah_rebuild();
  test_mask_visibility_mirror_and_gpu_abi();
  test_geometry_refit_propagates_to_tlas();
  if (g_failures != 0) {
    std::cerr << "FAIL (" << g_failures << " assertions failed)\n";
    return 1;
  }
  std::cout << "PASS all scene-accel tests\n";
  return 0;
}
