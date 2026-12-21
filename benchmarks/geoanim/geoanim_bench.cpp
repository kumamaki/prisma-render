#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <prisma/curves.hpp>
#include <prisma/deform.hpp>
#include <prisma/wire_scene.hpp>
#include <random>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <vector>

using namespace prisma;
using Clock = std::chrono::steady_clock;

namespace {

double elapsed_ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

double read_proc_mib(const char *prefix) {
  std::ifstream in("/proc/self/status");
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind(prefix, 0) == 0) {
      std::istringstream iss(line.substr(std::char_traits<char>::length(prefix)));
      double kb = 0.0;
      if (iss >> kb)
        return kb / 1024.0;
    }
  }
  return 0.0;
}

double current_rss_mib() {
  double r = read_proc_mib("VmRSS:");
  if (r > 0.0)
    return r;
  struct rusage ru{};
  return getrusage(RUSAGE_SELF, &ru) == 0 ? double(ru.ru_maxrss) / 1024.0 : 0.0;
}

double peak_rss_mib() {
  double r = read_proc_mib("VmHWM:");
  if (r > 0.0)
    return r;
  struct rusage ru{};
  return getrusage(RUSAGE_SELF, &ru) == 0 ? double(ru.ru_maxrss) / 1024.0 : 0.0;
}

double pct(std::vector<double> vals, double p) {
  if (vals.empty())
    return 0.0;
  std::sort(vals.begin(), vals.end());
  const double idx = (p / 100.0) * double(vals.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(idx));
  const size_t hi = static_cast<size_t>(std::ceil(idx));
  return vals[lo] * (1.0 - (idx - double(lo))) + vals[hi] * (idx - double(lo));
}

scene::Quat quat_axis_angle(V axis, float angle_rad) {
  axis = unit(axis);
  const float h = 0.5f * angle_rad;
  return scene::normalize({axis.x * std::sin(h), axis.y * std::sin(h), axis.z * std::sin(h),
                           std::cos(h)});
}

std::shared_ptr<scene::CurveSet> generate_hair_cap(size_t strands, size_t pts_per_strand,
                                                   uint32_t degree) {
  auto cs = std::make_shared<scene::CurveSet>();
  cs->degree = degree;
  cs->control_points.reserve(strands * pts_per_strand);
  cs->radii.reserve(strands * pts_per_strand);
  cs->curve_offsets.reserve(strands + 1);
  cs->curve_offsets.push_back(0);

  std::mt19937 rng(20261221u);
  std::uniform_real_distribution<float> u01(0.f, 1.f);
  std::uniform_real_distribution<float> u11(-1.f, 1.f);
  const float head_r = 0.10f;

  for (size_t s = 0; s < strands; ++s) {
    // Distribute roots over upper hemisphere cap.
    const float cos_t = 0.15f + 0.85f * u01(rng);
    const float sin_t = std::sqrt(max(0.f, 1.f - cos_t * cos_t));
    const float phi = tau * u01(rng);
    V n{sin_t * std::cos(phi), cos_t, sin_t * std::sin(phi)};
    V root = n * head_r;
    V gravity{0.f, -1.f, 0.f};
    V dir = unit(n * 0.65f + gravity * 0.35f + V{u11(rng) * 0.25f, 0.f, u11(rng) * 0.25f});
    const float seg_len = 0.018f + 0.010f * u01(rng);
    const float base_r = 0.00045f + 0.00035f * u01(rng);
    const float phase = tau * u01(rng);
    V p = root;
    for (size_t k = 0; k < pts_per_strand; ++k) {
      const float t = static_cast<float>(k) / static_cast<float>(pts_per_strand - 1);
      const float curl = 0.002f * std::sin(phase + t * 5.f);
      cs->control_points.push_back(p + V{curl, 0.f, -curl});
      cs->radii.push_back(base_r * (1.f - 0.7f * t * t));
      dir = unit(dir + gravity * 0.22f);
      p += dir * seg_len;
    }
    cs->curve_offsets.push_back(static_cast<uint32_t>(cs->control_points.size()));
  }
  return cs;
}

double bench_deform_file(const std::string &path, bool use_skeleton, int warmup, int iters,
                         double &p95_out, size_t &verts_out, size_t &tris_out,
                         float &max_disp_out, double &max_t_err_out, bool &ptr_stable_out) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("cannot open PRMW: " + path);
  scene::Scene sc;
  (void)wire::read_scene_stream(in, sc);
  const auto &inst = sc.instances().items().front();
  const auto *geo = sc.geometry(inst.geometry_id);
  const auto *skel = use_skeleton ? sc.skeleton(inst.skeleton_id) : nullptr;
  const auto &clip = sc.animations().items().front();

  deform::DeformWorkspace ws;
  ws.init(*geo);
  verts_out = ws.mesh()->points.size();
  tris_out = ws.mesh()->faces.size();
  const Vertex *ptr0 = ws.points_data_ptr();
  deform::ClipEvalResult scratch;

  ws.update_from_clip(clip, 0.f, inst.id, skel, scratch, true,
                      use_skeleton ? nullptr : &inst.morph_weights);
  std::vector<V> f0;
  f0.reserve(verts_out);
  for (const auto &v : ws.mesh()->points)
    f0.push_back(v.p);

  for (int w = 0; w < warmup; ++w)
    ws.update_from_clip(clip, clip.duration * 0.5f, inst.id, skel, scratch, true,
                        use_skeleton ? nullptr : &inst.morph_weights);

  std::vector<double> times;
  times.reserve(iters);
  float max_disp = 0.f;
  bool stable = true;
  for (int i = 0; i < iters; ++i) {
    const float t = clip.duration * (static_cast<float>(i % 20 + 1) / 21.f);
    auto t0 = Clock::now();
    ws.update_from_clip(clip, t, inst.id, skel, scratch, true,
                        use_skeleton ? nullptr : &inst.morph_weights);
    auto t1 = Clock::now();
    times.push_back(elapsed_ms(t0, t1));
    if (ws.points_data_ptr() != ptr0)
      stable = false;
    for (size_t v = 0; v < f0.size(); ++v)
      max_disp = max(max_disp, length(ws.mesh()->points[v].p - f0[v]));
  }

  // Parity check against brute-force at final animated pose.
  const Box b = ws.blas().local_bounds();
  const V c = (b.lo + b.hi) * 0.5f;
  const V ext = vmax(b.hi - b.lo, V(0.5f));
  std::mt19937 rng(42u);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  double max_err = 0.0;
  for (int r = 0; r < 512; ++r) {
    V target = c + V{u(rng) * ext.x * 0.5f, u(rng) * ext.y * 0.5f, u(rng) * ext.z * 0.5f};
    V dir = unit(V{u(rng), u(rng), u(rng)});
    Ray ray{target - dir * (length(ext) * 1.5f + 1.f), dir};
    Hit h1 = ws.blas().trace(ray);
    Hit h2 = ws.trace_brute_force(ray);
    if ((h1.id >= 0) != (h2.id >= 0))
      throw std::runtime_error("BLAS refit parity mismatch");
    if (h1.id >= 0)
      max_err = max(max_err, double(std::abs(h1.t - h2.t)));
  }

  p95_out = pct(times, 95);
  max_disp_out = max_disp;
  max_t_err_out = max_err;
  ptr_stable_out = stable && ws.build_count() == 1;
  return pct(times, 50);
}

} // namespace

int main(int argc, char **argv) {
  std::string rigged_prmw, morph_prmw;
  size_t strands = 16384;
  size_t pts_per_strand = 8;
  size_t rays = 500000;
  int threads = static_cast<int>(max(1u, std::thread::hardware_concurrency()));
  int warmup = 1;
  int iters = 5;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto next = [&]() -> const char * {
      if (i + 1 >= argc)
        throw std::invalid_argument("missing arg value for " + arg);
      return argv[++i];
    };
    if (arg == "--gltf-rigged")
      rigged_prmw = next();
    else if (arg == "--gltf-morph")
      morph_prmw = next();
    else if (arg == "--strands")
      strands = std::stoull(next());
    else if (arg == "--pts")
      pts_per_strand = std::stoull(next());
    else if (arg == "--rays")
      rays = std::stoull(next());
    else if (arg == "--threads")
      threads = std::stoi(next());
    else if (arg == "--iters")
      iters = std::stoi(next());
  }

  // 1. Native cubic curves benchmark (16,384 strands x 8 CPs).
  const double rss_before_curves = current_rss_mib();
  auto cs = generate_hair_cap(strands, pts_per_strand, 3u);
  curves::CurveBlas cblas(cs);
  for (int w = 0; w < warmup; ++w)
    cblas.build();
  std::vector<double> curve_build_ms;
  curve_build_ms.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    auto t0 = Clock::now();
    cblas.build();
    auto t1 = Clock::now();
    curve_build_ms.push_back(elapsed_ms(t0, t1));
  }
  const double rss_after_curves = current_rss_mib();
  const double curve_rss_delta_mib = max(0.0, rss_after_curves - rss_before_curves);
  const double curve_bytes_mib = double(curves::curve_set_bytes(*cs)) / (1024.0 * 1024.0);
  const double blas_bytes_mib = double(cblas.blas_bytes()) / (1024.0 * 1024.0);
  const double hex_est_mib =
      double(curves::estimate_hex_prism_bytes(strands, pts_per_strand, 6)) / (1024.0 * 1024.0);
  const size_t hex_est_tris = strands * (pts_per_strand - 1) * 12u;

  // Generate ray batch aimed at the hair cap.
  const Box cb = cblas.local_bounds();
  const V cc = (cb.lo + cb.hi) * 0.5f;
  const V ce = (cb.hi - cb.lo) * 0.5f;
  const float cr = length(ce);
  std::vector<Ray> ray_batch;
  ray_batch.reserve(rays);
  {
    std::mt19937 rng(999u);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    for (size_t i = 0; i < rays; ++i) {
      V dir = unit(V{u(rng), u(rng), u(rng)});
      V target = cc + V{u(rng) * ce.x * 0.85f, u(rng) * ce.y * 0.85f, u(rng) * ce.z * 0.85f};
      ray_batch.push_back({target - dir * (cr * 1.3f), dir});
    }
  }

  auto run_curve_rays = [&](size_t &hits_out) {
    std::atomic<size_t> total_hits{0};
    auto t0 = Clock::now();
    std::vector<std::thread> pool;
    const size_t chunk = (rays + size_t(threads) - 1) / size_t(threads);
    for (int t = 0; t < threads; ++t) {
      const size_t b = size_t(t) * chunk;
      const size_t e = min(rays, b + chunk);
      if (b >= e)
        break;
      pool.emplace_back([&, b, e]() {
        size_t lh = 0;
        for (size_t i = b; i < e; ++i) {
          if (cblas.trace(ray_batch[i]))
            ++lh;
        }
        total_hits.fetch_add(lh, std::memory_order_relaxed);
      });
    }
    for (auto &th : pool)
      th.join();
    auto t1 = Clock::now();
    hits_out = total_hits.load(std::memory_order_relaxed);
    return elapsed_ms(t0, t1);
  };

  size_t curve_hits = 0;
  for (int w = 0; w < warmup; ++w)
    (void)run_curve_rays(curve_hits);
  std::vector<double> curve_mrays;
  curve_mrays.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    const double ms = run_curve_rays(curve_hits);
    curve_mrays.push_back((double(rays) / 1e6) / (ms / 1e3));
  }

  // 2. RiggedSimple.glb skinning + Blas::refit.
  double skin_med = 0.0, skin_p95 = 0.0, skin_err = 0.0;
  size_t skin_v = 0, skin_t = 0;
  float skin_disp = 0.f;
  bool skin_stable = false;
  if (!rigged_prmw.empty()) {
    skin_med = bench_deform_file(rigged_prmw, true, warmup, max(iters, 15), skin_p95, skin_v,
                                 skin_t, skin_disp, skin_err, skin_stable);
  }

  // 3. SimpleMorph.gltf morph + Blas::refit.
  double morph_med = 0.0, morph_p95 = 0.0, morph_err = 0.0;
  size_t morph_v = 0, morph_t = 0;
  float morph_disp = 0.f;
  bool morph_stable = false;
  if (!morph_prmw.empty()) {
    morph_med = bench_deform_file(morph_prmw, false, warmup, max(iters, 15), morph_p95, morph_v,
                                  morph_t, morph_disp, morph_err, morph_stable);
  }

  // 4. Motion blur TLAS trace benchmark + determinism check.
  scene::Scene msc;
  {
    auto cube = std::make_shared<Mesh>();
    const std::array<V, 8> p = {{{-0.5f, -0.5f, -0.5f}, {0.5f, -0.5f, -0.5f},
                                 {0.5f, 0.5f, -0.5f},   {-0.5f, 0.5f, -0.5f},
                                 {-0.5f, -0.5f, 0.5f},  {0.5f, -0.5f, 0.5f},
                                 {0.5f, 0.5f, 0.5f},    {-0.5f, 0.5f, 0.5f}}};
    for (auto v : p)
      cube->put(Vertex(v));
    cube->quad(0, 3, 2, 1, Solid);
    cube->quad(4, 5, 6, 7, Solid);
    cube->quad(0, 1, 5, 4, Solid);
    cube->quad(3, 7, 6, 2, Solid);
    cube->quad(0, 4, 7, 3, Solid);
    cube->quad(1, 2, 6, 5, Solid);
    scene::Geometry g;
    g.mesh = cube;
    g.compute_local_bounds();
    const auto gid = msc.upsert_geometry(std::move(g)).id;
    scene::Instance inst;
    inst.geometry_id = gid;
    inst.set_transform(scene::Mat4::from_trs({-1.5f, 0.f, 0.f}, quat_axis_angle({0, 1, 0}, 0.f), {1.f}),
                       false);
    inst.set_transform(
        scene::Mat4::from_trs({1.5f, 0.f, 0.f}, quat_axis_angle({0, 0, 1}, rad(90.f)), {1.f}), true);
    msc.upsert_instance(std::move(inst));
  }
  deform::MotionTlas mtlas;
  mtlas.build(msc);
  const int m_rays = 65536;
  std::vector<double> motion_ms;
  motion_ms.reserve(iters);
  int static_hits = 0, blur_hits = 0;
  for (int i = 0; i < iters; ++i) {
    auto t0 = Clock::now();
    int bh = 0, sh = 0;
    for (int r = 0; r < m_rays; ++r) {
      const float x = -2.5f + 5.f * float(r % 256) / 255.f;
      const float y = -1.5f + 3.f * float(r / 256) / 255.f;
      const float u = float((r * 73) % 100) / 99.f;
      if (mtlas.trace_shutter(Ray{{x, y, 5.f}, {0.f, 0.f, -1.f}}, 0.f, 1.f, u))
        ++bh;
      if (i == 0 && mtlas.trace_shutter(Ray{{x, y, 5.f}, {0.f, 0.f, -1.f}}, 1.f, 1.f, u))
        ++sh;
    }
    auto t1 = Clock::now();
    motion_ms.push_back(elapsed_ms(t0, t1));
    blur_hits = bh;
    if (i == 0)
      static_hits = sh;
  }

  // 5. Catmull-Clark convergence table on unit cube [-1, 1]^3.
  deform::PolyMesh cube;
  cube.positions = {{-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1},
                    {-1, -1, 1},  {1, -1, 1},  {1, 1, 1},  {-1, 1, 1}};
  cube.faces = {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4},
                {3, 7, 6, 2}, {0, 4, 7, 3}, {1, 2, 6, 5}};
  const float target_corner_r = 0.5f * std::sqrt(3.f);
  std::vector<float> cc_err;
  std::vector<size_t> cc_faces;
  deform::PolyMesh cur = cube;
  for (int lvl = 1; lvl <= 4; ++lvl) {
    cur = deform::catmull_clark_step(cur);
    float err = 0.f;
    for (int i = 0; i < 8; ++i)
      err = max(err, std::abs(length(cur.positions[i]) - target_corner_r));
    cc_err.push_back(err);
    cc_faces.push_back(cur.faces.size());
  }

  // 6. Emit JSON report.
  std::cout << std::fixed << std::setprecision(5);
  std::cout << "{\n"
            << "  \"threads\": " << threads << ",\n"
            << "  \"warmup\": " << warmup << ",\n"
            << "  \"iters\": " << iters << ",\n"
            << "  \"peak_rss_mib\": " << peak_rss_mib() << ",\n"
            << "  \"curves\": {\n"
            << "    \"degree\": 3,\n"
            << "    \"strands\": " << strands << ",\n"
            << "    \"points_per_strand\": " << pts_per_strand << ",\n"
            << "    \"control_points\": " << cs->control_points.size() << ",\n"
            << "    \"segments\": " << cblas.segment_count() << ",\n"
            << "    \"rays\": " << rays << ",\n"
            << "    \"hits\": " << curve_hits << ",\n"
            << "    \"curve_set_mib\": " << curve_bytes_mib << ",\n"
            << "    \"curve_blas_mib\": " << blas_bytes_mib << ",\n"
            << "    \"curve_total_mib\": " << (curve_bytes_mib + blas_bytes_mib) << ",\n"
            << "    \"rss_delta_mib\": " << curve_rss_delta_mib << ",\n"
            << "    \"hex_prism_est_triangles\": " << hex_est_tris << ",\n"
            << "    \"hex_prism_est_mib\": " << hex_est_mib << ",\n"
            << "    \"memory_savings_ratio\": "
            << (hex_est_mib / max(1e-6, curve_bytes_mib + blas_bytes_mib)) << ",\n"
            << "    \"build_ms\": {\"median\": " << pct(curve_build_ms, 50)
            << ", \"p95\": " << pct(curve_build_ms, 95) << "},\n"
            << "    \"throughput_mrays_per_sec\": {\"median\": " << pct(curve_mrays, 50)
            << ", \"p95\": " << pct(curve_mrays, 95) << "}\n"
            << "  },\n"
            << "  \"skinning_rigged_simple\": {\n"
            << "    \"vertices\": " << skin_v << ",\n"
            << "    \"triangles\": " << skin_t << ",\n"
            << "    \"max_vertex_displacement\": " << skin_disp << ",\n"
            << "    \"max_t_err\": " << skin_err << ",\n"
            << "    \"buffer_reused_no_rebuild\": " << (skin_stable ? "true" : "false") << ",\n"
            << "    \"update_refit_ms\": {\"median\": " << skin_med << ", \"p95\": " << skin_p95
            << "}\n"
            << "  },\n"
            << "  \"morph_simple_morph\": {\n"
            << "    \"vertices\": " << morph_v << ",\n"
            << "    \"triangles\": " << morph_t << ",\n"
            << "    \"max_vertex_displacement\": " << morph_disp << ",\n"
            << "    \"max_t_err\": " << morph_err << ",\n"
            << "    \"buffer_reused_no_rebuild\": " << (morph_stable ? "true" : "false") << ",\n"
            << "    \"update_refit_ms\": {\"median\": " << morph_med << ", \"p95\": " << morph_p95
            << "}\n"
            << "  },\n"
            << "  \"motion_blur\": {\n"
            << "    \"rays\": " << m_rays << ",\n"
            << "    \"static_hits\": " << static_hits << ",\n"
            << "    \"blur_hits\": " << blur_hits << ",\n"
            << "    \"trace_ms\": {\"median\": " << pct(motion_ms, 50)
            << ", \"p95\": " << pct(motion_ms, 95) << "}\n"
            << "  },\n"
            << "  \"catmull_clark_cube\": {\n"
            << "    \"expected_corner_radius\": " << target_corner_r << ",\n"
            << "    \"levels\": [";
  for (size_t i = 0; i < cc_err.size(); ++i) {
    if (i)
      std::cout << ", ";
    std::cout << "{\"level\": " << (i + 1) << ", \"faces\": " << cc_faces[i]
              << ", \"corner_radius_err\": " << cc_err[i] << "}";
  }
  std::cout << "]\n  }\n}\n";
  return 0;
}
