#include "prisma/accel.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <vector>

using namespace prisma;
using Clock = std::chrono::steady_clock;

namespace {

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - start).count();
}

double read_proc_kib_field(const char *prefix) {
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line)) {
    if (line.rfind(prefix, 0) == 0) {
      std::istringstream iss(line.substr(std::char_traits<char>::length(prefix)));
      double kb = 0.0;
      if (iss >> kb)
        return kb / 1024.0;
    }
  }
  return 0.0;
}

double read_peak_rss_mib() {
  double hwm = read_proc_kib_field("VmHWM:");
  if (hwm > 0.0)
    return hwm;
  struct rusage ru{};
  if (getrusage(RUSAGE_SELF, &ru) == 0)
    return static_cast<double>(ru.ru_maxrss) / 1024.0;
  return 0.0;
}

double read_current_rss_mib() {
  double rss = read_proc_kib_field("VmRSS:");
  return rss > 0.0 ? rss : read_peak_rss_mib();
}

double percentile(std::vector<double> values, double p) {
  if (values.empty())
    return 0.0;
  std::sort(values.begin(), values.end());
  const double idx = (p / 100.0) * double(values.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(idx));
  const size_t hi = static_cast<size_t>(std::ceil(idx));
  const double t = idx - double(lo);
  return values[lo] * (1.0 - t) + values[hi] * t;
}

scene::Quat quat_from_axis_angle(V axis, float angle_rad) {
  axis = unit(axis);
  const float half = angle_rad * 0.5f;
  const float s = std::sin(half);
  return scene::normalize({axis.x * s, axis.y * s, axis.z * s, std::cos(half)});
}

// 16 x 12 torus = 384 triangles (non-trivial silhouette, smooth outward normals).
std::shared_ptr<Mesh> make_torus_mesh(int major_seg = 16, int minor_seg = 12,
                                      float major_r = 0.65f, float minor_r = 0.22f) {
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
      m->quad(a, d, c, b, Solid);
    }
  }
  m->build();
  return m;
}

struct Config {
  size_t instances = 10000;
  size_t rays = 1000000;
  int threads = 0; // 0 = hardware_concurrency
  int warmup = 1;
  int iters = 5;
  int major_seg = 16;
  int minor_seg = 12;
  float sah_threshold = 1.35f;
};

Config parse_args(int argc, char **argv) {
  Config cfg;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto next = [&]() -> const char * {
      if (i + 1 >= argc)
        throw std::invalid_argument("missing value for " + arg);
      return argv[++i];
    };
    if (arg == "--instances")
      cfg.instances = std::stoull(next());
    else if (arg == "--rays")
      cfg.rays = std::stoull(next());
    else if (arg == "--threads")
      cfg.threads = std::stoi(next());
    else if (arg == "--warmup")
      cfg.warmup = std::stoi(next());
    else if (arg == "--iters")
      cfg.iters = std::stoi(next());
    else if (arg == "--sah-threshold")
      cfg.sah_threshold = std::stof(next());
    else
      throw std::invalid_argument("unknown argument: " + arg);
  }
  if (cfg.threads <= 0)
    cfg.threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
  return cfg;
}

struct RayBatch {
  std::vector<Ray> primary;
  std::vector<V> shadow_dirs;
};

RayBatch generate_rays(size_t count, const Box &bounds, uint32_t seed) {
  RayBatch batch;
  batch.primary.reserve(count);
  batch.shadow_dirs.reserve(count);
  const V center = (bounds.lo + bounds.hi) * 0.5f;
  const V extent = (bounds.hi - bounds.lo) * 0.5f;
  const float radius = length(extent);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u01(-1.f, 1.f);
  const V sun_dir = unit(V{0.4f, 0.85f, 0.35f});
  for (size_t i = 0; i < count; ++i) {
    V dir = unit(V{u01(rng), u01(rng), u01(rng)});
    V target = center + V{u01(rng) * extent.x * 0.85f, u01(rng) * extent.y * 0.85f,
                          u01(rng) * extent.z * 0.85f};
    // Cast rays from outside the scene volume toward interior targets for realistic traversal.
    V origin = target - dir * (radius * 1.15f);
    batch.primary.push_back({origin, dir});
    V j = unit(sun_dir + V{u01(rng) * 0.25f, u01(rng) * 0.1f, u01(rng) * 0.25f});
    batch.shadow_dirs.push_back(j);
  }
  return batch;
}

struct TraceMetrics {
  double total_ms = 0.0;
  double primary_ms = 0.0;
  double shadow_ms = 0.0;
  size_t hits = 0;
  size_t occluded = 0;
};

TraceMetrics run_trace_pass(const accel::Tlas &tlas, const RayBatch &batch, int threads) {
  const size_t n = batch.primary.size();
  std::atomic<size_t> hit_count{0};
  std::atomic<size_t> occ_count{0};
  std::atomic<double> sink{0.0};

  auto parallel_for = [&](auto &&fn) {
    std::vector<std::thread> pool;
    pool.reserve(threads);
    const size_t chunk = (n + size_t(threads) - 1) / size_t(threads);
    for (int t = 0; t < threads; ++t) {
      const size_t begin = size_t(t) * chunk;
      const size_t end = std::min(n, begin + chunk);
      if (begin >= end)
        break;
      pool.emplace_back([&, begin, end]() { fn(begin, end); });
    }
    for (auto &th : pool)
      th.join();
  };

  // Pass 1: primary rays only (stack-only hits, zero heap allocation).
  auto t0 = Clock::now();
  parallel_for([&](size_t begin, size_t end) {
    size_t local_hits = 0;
    double local_sum = 0.0;
    for (size_t i = begin; i < end; ++i) {
      auto h = tlas.trace(batch.primary[i]);
      if (h) {
        ++local_hits;
        local_sum += h.t;
      }
    }
    hit_count.fetch_add(local_hits, std::memory_order_relaxed);
    double cur = sink.load(std::memory_order_relaxed);
    while (!sink.compare_exchange_weak(cur, cur + local_sum, std::memory_order_relaxed)) {}
  });
  auto t1 = Clock::now();
  const double primary_ms = elapsed_ms(t0, t1);

  // Pass 2: fused primary + shadow ray on hit (zero heap allocation, hot L1 hit data).
  hit_count.store(0, std::memory_order_relaxed);
  auto t2 = Clock::now();
  parallel_for([&](size_t begin, size_t end) {
    size_t local_hits = 0;
    size_t local_occ = 0;
    for (size_t i = begin; i < end; ++i) {
      auto h = tlas.trace(batch.primary[i]);
      if (!h)
        continue;
      ++local_hits;
      V o = h.world_pos + h.geo_normal * 1e-3f;
      if (tlas.trace_any(Ray{o, batch.shadow_dirs[i]}))
        ++local_occ;
    }
    hit_count.fetch_add(local_hits, std::memory_order_relaxed);
    occ_count.fetch_add(local_occ, std::memory_order_relaxed);
  });
  auto t3 = Clock::now();
  const double combined_ms = elapsed_ms(t2, t3);
  const double shadow_ms = std::max(1e-6, combined_ms - primary_ms);

  return {combined_ms, primary_ms, shadow_ms,
          hit_count.load(std::memory_order_relaxed), occ_count.load(std::memory_order_relaxed)};
}

} // namespace

int main(int argc, char **argv) {
  try {
    const Config cfg = parse_args(argc, argv);
    auto shared_mesh = make_torus_mesh(cfg.major_seg, cfg.minor_seg);
    const size_t tris_per_mesh = shared_mesh->faces.size();

    scene::Scene sc;
    scene::Geometry geo;
    geo.name = "bench_torus";
    geo.mesh = shared_mesh;
    geo.compute_local_bounds();
    const auto gid = sc.upsert_geometry(std::move(geo)).id;

    const int side_x = 25;
    const int side_y = 20;
    std::vector<scene::InstanceId> ids;
    ids.reserve(cfg.instances);
    sc.reserve_instances(cfg.instances);
    std::mt19937 rng(20261221u);
    std::uniform_real_distribution<float> angle_dist(0.f, tau);
    std::uniform_real_distribution<float> scale_dist(0.8f, 1.25f);
    std::uniform_real_distribution<float> jitter_dist(-0.35f, 0.35f);

    for (size_t i = 0; i < cfg.instances; ++i) {
      const int x = int(i % size_t(side_x));
      const int y = int((i / size_t(side_x)) % size_t(side_y));
      const int z = int(i / size_t(side_x * side_y));
      V pos{x * 2.8f + jitter_dist(rng), y * 2.8f + jitter_dist(rng),
            z * 2.8f + jitter_dist(rng)};
      scene::Quat rot =
          quat_from_axis_angle({1.f + jitter_dist(rng), 0.7f, 0.4f - jitter_dist(rng)},
                               angle_dist(rng));
      float s = scale_dist(rng);
      scene::Instance inst;
      inst.geometry_id = gid;
      inst.material_id = 1;
      inst.set_transform(scene::Mat4::from_trs(pos, rot, {s, s, s}), false);
      ids.push_back(sc.upsert_instance(std::move(inst)).id);
    }

    accel::Tlas tlas;
    accel::SyncOptions opts;
    opts.sah_rebuild_threshold = cfg.sah_threshold;

    // 1. Build timings (warm-up + measured iterations)
    for (int w = 0; w < cfg.warmup; ++w)
      tlas.build(sc);
    const double scene_tlas_rss_mib = read_current_rss_mib();
    const double scene_tlas_hwm_mib = read_peak_rss_mib();
    std::vector<double> build_ms;
    build_ms.reserve(cfg.iters);
    for (int it = 0; it < cfg.iters; ++it) {
      auto t0 = Clock::now();
      tlas.build(sc);
      auto t1 = Clock::now();
      build_ms.push_back(elapsed_ms(t0, t1));
    }

    // 2. Reuse timing
    sc.clear_dirty();
    std::vector<double> reuse_ms;
    reuse_ms.reserve(cfg.iters);
    for (int it = 0; it < cfg.iters; ++it) {
      auto t0 = Clock::now();
      auto st = tlas.sync(sc, opts);
      auto t1 = Clock::now();
      if (st.mode != accel::SyncMode::Reuse)
        throw std::runtime_error("expected Reuse mode");
      reuse_ms.push_back(elapsed_ms(t0, t1));
    }

    // 3. Selective refit (1% and 10% moving small deltas)
    auto measure_refit = [&](double fraction, size_t &touched_nodes_out) {
      const size_t move_count = std::max<size_t>(1, size_t(double(cfg.instances) * fraction));
      std::vector<double> samples;
      samples.reserve(cfg.iters);
      size_t last_touched = 0;
      for (int it = 0; it < cfg.iters; ++it) {
        tlas.build(sc);
        sc.clear_dirty();
        const float delta = 0.08f * float(it + 1);
        for (size_t k = 0; k < move_count; ++k) {
          const size_t idx = (k * 97 + size_t(it) * 13) % cfg.instances;
          auto *inst = sc.instance(ids[idx]);
          V p{inst->transform.at(0, 3) + delta, inst->transform.at(1, 3),
              inst->transform.at(2, 3)};
          sc.set_instance_transform(
              ids[idx], scene::Mat4::from_trs(p, {}, {1.f, 1.f, 1.f}));
        }
        auto t0 = Clock::now();
        auto st = tlas.sync(sc, opts);
        auto t1 = Clock::now();
        if (st.mode != accel::SyncMode::Refit)
          throw std::runtime_error(std::string("expected Refit mode, got ") +
                                   accel::sync_mode_name(st.mode));
        last_touched = st.refitted_nodes;
        samples.push_back(elapsed_ms(t0, t1));
      }
      touched_nodes_out = last_touched;
      return samples;
    };

    size_t refit_1_nodes = 0;
    size_t refit_10_nodes = 0;
    auto refit_1_ms = measure_refit(0.01, refit_1_nodes);
    auto refit_10_ms = measure_refit(0.10, refit_10_nodes);

    // 4. Rebuild after forced SAH degradation (randomly scatter 50% of instances)
    std::vector<double> rebuild_ms;
    rebuild_ms.reserve(cfg.iters);
    double pre_ratio_sample = 1.0;
    double post_ratio_sample = 1.0;
    double baseline_sah_sample = 0.0;
    double post_sah_sample = 0.0;
    const Box scene_bounds = tlas.bounds();
    std::uniform_real_distribution<float> wx(scene_bounds.lo.x, scene_bounds.hi.x);
    std::uniform_real_distribution<float> wy(scene_bounds.lo.y, scene_bounds.hi.y);
    std::uniform_real_distribution<float> wz(scene_bounds.lo.z, scene_bounds.hi.z);

    // Keep original transforms so ray benchmark runs on the coherent grid afterward.
    std::vector<scene::Mat4> orig_xforms;
    orig_xforms.reserve(cfg.instances);
    for (auto id : ids)
      orig_xforms.push_back(sc.instance(id)->transform);

    for (int it = 0; it < cfg.iters; ++it) {
      for (size_t i = 0; i < cfg.instances; ++i)
        sc.set_instance_transform(ids[i], orig_xforms[i], false);
      tlas.build(sc);
      baseline_sah_sample = tlas.baseline_sah_cost();
      sc.clear_dirty();
      for (size_t i = 0; i < cfg.instances; i += 2) {
        sc.set_instance_transform(ids[i], scene::Mat4::from_trs({wx(rng), wy(rng), wz(rng)}, {}, {1.f}));
      }
      auto t0 = Clock::now();
      auto st = tlas.sync(sc, opts);
      auto t1 = Clock::now();
      if (st.mode != accel::SyncMode::Rebuild)
        throw std::runtime_error("expected automatic Rebuild after SAH degradation");
      pre_ratio_sample = st.pre_rebuild_sah_ratio;
      post_ratio_sample = st.sah_ratio;
      post_sah_sample = st.sah_cost;
      rebuild_ms.push_back(elapsed_ms(t0, t1));
    }

    // Restore original grid and rebuild cleanly before throughput benchmark.
    for (size_t i = 0; i < cfg.instances; ++i)
      sc.set_instance_transform(ids[i], orig_xforms[i], false);
    tlas.build(sc);

    // 5. Ray throughput (primary + shadow rays on hit points, multithreaded)
    const RayBatch batch = generate_rays(cfg.rays, tlas.bounds(), 777u);
    for (int w = 0; w < cfg.warmup; ++w)
      (void)run_trace_pass(tlas, batch, cfg.threads);

    std::vector<double> primary_mrays;
    std::vector<double> shadow_mrays;
    std::vector<double> combined_mrays;
    size_t last_hits = 0;
    size_t last_occ = 0;
    for (int it = 0; it < cfg.iters; ++it) {
      auto m = run_trace_pass(tlas, batch, cfg.threads);
      last_hits = m.hits;
      last_occ = m.occluded;
      const double p_rate = (double(cfg.rays) / 1e6) / (m.primary_ms / 1e3);
      const double s_rate = (double(m.hits) / 1e6) / (std::max(m.shadow_ms, 1e-6) / 1e3);
      const double c_rate = (double(cfg.rays + m.hits) / 1e6) / (m.total_ms / 1e3);
      primary_mrays.push_back(p_rate);
      shadow_mrays.push_back(s_rate);
      combined_mrays.push_back(c_rate);
    }

    const double peak_rss_mib = read_peak_rss_mib();
    const auto tlas_hdr = tlas.pack_tlas_header();

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "{\n"
              << "  \"instances\": " << cfg.instances << ",\n"
              << "  \"blas_count\": " << tlas.blas_count() << ",\n"
              << "  \"tris_per_mesh\": " << tris_per_mesh << ",\n"
              << "  \"unique_triangles\": " << tlas.unique_triangles() << ",\n"
              << "  \"instanced_triangles\": " << tlas.instanced_triangles() << ",\n"
              << "  \"tlas_node_count\": " << tlas.node_count() << ",\n"
              << "  \"tlas_header_level\": " << tlas_hdr.meta[0] << ",\n"
              << "  \"threads\": " << cfg.threads << ",\n"
              << "  \"warmup\": " << cfg.warmup << ",\n"
              << "  \"iters\": " << cfg.iters << ",\n"
              << "  \"primary_rays\": " << cfg.rays << ",\n"
              << "  \"primary_hits\": " << last_hits << ",\n"
              << "  \"shadow_rays\": " << last_hits << ",\n"
              << "  \"shadow_occluded\": " << last_occ << ",\n"
              << "  \"scene_tlas_rss_mib\": " << scene_tlas_rss_mib << ",\n"
              << "  \"scene_tlas_hwm_mib\": " << scene_tlas_hwm_mib << ",\n"
              << "  \"peak_rss_mib\": " << peak_rss_mib << ",\n"
              << "  \"build_ms\": {\"median\": " << percentile(build_ms, 50)
              << ", \"p95\": " << percentile(build_ms, 95) << "},\n"
              << "  \"reuse_ms\": {\"median\": " << percentile(reuse_ms, 50)
              << ", \"p95\": " << percentile(reuse_ms, 95) << "},\n"
              << "  \"selective_refit_1pct_ms\": {\"median\": " << percentile(refit_1_ms, 50)
              << ", \"p95\": " << percentile(refit_1_ms, 95)
              << ", \"refitted_nodes\": " << refit_1_nodes << "},\n"
              << "  \"selective_refit_10pct_ms\": {\"median\": " << percentile(refit_10_ms, 50)
              << ", \"p95\": " << percentile(refit_10_ms, 95)
              << ", \"refitted_nodes\": " << refit_10_nodes << "},\n"
              << "  \"rebuild_ms\": {\"median\": " << percentile(rebuild_ms, 50)
              << ", \"p95\": " << percentile(rebuild_ms, 95)
              << ", \"pre_rebuild_sah_ratio\": " << pre_ratio_sample
              << ", \"post_rebuild_sah_ratio\": " << post_ratio_sample
              << ", \"baseline_sah_cost\": " << baseline_sah_sample
              << ", \"post_rebuild_sah_cost\": " << post_sah_sample << "},\n"
              << "  \"throughput_mrays_per_sec\": {\n"
              << "    \"combined_median\": " << percentile(combined_mrays, 50) << ",\n"
              << "    \"combined_p95\": " << percentile(combined_mrays, 95) << ",\n"
              << "    \"primary_median\": " << percentile(primary_mrays, 50) << ",\n"
              << "    \"primary_p95\": " << percentile(primary_mrays, 95) << ",\n"
              << "    \"shadow_median\": " << percentile(shadow_mrays, 50) << ",\n"
              << "    \"shadow_p95\": " << percentile(shadow_mrays, 95) << "\n"
              << "  },\n"
              << "  \"sah_improved\": " << (pre_ratio_sample > cfg.sah_threshold ? "true" : "false")
              << "\n"
              << "}\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 1;
  }
}
