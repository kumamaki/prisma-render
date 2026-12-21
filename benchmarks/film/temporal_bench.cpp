#include <prisma/reconstruct.hpp>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using prisma::V;
using namespace prisma::aov;
using namespace prisma::reconstruct;

struct CameraState {
  V eye;
  V forward;
  V right;
  V up;
  float tan_half_fov;
  uint32_t width;
  uint32_t height;
};

CameraState make_camera(V eye, V target, float fov_deg, uint32_t w, uint32_t h) {
  const V f = prisma::unit(target - eye);
  const V r = prisma::unit(prisma::cross(f, V{0.f, 1.f, 0.f}));
  const V u = prisma::cross(r, f);
  return {eye, f, r, u, std::tan(prisma::rad(fov_deg) * 0.5f), w, h};
}

V camera_ray_dir(const CameraState &cam, float px, float py) {
  const float aspect = float(cam.width) / float(cam.height);
  const float ndc_x = (2.f * (px + 0.5f) / float(cam.width) - 1.f) * aspect * cam.tan_half_fov;
  const float ndc_y = (1.f - 2.f * (py + 0.5f) / float(cam.height)) * cam.tan_half_fov;
  return prisma::unit(cam.forward + cam.right * ndc_x + cam.up * ndc_y);
}

bool project_point(const CameraState &cam, V p, float &out_x, float &out_y) {
  const V d = p - cam.eye;
  const float z = prisma::dot(d, cam.forward);
  if (z <= 1e-4f)
    return false;
  const float aspect = float(cam.width) / float(cam.height);
  const float ndc_x = prisma::dot(d, cam.right) / (z * aspect * cam.tan_half_fov);
  const float ndc_y = prisma::dot(d, cam.up) / (z * cam.tan_half_fov);
  out_x = (ndc_x + 1.f) * 0.5f * float(cam.width) - 0.5f;
  out_y = (1.f - ndc_y) * 0.5f * float(cam.height) - 0.5f;
  return true;
}

float intersect_sphere(V ro, V rd, V center, float radius) {
  const V oc = ro - center;
  const float b = prisma::dot(oc, rd);
  const float c = prisma::dot(oc, oc) - radius * radius;
  const float disc = b * b - c;
  if (disc < 0.f)
    return -1.f;
  const float t = -b - std::sqrt(disc);
  return t > 1e-3f ? t : -1.f;
}

float intersect_ground(V ro, V rd, float y_plane) {
  if (std::abs(rd.y) < 1e-5f)
    return -1.f;
  const float t = (y_plane - ro.y) / rd.y;
  return (t > 1e-3f && t < 60.f) ? t : -1.f;
}

float gauss_sample(uint32_t frame, uint32_t x, uint32_t y, uint32_t s, uint32_t ch) {
  float sum = 0.f;
  for (uint32_t k = 0; k < 3; ++k) {
    uint32_t h = prisma::hash32((frame * 2654435761u) ^ (x * 73856093u) ^ (y * 19349663u) ^
                                (s * 83492791u) ^ (ch * 1234567u) ^ (k * 99991u));
    sum += prisma::u01(h) * 2.f - 1.f;
  }
  return sum; // zero mean, std ~ 1
}

struct ScenePose {
  CameraState cam;
  V mover_center;
  V static_center;
};

ScenePose scene_at_frame(int frame, int total_frames, uint32_t w, uint32_t h) {
  const float u = float(frame) / float(std::max(1, total_frames - 1));
  // Smooth camera orbit around origin.
  const float angle = (u - 0.5f) * 0.48f;
  const float radius = 6.2f;
  const V eye{std::sin(angle) * radius, 1.35f + 0.15f * std::sin(u * 3.14159265f),
              std::cos(angle) * radius};
  const CameraState cam = make_camera(eye, {0.f, 0.35f, 0.f}, 42.f, w, h);
  // Foreground sphere sweeps directly across the static background sphere,
  // creating continuous occlusion and disocclusion.
  const V mover_center{-1.9f + 3.8f * u, 0.42f, 1.55f};
  const V static_center{0.1f, 0.55f, -0.6f};
  return {cam, mover_center, static_center};
}

struct RenderResult {
  FrameBuffers noisy;
  std::vector<V> gt;
};

RenderResult render_frame(int frame, int total_frames, uint32_t w, uint32_t h, uint32_t spp) {
  const ScenePose curr = scene_at_frame(frame, total_frames, w, h);
  const ScenePose prev = scene_at_frame(std::max(0, frame - 1), total_frames, w, h);
  const V light_dir = prisma::unit(V{0.65f, 0.8f, 0.45f});

  FilmConfig cfg;
  cfg.width = w;
  cfg.height = h;
  cfg.target_spp = spp;
  cfg.max_sample_luminance = 0.f;
  cfg.aovs = kAllAovMask;
  Film film(cfg);

  RenderResult rr;
  rr.gt.resize(size_t(w) * h);

  const float mover_r = 0.72f;
  const float static_r = 0.92f;
  const float ground_y = -0.37f;

  for (uint32_t y = 0; y < h; ++y) {
    for (uint32_t x = 0; x < w; ++x) {
      const size_t i = size_t(y) * w + x;
      const V rd = camera_ray_dir(curr.cam, float(x), float(y));
      const V ro = curr.cam.eye;

      float best_t = 1e30f;
      uint32_t hit_id = 0u;
      V hit_n{0.f, 0.f, 0.f};
      V hit_alb{0.f, 0.f, 0.f};

      if (float t = intersect_sphere(ro, rd, curr.mover_center, mover_r); t > 0.f && t < best_t) {
        best_t = t;
        hit_id = 1u;
        hit_n = prisma::unit(ro + rd * t - curr.mover_center);
        hit_alb = {0.88f, 0.22f, 0.14f};
      }
      if (float t = intersect_sphere(ro, rd, curr.static_center, static_r); t > 0.f && t < best_t) {
        best_t = t;
        hit_id = 2u;
        hit_n = prisma::unit(ro + rd * t - curr.static_center);
        hit_alb = {0.16f, 0.56f, 0.85f};
      }
      if (float t = intersect_ground(ro, rd, ground_y); t > 0.f && t < best_t) {
        best_t = t;
        hit_id = 3u;
        hit_n = {0.f, 1.f, 0.f};
        const V p = ro + rd * t;
        const int checker = (int(std::floor(p.x * 1.4f)) + int(std::floor(p.z * 1.4f))) & 1;
        hit_alb = checker ? V{0.62f, 0.61f, 0.58f} : V{0.34f, 0.36f, 0.39f};
      }

      V gt_c;
      float depth = 0.f;
      Vec2f mv{0.f, 0.f};
      if (hit_id == 0u) {
        const float sky_t = prisma::sat(rd.y * 0.5f + 0.5f);
        gt_c = prisma::mix(V{0.28f, 0.34f, 0.44f}, V{0.08f, 0.13f, 0.24f}, sky_t);
        hit_alb = gt_c;
        // Reproject far background direction.
        const V far_p = ro + rd * 200.f;
        float px = float(x), py = float(y);
        if (project_point(prev.cam, far_p, px, py))
          mv = {float(x) - px, float(y) - py};
      } else {
        const V hit_p = ro + rd * best_t;
        depth = best_t;
        const float ndl = std::max(0.f, prisma::dot(hit_n, light_dir));
        // Soft analytical shadow test from mover/static onto hit point.
        float shadow = 1.f;
        if (hit_id != 1u && intersect_sphere(hit_p + hit_n * 1e-3f, light_dir, curr.mover_center,
                                             mover_r) > 0.f)
          shadow = 0.22f;
        if (hit_id != 2u && intersect_sphere(hit_p + hit_n * 1e-3f, light_dir, curr.static_center,
                                             static_r) > 0.f)
          shadow = 0.22f;
        const V ambient{0.16f, 0.19f, 0.25f};
        const V sun{1.05f, 0.98f, 0.88f};
        gt_c = hit_alb * (ambient + sun * (ndl * shadow));

        // Exact screen-space motion vector (curr_xy - prev_xy).
        V prev_p = hit_p;
        if (hit_id == 1u)
          prev_p = hit_p - curr.mover_center + prev.mover_center;
        float px = float(x), py = float(y);
        if (project_point(prev.cam, prev_p, px, py))
          mv = {float(x) - px, float(y) - py};
      }

      rr.gt[i] = gt_c;

      // Synthetic Monte Carlo path-tracing noise (higher variance on shaded surfaces).
      const float noise_sigma = (hit_id == 0u) ? 0.04f : (0.16f + 0.12f * luma(gt_c));
      for (uint32_t s = 0; s < spp; ++s) {
        AovSample smp;
        const V nvec{gauss_sample(uint32_t(frame), x, y, s, 0u) * noise_sigma,
                     gauss_sample(uint32_t(frame), x, y, s, 1u) * noise_sigma,
                     gauss_sample(uint32_t(frame), x, y, s, 2u) * noise_sigma};
        smp.beauty = prisma::vmax(gt_c + nvec, V(0.f));
        smp.albedo = hit_alb;
        smp.shading_normal = hit_n;
        smp.geo_normal = hit_n;
        smp.depth = depth;
        smp.motion_vector = mv;
        smp.instance_id = hit_id;
        film.add_sample(i, smp);
      }
    }
  }

  rr.noisy = extract_frame(film);
  return rr;
}

struct SeqMetrics {
  double temporal_flicker = 0.0;
  double ghosting_error = 0.0;
  double ghosting_max = 0.0;
  double mae = 0.0;
  double rmse = 0.0;
  double psnr_db = 0.0;
};

struct Accum {
  double sq_err = 0.0;
  double abs_err = 0.0;
  uint64_t total_px = 0;

  double flicker_sq = 0.0;
  uint64_t flicker_px = 0;

  double ghost_abs = 0.0;
  double ghost_max = 0.0;
  uint64_t ghost_px = 0;

  void add_frame(const std::vector<V> &est, const std::vector<V> &prev_est,
                 const RenderResult &curr, const RenderResult &prev, bool has_prev,
                 uint64_t *disoccl_out = nullptr) {
    const uint32_t w = curr.noisy.width;
    const uint32_t h = curr.noisy.height;
    for (uint32_t y = 0; y < h; ++y) {
      for (uint32_t x = 0; x < w; ++x) {
        const size_t i = size_t(y) * w + x;
        const V d = est[i] - curr.gt[i];
        sq_err += double(d.x * d.x + d.y * d.y + d.z * d.z) / 3.0;
        abs_err += double(std::abs(d.x) + std::abs(d.y) + std::abs(d.z)) / 3.0;
        ++total_px;

        if (!has_prev)
          continue;
        const float px = float(x) - curr.noisy.motion[i].x;
        const float py = float(y) - curr.noisy.motion[i].y;
        const int ix = int(std::lround(px));
        const int iy = int(std::lround(py));
        if (ix < 0 || ix >= int(w) || iy < 0 || iy >= int(h))
          continue;
        const size_t j = size_t(iy) * w + size_t(ix);

        const uint32_t cid = curr.noisy.instance_id[i];
        const uint32_t pid = prev.noisy.instance_id[j];
        const float cz = curr.noisy.depth[i];
        const float pz = prev.noisy.depth[j];
        const bool z_jump = (cz > 0.f && pz > 0.f) &&
                            (std::abs(cz - pz) / std::max(cz, pz) > 0.05f);
        const bool disoccluded = (cid != pid) || z_jump;

        if (disoccluded) {
          const double e = double(std::abs(d.x) + std::abs(d.y) + std::abs(d.z)) / 3.0;
          ghost_abs += e;
          ghost_max = std::max(ghost_max, e);
          ++ghost_px;
          if (disoccl_out)
            ++(*disoccl_out);
        } else {
          const V df = est[i] - prev_est[j];
          const V dgt = curr.gt[i] - prev.gt[j];
          // Measure excess inter-frame variation above ground-truth motion change.
          const V excess = df - dgt;
          flicker_sq +=
              double(excess.x * excess.x + excess.y * excess.y + excess.z * excess.z) / 3.0;
          ++flicker_px;
        }
      }
    }
  }

  SeqMetrics finalize(double peak = 1.0) const {
    SeqMetrics m;
    const double mse = total_px > 0 ? sq_err / double(total_px) : 0.0;
    m.mae = total_px > 0 ? abs_err / double(total_px) : 0.0;
    m.rmse = std::sqrt(mse);
    m.psnr_db = mse > 1e-12 ? (10.0 * std::log10((peak * peak) / mse)) : 120.0;
    m.temporal_flicker = flicker_px > 0 ? std::sqrt(flicker_sq / double(flicker_px)) : 0.0;
    m.ghosting_error = ghost_px > 0 ? ghost_abs / double(ghost_px) : 0.0;
    m.ghosting_max = ghost_max;
    return m;
  }
};

void write_metrics_json(std::ostream &os, const char *name, const SeqMetrics &m, bool comma) {
  os << "    \"" << name << "\": {\n"
     << "      \"temporal_flicker\": " << m.temporal_flicker << ",\n"
     << "      \"ghosting_error\": " << m.ghosting_error << ",\n"
     << "      \"ghosting_max\": " << m.ghosting_max << ",\n"
     << "      \"mae\": " << m.mae << ",\n"
     << "      \"rmse\": " << m.rmse << ",\n"
     << "      \"psnr_db\": " << m.psnr_db << "\n"
     << "    }" << (comma ? "," : "") << "\n";
}

} // namespace

int main(int argc, char **argv) {
  try {
    std::string out_path;
    int frames = 24;
    uint32_t width = 160;
    uint32_t height = 120;
    uint32_t spp = 4;

    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--out" && i + 1 < argc)
        out_path = argv[++i];
      else if (arg == "--frames" && i + 1 < argc)
        frames = std::max(2, std::stoi(argv[++i]));
      else if (arg == "--width" && i + 1 < argc)
        width = uint32_t(std::max(16, std::stoi(argv[++i])));
      else if (arg == "--height" && i + 1 < argc)
        height = uint32_t(std::max(16, std::stoi(argv[++i])));
      else if (arg == "--spp" && i + 1 < argc)
        spp = uint32_t(std::max(1, std::stoi(argv[++i])));
    }

    AtrousConfig atrous_cfg;
    atrous_cfg.iterations = 4;
    atrous_cfg.sigma_color = 4.0f;
    atrous_cfg.demodulate_albedo = true;
    atrous_cfg.workers = 1;

    TemporalConfig guarded_cfg;
    TemporalAccumulator acc_guarded(guarded_cfg);

    // Ablation without disocclusion rejection or neighborhood clamp (to prove ghosting control).
    TemporalConfig unguarded_cfg;
    unguarded_cfg.reject_instance_id = false;
    unguarded_cfg.reject_depth = false;
    unguarded_cfg.reject_normal = false;
    unguarded_cfg.clamp_neighborhood = false;
    unguarded_cfg.reject_luminance_outlier = false;
    TemporalAccumulator acc_unguarded(unguarded_cfg);

    Accum m_unfiltered, m_spatial, m_temporal, m_unguarded;
    std::vector<V> prev_unfiltered, prev_spatial, prev_temporal, prev_unguarded;
    RenderResult prev_rr;

    uint64_t disoccluded_total = 0;
    uint64_t total_rej_id = 0, total_rej_depth = 0, total_rej_normal = 0, total_clamped = 0;
    double sum_mean_hist = 0.0;

    for (int f = 0; f < frames; ++f) {
      const RenderResult rr = render_frame(f, frames, width, height, spp);
      const std::vector<V> cur_unfiltered = rr.noisy.beauty;
      const std::vector<V> cur_spatial = denoise_atrous(rr.noisy, atrous_cfg);

      TemporalStats tst;
      const FrameBuffers tbuf = acc_guarded.accumulate(rr.noisy, &tst);
      const std::vector<V> cur_temporal = denoise_atrous(tbuf, atrous_cfg);

      const FrameBuffers ubuf = acc_unguarded.accumulate(rr.noisy);
      const std::vector<V> cur_unguarded = denoise_atrous(ubuf, atrous_cfg);

      total_rej_id += tst.rejected_id;
      total_rej_depth += tst.rejected_depth;
      total_rej_normal += tst.rejected_normal;
      total_clamped += tst.clamped_pixels;
      sum_mean_hist += double(tst.mean_history);

      const bool has_prev = f > 0;
      m_unfiltered.add_frame(cur_unfiltered, prev_unfiltered, rr, prev_rr, has_prev,
                             &disoccluded_total);
      m_spatial.add_frame(cur_spatial, prev_spatial, rr, prev_rr, has_prev);
      m_temporal.add_frame(cur_temporal, prev_temporal, rr, prev_rr, has_prev);
      m_unguarded.add_frame(cur_unguarded, prev_unguarded, rr, prev_rr, has_prev);

      prev_unfiltered = cur_unfiltered;
      prev_spatial = cur_spatial;
      prev_temporal = cur_temporal;
      prev_unguarded = cur_unguarded;
      prev_rr = rr;
    }

    const SeqMetrics res_u = m_unfiltered.finalize(1.0);
    const SeqMetrics res_s = m_spatial.finalize(1.0);
    const SeqMetrics res_t = m_temporal.finalize(1.0);
    const SeqMetrics res_ng = m_unguarded.finalize(1.0);

    const double red_vs_unf =
        res_u.temporal_flicker > 1e-9
            ? (1.0 - res_t.temporal_flicker / res_u.temporal_flicker) * 100.0
            : 0.0;
    const double red_vs_spa =
        res_s.temporal_flicker > 1e-9
            ? (1.0 - res_t.temporal_flicker / res_s.temporal_flicker) * 100.0
            : 0.0;
    const double ghost_ratio_vs_spa =
        res_s.ghosting_error > 1e-9 ? res_t.ghosting_error / res_s.ghosting_error : 1.0;

    const OidnProbe oidn = OidnBridge::probe();

    std::ostringstream json;
    json << std::fixed << std::setprecision(6);
    json << "{\n"
         << "  \"benchmark\": \"prisma-film-temporal-24f\",\n"
         << "  \"frames\": " << frames << ",\n"
         << "  \"width\": " << width << ",\n"
         << "  \"height\": " << height << ",\n"
         << "  \"spp\": " << spp << ",\n"
         << "  \"psnr_peak_ref\": 1.0,\n"
         << "  \"disoccluded_pixels_total\": " << disoccluded_total << ",\n"
         << "  \"flicker_reduction_vs_unfiltered_pct\": " << red_vs_unf << ",\n"
         << "  \"flicker_reduction_vs_spatial_pct\": " << red_vs_spa << ",\n"
         << "  \"ghosting_ratio_vs_spatial\": " << ghost_ratio_vs_spa << ",\n"
         << "  \"temporal_stats\": {\n"
         << "    \"rejected_id\": " << total_rej_id << ",\n"
         << "    \"rejected_depth\": " << total_rej_depth << ",\n"
         << "    \"rejected_normal\": " << total_rej_normal << ",\n"
         << "    \"clamped_pixels\": " << total_clamped << ",\n"
         << "    \"mean_history\": " << (sum_mean_hist / double(frames)) << "\n"
         << "  },\n"
         << "  \"oidn_probe\": {\n"
         << "    \"api_compiled\": " << (oidn.api_compiled ? "true" : "false") << ",\n"
         << "    \"cli_found\": " << (oidn.cli_found ? "true" : "false") << ",\n"
         << "    \"message\": \"" << oidn.message << "\"\n"
         << "  },\n"
         << "  \"metrics\": {\n";
    write_metrics_json(json, "unfiltered", res_u, true);
    write_metrics_json(json, "spatial_only", res_s, true);
    write_metrics_json(json, "temporal_atrous", res_t, true);
    write_metrics_json(json, "temporal_no_guards", res_ng, false);
    json << "  }\n"
         << "}\n";

    if (!out_path.empty()) {
      std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
      if (!out)
        throw std::runtime_error("cannot write JSON report: " + out_path);
      out << json.str();
      out.close();
      if (!out)
        throw std::runtime_error("failed writing JSON report: " + out_path);
    } else {
      std::cout << json.str();
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
}
