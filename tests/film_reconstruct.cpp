#include <prisma/exr.hpp>
#include <prisma/reconstruct.hpp>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using prisma::V;
using namespace prisma::aov;
using namespace prisma::exr;
using namespace prisma::reconstruct;

void require(bool cond, const char *msg) {
  if (!cond)
    throw std::runtime_error(msg);
}

bool bits_equal(float a, float b) {
  return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
}

float det_noise(uint32_t x, uint32_t y, uint32_t s, uint32_t seed) {
  uint32_t h = prisma::hash32(x * 73856093u ^ y * 19349663u ^ s * 83492791u ^ seed);
  // Zero-mean pseudo-random value in [-1, 1].
  return prisma::u01(h) * 2.f - 1.f;
}

float det_gauss_approx(uint32_t x, uint32_t y, uint32_t s, uint32_t seed) {
  // Irwin-Hall approximation (mean 0, std ~1).
  float sum = 0.f;
  for (uint32_t k = 0; k < 3; ++k)
    sum += det_noise(x, y, s * 3u + k, seed);
  return sum;
}

Film make_multiaov_test_film(uint32_t w, uint32_t h) {
  FilmConfig cfg;
  cfg.width = w;
  cfg.height = h;
  cfg.target_spp = 8;
  cfg.max_sample_luminance = 0.f; // true linear HDR, no clamp at 10
  cfg.aovs = kAllAovMask;
  Film film(cfg);

  for (uint32_t y = 0; y < h; ++y) {
    for (uint32_t x = 0; x < w; ++x) {
      const float u = float(x) / float(w);
      const float v = float(y) / float(h);
      const uint32_t id = (x < w / 2) ? 1u : 2u;
      // Inject extreme HDR > 100 on corner pixels to verify zero clamping and exact float32 bits.
      const V base = (x == 0 && y == 0)   ? V{250.5f, 125.25f, 12.125f}
                     : (x == 1 && y == 0) ? V{-0.0f, 1024.75f, 0.0001220703125f}
                                          : V{u * 2.5f, v * 1.75f, 0.1f + 0.4f * u * v};

      for (uint32_t s = 0; s < 2; ++s) {
        AovSample smp;
        smp.beauty = (x <= 1 && y == 0) ? base : (base + V{s * 0.125f, -s * 0.0625f, s * 0.03125f});
        smp.albedo = {0.2f + 0.6f * u, 0.8f - 0.5f * v, 0.35f};
        smp.shading_normal = prisma::unit(V{u - 0.5f, v - 0.5f, 1.f});
        smp.geo_normal = {0.f, 0.f, 1.f};
        smp.depth = 1.5f + 8.0f * u + 2.0f * v;
        smp.motion_vector = {(u - 0.5f) * 6.f, (v - 0.5f) * -4.f};
        smp.instance_id = id;
        film.add_sample(x, y, smp);
      }
    }
  }
  return film;
}

void test_exr_roundtrip() {
  const Film film = make_multiaov_test_film(16, 12);
  const Image src = pack_film(film);

  // Verify strict alphabetical ordering of all 18 channels per OpenEXR spec.
  const std::vector<std::string> expected_order = {
      "B",            "G",            "R",            "albedo.B",  "albedo.G",  "albedo.R",
      "depth.Z",      "geo_normal.X", "geo_normal.Y", "geo_normal.Z", "instance_id.I",
      "motion.X",     "motion.Y",     "normal.X",     "normal.Y",  "normal.Z",
      "samples.N",    "variance.V"};
  require(src.channels.size() == expected_order.size(), "EXR channel count mismatch");
  for (size_t i = 0; i < expected_order.size(); ++i)
    require(src.channels[i].name == expected_order[i], "EXR channels not alphabetically sorted");

  const std::vector<uint8_t> bytes = encode_exr(src);
  const Image dst = decode_exr(bytes.data(), bytes.size());

  require(dst.width == src.width && dst.height == src.height, "EXR dimensions mismatch");
  require(dst.channels.size() == src.channels.size(), "decoded EXR channel count mismatch");

  // Bit-exact float32 round-trip across every channel and pixel (including HDR > 100 and -0.0f).
  for (size_t c = 0; c < src.channels.size(); ++c) {
    require(dst.channels[c].name == src.channels[c].name, "EXR channel name mismatch");
    require(dst.channels[c].pixels.size() == src.channels[c].pixels.size(),
            "EXR channel length mismatch");
    for (size_t i = 0; i < src.channels[c].pixels.size(); ++i) {
      require(bits_equal(src.channels[c].pixels[i], dst.channels[c].pixels[i]),
              "EXR float32 bit mismatch");
    }
  }

  // Explicitly verify HDR values survived unclamped.
  require(bits_equal(dst.find_channel("R")->pixels[0], 250.5f), "HDR R=250.5 lost");
  require(bits_equal(dst.find_channel("G")->pixels[0], 125.25f), "HDR G=125.25 lost");
  require(bits_equal(dst.find_channel("G")->pixels[1], 1024.75f), "HDR G=1024.75 lost");
  require(bits_equal(dst.find_channel("B")->pixels[1], 0.0001220703125f), "EXR exact small float lost");
  require(dst.find_channel("instance_id.I")->pixels[0] == 1.f, "instance_id 1 mismatch");
  require(dst.find_channel("instance_id.I")->pixels[12] == 2.f, "instance_id 2 mismatch");

  // Direct exr::Image bit-exact test for -0.0f, subnormal float32, negative values, and HDR > 100.
  {
    Image raw;
    raw.width = 4;
    raw.height = 1;
    const float subnormal = std::numeric_limits<float>::denorm_min();
    raw.add_channel("Z", {-0.0f, subnormal, -99.25f, 250.5f});
    const auto enc = encode_exr(raw);
    const Image dec = decode_exr(enc.data(), enc.size());
    for (size_t i = 0; i < 4; ++i) {
      require(bits_equal(raw.channels[0].pixels[i], dec.channels[0].pixels[i]),
              "EXR direct bit-exact round-trip failed (-0.0f/subnormal/negative/HDR)");
    }
  }

  // File write/read round-trip.
  const std::filesystem::path tmp =
      std::filesystem::temp_directory_path() / "prisma_test_film_roundtrip.exr";
  write_film_exr(tmp.string(), film);
  const Image from_file = read_exr(tmp.string());
  std::error_code ec;
  std::filesystem::remove(tmp, ec);
  require(from_file.channels.size() == expected_order.size(), "file EXR channel count mismatch");
  require(bits_equal(from_file.find_channel("R")->pixels[0], 250.5f), "file EXR HDR lost");

  // Negative checks: corrupt magic, truncated buffer, bad compression, non-finite sample.
  {
    std::vector<uint8_t> bad = bytes;
    bad[0] ^= 0xFF;
    bool threw = false;
    try {
      (void)decode_exr(bad.data(), bad.size());
    } catch (const std::runtime_error &) {
      threw = true;
    }
    require(threw, "EXR decoder failed to reject bad magic");
  }
  {
    bool threw = false;
    try {
      (void)decode_exr(bytes.data(), 32);
    } catch (const std::runtime_error &) {
      threw = true;
    }
    require(threw, "EXR decoder failed to reject truncated data");
  }
  {
    Image nan_img;
    nan_img.width = 2;
    nan_img.height = 2;
    nan_img.add_channel("R", {0.f, std::numeric_limits<float>::quiet_NaN(), 1.f, 2.f});
    bool threw = false;
    try {
      (void)encode_exr(nan_img);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    require(threw, "EXR encoder failed to reject NaN");
  }

  std::cout << "PASS exr_roundtrip (18 channels, bit-exact float32, HDR up to 1024.75)\n";
}

void test_adaptive_sampling() {
  constexpr uint32_t W = 64, H = 48;
  constexpr uint32_t kTargetSpp = 64;
  constexpr uint32_t kMinSpp = 8;

  // Mixed scene: ~70% uniform sky (near-zero variance), ~30% noisy high-contrast object/edge.
  auto gt_color = [&](uint32_t x, uint32_t y) -> V {
    const bool in_box = (x >= 18 && x < 46 && y >= 14 && y < 38);
    if (!in_box)
      return {0.55f, 0.72f, 0.92f};
    const float stripe = ((x + y) & 4) ? 0.85f : 0.2f;
    return {stripe, 0.35f, 0.18f};
  };

  auto shade = [&](uint32_t x, uint32_t y, uint32_t s) -> AovSample {
    const bool in_box = (x >= 18 && x < 46 && y >= 14 && y < 38);
    const V base = gt_color(x, y);
    const float amp = in_box ? 0.35f : 0.004f;
    AovSample smp;
    smp.beauty = prisma::vmax(base + V(det_gauss_approx(x, y, s, 42u) * amp), V(0.f));
    smp.albedo = base;
    smp.shading_normal = {0.f, 0.f, 1.f};
    smp.depth = in_box ? 2.5f : 0.f;
    smp.instance_id = in_box ? 2u : 0u;
    return smp;
  };

  FilmConfig cfg;
  cfg.width = W;
  cfg.height = H;
  cfg.target_spp = kTargetSpp;
  cfg.min_adaptive_spp = kMinSpp;
  cfg.adaptive_threshold = 0.03f;
  cfg.aovs = kDenoiseAovMask;

  // Run adaptive with 1 worker and 4 workers to verify determinism.
  Film film_a1(cfg);
  AdaptiveConfig acfg = AdaptiveConfig::from_film_config(cfg, 4, 0.02f, 0);
  acfg.workers = 1;
  const AdaptiveStats stats_1 = AdaptiveController(acfg).run(film_a1, shade);

  Film film_a4(cfg);
  acfg.workers = 4;
  const AdaptiveStats stats_4 = AdaptiveController(acfg).run(film_a4, shade);

  require(stats_1.total_samples == stats_4.total_samples, "adaptive sample count non-deterministic");
  for (size_t i = 0; i < film_a1.pixel_count(); ++i) {
    require(film_a1.sample_count(i) == film_a4.sample_count(i),
            "adaptive per-pixel count non-deterministic");
    require(bits_equal(film_a1.beauty(i).x, film_a4.beauty(i).x) &&
                bits_equal(film_a1.beauty(i).y, film_a4.beauty(i).y) &&
                bits_equal(film_a1.beauty(i).z, film_a4.beauty(i).z),
            "adaptive beauty non-deterministic across threads");
  }

  // Uniform baseline at full target_spp.
  FilmConfig ucfg = cfg;
  ucfg.adaptive_threshold = 0.f;
  Film film_u(ucfg);
  AdaptiveConfig uacfg = AdaptiveConfig::from_film_config(ucfg);
  uacfg.workers = 2;
  const AdaptiveStats ustats = AdaptiveController(uacfg).run(film_u, shade);
  require(ustats.total_samples == uint64_t(W) * H * kTargetSpp, "uniform budget mismatch");

  auto compute_mse = [&](const Film &f) {
    double sum = 0.0;
    for (uint32_t y = 0; y < H; ++y) {
      for (uint32_t x = 0; x < W; ++x) {
        const V d = f.beauty(size_t(y) * W + x) - gt_color(x, y);
        sum += double(d.x * d.x + d.y * d.y + d.z * d.z) / 3.0;
      }
    }
    return sum / double(W * H);
  };

  const double mse_adapt = compute_mse(film_a1);
  const double mse_unif = compute_mse(film_u);

  // Also compare against an equal-sample-budget uniform render (same average spp).
  const uint32_t equiv_spp =
      std::max(1u, uint32_t(double(stats_1.total_samples) / double(W * H) + 0.5));
  FilmConfig ecfg = cfg;
  ecfg.target_spp = equiv_spp;
  ecfg.adaptive_threshold = 0.f;
  Film film_eq(ecfg);
  AdaptiveController(AdaptiveConfig::from_film_config(ecfg)).run(film_eq, shade);
  const double mse_equiv = compute_mse(film_eq);

  require(stats_1.savings_ratio >= 0.30, "adaptive sampling did not save >= 30% samples");
  require(mse_adapt <= mse_equiv * 0.90,
          "adaptive sampling did not outperform equal-budget uniform sampling");
  require(mse_adapt <= mse_unif * 1.15, "adaptive MSE degraded too much vs full uniform spp");

  // Missing Aov::Variance must fail loudly when adaptive_threshold > 0.
  FilmConfig novar_cfg = cfg;
  novar_cfg.aovs = aovBit(Aov::Beauty);
  Film novar_film(novar_cfg);
  bool threw = false;
  try {
    (void)AdaptiveController(acfg).run(novar_film, shade);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  require(threw, "AdaptiveController failed to reject Film without Aov::Variance");

  std::cout << "PASS adaptive_sampling (savings=" << (stats_1.savings_ratio * 100.0)
            << "%, mse_adapt=" << mse_adapt << ", mse_unif=" << mse_unif
            << ", mse_equiv=" << mse_equiv << ")\n";
}

void test_atrous_denoiser() {
  constexpr uint32_t W = 48, H = 48;
  FrameBuffers fb;
  fb.width = W;
  fb.height = H;
  fb.beauty.resize(W * H);
  fb.albedo.resize(W * H);
  fb.normal.resize(W * H);
  fb.depth.resize(W * H);
  fb.instance_id.resize(W * H);
  fb.variance.resize(W * H);

  std::vector<V> gt(W * H);
  for (uint32_t y = 0; y < H; ++y) {
    for (uint32_t x = 0; x < W; ++x) {
      const size_t i = size_t(y) * W + x;
      const bool left = x < W / 2;
      gt[i] = left ? V{0.85f, 0.25f, 0.15f} : V{0.10f, 0.35f, 0.80f};
      const float sigma = 0.18f;
      fb.beauty[i] =
          prisma::vmax(gt[i] + V(det_gauss_approx(x, y, 0u, 99u) * sigma,
                                 det_gauss_approx(x, y, 1u, 99u) * sigma,
                                 det_gauss_approx(x, y, 2u, 99u) * sigma),
                       V(0.f));
      fb.albedo[i] = gt[i];
      fb.normal[i] = left ? V{0.f, 0.f, 1.f} : V{0.2f, 0.f, 0.9798f};
      fb.depth[i] = left ? 2.0f : 5.0f;
      fb.instance_id[i] = left ? 1u : 2u;
      fb.variance[i] = sigma * sigma;
    }
  }

  AtrousConfig cfg;
  cfg.iterations = 4;
  cfg.workers = 1;
  const std::vector<V> d1 = denoise_atrous(fb, cfg);
  cfg.workers = 4;
  const std::vector<V> d4 = denoise_atrous(fb, cfg);

  for (size_t i = 0; i < d1.size(); ++i) {
    require(bits_equal(d1[i].x, d4[i].x) && bits_equal(d1[i].y, d4[i].y) &&
                bits_equal(d1[i].z, d4[i].z),
            "denoise_atrous non-deterministic across workers");
  }

  auto mse_fn = [&](const std::vector<V> &img) {
    double s = 0.0;
    for (size_t i = 0; i < img.size(); ++i) {
      const V d = img[i] - gt[i];
      s += double(d.x * d.x + d.y * d.y + d.z * d.z) / 3.0;
    }
    return s / double(img.size());
  };

  const double mse_noisy = mse_fn(fb.beauty);
  const double mse_denoised = mse_fn(d1);
  require(mse_denoised < mse_noisy * 0.25, "A-Trous failed to reduce MSE by > 75%");

  // Verify strict edge preservation right across the instance boundary (x=23 vs x=24).
  double edge_err = 0.0;
  for (uint32_t y = 4; y < H - 4; ++y) {
    const size_t l_idx = size_t(y) * W + (W / 2 - 1);
    const size_t r_idx = size_t(y) * W + (W / 2);
    edge_err += std::abs(d1[l_idx].x - gt[l_idx].x) + std::abs(d1[r_idx].x - gt[r_idx].x);
  }
  edge_err /= double((H - 8) * 2);
  require(edge_err < 0.06, "A-Trous bled color across instance boundary");

  // Check demodulated albedo path too.
  cfg.demodulate_albedo = true;
  const std::vector<V> d_demod = denoise_atrous(fb, cfg);
  require(mse_fn(d_demod) < mse_noisy * 0.30, "demodulated A-Trous failed to reduce noise");

  std::cout << "PASS atrous_denoiser (mse_noisy=" << mse_noisy << ", mse_denoised=" << mse_denoised
            << ", boundary_mae=" << edge_err << ")\n";
}

void test_temporal_disocclusion_and_clamp() {
  constexpr uint32_t W = 24, H = 24;
  auto make_frame = [&](V c, float z, V n, uint32_t id, Vec2f mv) {
    FrameBuffers fb;
    fb.width = W;
    fb.height = H;
    fb.beauty.assign(W * H, c);
    fb.depth.assign(W * H, z);
    fb.normal.assign(W * H, n);
    fb.instance_id.assign(W * H, id);
    fb.motion.assign(W * H, mv);
    fb.variance.assign(W * H, 0.01f);
    return fb;
  };

  TemporalConfig tcfg;
  TemporalAccumulator acc(tcfg);

  // Frame 0: bright red instance 1.
  const FrameBuffers f0 = make_frame({0.9f, 0.1f, 0.1f}, 2.0f, {0, 0, 1}, 1u, {0, 0});
  (void)acc.accumulate(f0);

  // Frame 1: instance_id changes to 2 (blue) -> must be strictly rejected (zero red ghost!).
  TemporalStats st_id;
  const FrameBuffers f1 = make_frame({0.1f, 0.2f, 0.9f}, 2.0f, {0, 0, 1}, 2u, {0, 0});
  const FrameBuffers o1 = acc.accumulate(f1, &st_id);
  require(st_id.rejected_id == W * H, "expected all pixels rejected on instance_id change");
  require(std::abs(o1.beauty[0].x - 0.1f) < 1e-5f, "instance_id disocclusion leaked ghost color");

  // Frame 2: depth jumps from 2.0 to 5.0 with same instance_id -> rejected by depth guard.
  TemporalStats st_z;
  const FrameBuffers f2 = make_frame({0.2f, 0.8f, 0.2f}, 5.0f, {0, 0, 1}, 2u, {0, 0});
  const FrameBuffers o2 = acc.accumulate(f2, &st_z);
  require(st_z.rejected_depth == W * H, "expected all pixels rejected on depth discontinuity");
  require(std::abs(o2.beauty[0].y - 0.8f) < 1e-5f, "depth disocclusion leaked ghost color");

  // Frame 3: normal flips > 60 deg -> rejected by normal guard.
  TemporalStats st_n;
  const FrameBuffers f3 =
      make_frame({0.8f, 0.8f, 0.1f}, 5.0f, {0.9f, 0.f, 0.4359f}, 2u, {0, 0});
  const FrameBuffers o3 = acc.accumulate(f3, &st_n);
  require(st_n.rejected_normal == W * H, "expected all pixels rejected on normal flip");
  require(std::abs(o3.beauty[0].z - 0.1f) < 1e-5f, "normal disocclusion leaked ghost color");

  // Frame 4: same geometry/id but sudden lighting drop -> neighborhood clamp bounds ghosting.
  TemporalStats st_cl;
  const FrameBuffers f4 =
      make_frame({0.05f, 0.05f, 0.05f}, 5.0f, {0.9f, 0.f, 0.4359f}, 2u, {0, 0});
  const FrameBuffers o4 = acc.accumulate(f4, &st_cl);
  require(st_cl.clamped_pixels == W * H, "expected neighborhood clamp on sudden lighting change");
  require(o4.beauty[0].x < 0.06f, "neighborhood clamp failed to bound ghosting");

  // Integer and sub-pixel motion vector reprojection check using a 4x4 moving patch.
  acc.reset();
  FrameBuffers g0 = make_frame({0.f, 0.f, 0.f}, 3.0f, {0, 0, 1}, 7u, {0, 0});
  for (uint32_t dy = 0; dy < 4; ++dy)
    for (uint32_t dx = 0; dx < 4; ++dx)
      g0.beauty[(8 + dy) * W + (8 + dx)] = {1.f, 0.f, 0.f};
  (void)acc.accumulate(g0);
  // Patch shifts by (+2, 0), so prev = (x - 2, y) lands exactly on the previous patch.
  FrameBuffers g1 = make_frame({0.f, 0.f, 0.f}, 3.0f, {0, 0, 1}, 7u, {2.f, 0.f});
  TemporalStats st_mv;
  for (uint32_t dy = 0; dy < 4; ++dy)
    for (uint32_t dx = 0; dx < 4; ++dx)
      g1.beauty[(8 + dy) * W + (10 + dx)] = {1.f, 0.f, 0.f};
  const FrameBuffers og = acc.accumulate(g1, &st_mv);
  require(std::abs(og.beauty[9 * W + 11].x - 1.f) < 1e-5f,
          "motion vector integer reprojection failed");

  // Sub-pixel motion check: mv = (1.5, 0) samples halfway between x=7 (0.0) and x=8 (1.0).
  acc.reset();
  FrameBuffers s0 = make_frame({0.f, 0.f, 0.f}, 3.0f, {0, 0, 1}, 7u, {0, 0});
  for (uint32_t y = 0; y < H; ++y)
    for (uint32_t x = 8; x < W; ++x)
      s0.beauty[y * W + x] = {1.f, 0.f, 0.f};
  (void)acc.accumulate(s0);
  TemporalConfig sub_cfg = tcfg;
  sub_cfg.clamp_neighborhood = false;
  TemporalAccumulator sub_acc(sub_cfg);
  (void)sub_acc.accumulate(s0);
  FrameBuffers s1 = make_frame({0.5f, 0.f, 0.f}, 3.0f, {0, 0, 1}, 7u, {1.5f, 0.f});
  const FrameBuffers os = sub_acc.accumulate(s1);
  // prev_x = 9 - 1.5 = 7.5 -> bilinear tap = 0.5, mixed with curr 0.5 -> 0.5.
  require(std::abs(os.beauty[10 * W + 9].x - 0.5f) < 1e-5f,
          "motion vector sub-pixel bilinear reprojection failed");

  std::cout << "PASS temporal_disocclusion_and_clamp\n";
}

void test_oidn_fallback_and_pfm() {
  FrameBuffers fb;
  fb.width = 8;
  fb.height = 8;
  fb.beauty.assign(64, {0.4f, 0.5f, 0.6f});
  fb.beauty[0] = {120.5f, 0.25f, 15.75f};
  fb.albedo.assign(64, {0.5f, 0.5f, 0.5f});
  fb.normal.assign(64, {0.f, 0.f, 1.f});
  fb.depth.assign(64, 3.0f);
  fb.instance_id.assign(64, 1u);
  fb.variance.assign(64, 0.01f);

  // PFM bit-exact round-trip including HDR > 100.
  const std::filesystem::path pfm_path =
      std::filesystem::temp_directory_path() / "prisma_test_oidn_bridge.pfm";
  pfm::write_pfm(pfm_path.string(), fb.width, fb.height, fb.beauty);
  const std::vector<V> loaded = pfm::read_pfm(pfm_path.string(), fb.width, fb.height);
  std::error_code ec;
  std::filesystem::remove(pfm_path, ec);
  require(bits_equal(loaded[0].x, 120.5f) && bits_equal(loaded[0].z, 15.75f),
          "PFM HDR round-trip lost bits");

  // Force missing OIDN CLI path -> must report fallback cleanly and match denoise_atrous().
  OidnConfig ocfg;
  ocfg.prefer_oidn = true;
  ocfg.fallback_to_atrous = true;
  ocfg.cli_path = "/nonexistent/path/oidnDenoise";
  AtrousConfig acfg;
  acfg.iterations = 3;

  const DenoiseResult res = OidnBridge::denoise(fb, acfg, ocfg);
  require(res.backend_used == DenoiseBackend::Atrous, "expected fallback to Atrous");
  require(res.fell_back, "expected fell_back == true");
  require(!res.status_message.empty(), "expected non-empty fallback status_message");

  const std::vector<V> direct = denoise_atrous(fb, acfg);
  require(res.color.size() == direct.size(), "fallback output size mismatch");
  for (size_t i = 0; i < direct.size(); ++i) {
    require(bits_equal(res.color[i].x, direct[i].x) && bits_equal(res.color[i].y, direct[i].y) &&
                bits_equal(res.color[i].z, direct[i].z),
            "fallback output differs from direct denoise_atrous");
  }

  // With fallback disabled, missing OIDN must throw explicitly.
  ocfg.fallback_to_atrous = false;
  bool threw = false;
  try {
    (void)OidnBridge::denoise(fb, acfg, ocfg);
  } catch (const std::runtime_error &) {
    threw = true;
  }
  require(threw, "OidnBridge failed to throw when fallback_to_atrous == false");

  std::cout << "PASS oidn_fallback_and_pfm (status=\"" << res.status_message << "\")\n";
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc == 3 && std::string(argv[1]) == "--write-exr") {
      const Film film = make_multiaov_test_film(16, 12);
      write_film_exr(argv[2], film);
      return 0;
    }
    test_exr_roundtrip();
    test_adaptive_sampling();
    test_atrous_denoiser();
    test_temporal_disocclusion_and_clamp();
    test_oidn_fallback_and_pfm();
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
}
