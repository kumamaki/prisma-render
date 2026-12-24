#include <prisma/geometry.hpp>
#include <prisma/product.hpp>
#include <algorithm>
#include <cstdlib>
#include <iostream>

using namespace prisma;
using namespace prisma::product;

namespace {
void check(bool ok, const char *what) {
  if (!ok) {
    std::cerr << "FAIL " << what << "\n";
    std::exit(1);
  }
}

bool neuralAvailable() {
  try {
    Oidn::shared();
    return true;
  } catch (const std::invalid_argument &) {
    return false;
  }
}

openpbr::Params glass(float roughness, V scatter, V extinctionColor, float depth) {
  openpbr::Params p;
  p.transmission_weight = 1;
  p.specular_ior = 1.5f;
  p.specular_roughness = roughness;
  p.transmission_color = extinctionColor;
  p.transmission_depth = depth;
  p.transmission_scatter = scatter;
  p.transmission_scatter_anisotropy = .4f;
  return p;
}

struct Mean {
  Radiance light, page;
  V clear;
};
template <class S> Mean average(const S &stage, Ray ray, int count, int events = 96) {
  Shot shot;
  shot.max_events = events;
  Tracer<S> tracer(stage, shot);
  std::vector<product::detail::Arrival> rows(64);
  prisma::detail::parallelRows(64, defaultWorkers(), [&](int row) {
    for (int i = 0; i < count / 64; ++i) {
      auto a = tracer.camera(ray, {hash32(uint32_t(row)), i});
      rows[size_t(row)].light += a.light;
      rows[size_t(row)].page += a.page;
      rows[size_t(row)].clear += a.clear;
    }
  });
  Mean m;
  for (auto &r : rows) {
    m.light += r.light.scaled(V(1.f / count));
    m.page += r.page.scaled(V(1.f / count));
    m.clear += r.clear / float(count);
  }
  return m;
}

// A lossless scattering block in uniform light is invisible, although it hides the page. Rough
// faces may lose a little to facet shadowing, but they never add light.
void scatteringConservesEnergy() {
  Mesh mesh = geometry::box({1, 1, 1});
  for (auto &f : mesh.faces)
    f.kind = Crystal;
  mesh.build();
  struct Case {
    float roughness, least, most;
  };
  for (auto c : {Case{0, .99f, 1.01f}, Case{.3f, .92f, 1.f}}) {
    Dielectric block(1, glass(c.roughness, V(1), V(expf(-1.f)), .12f));
    Stage stage{mesh,
                {},
                {},
                std::nullopt,
                [&](const Vertex &) -> const Dielectric & { return block; },
                [](const Vertex &, V n) { return Opaque{V(0), n}; },
                [](V, bool) { return V(1); }};
    auto m = average(stage, {{.13f, .21f, 5}, {0, 0, -1}}, 1 << 16, 4000);
    float total = m.light.studio.x + m.page.studio.x;
    check(m.clear.x < .05f, "scattering glass hides what is behind it");
    check(total > c.least && total < c.most, "lossless scattering returns all uniform light");
  }
}

// The same panel, once as a sampled softbox and once as room light found only by chance.
void softboxMatchesBruteForce() {
  Mesh mesh = geometry::sphere(1, 48);
  mesh.build();
  auto noGlass = [](const Vertex &) -> const Dielectric & { throw std::logic_error("no glass"); };
  auto clay = [](const Vertex &, V n) { return Opaque{V(.6f, .5f, .4f), n, .7f}; };
  const V toward = unit(V(1, 1.2f, .8f)), radiance(9, 8, 7);
  const float distance = 2000, side = 1400;
  Softbox box(toward * distance, V(0), radiance, side, side, 1, 1, 0);
  Stage sampled{mesh, {box}, {}, std::nullopt, noGlass, clay, [](V, bool) { return V(.1f); }};
  auto panel = [&](V d, bool) {
    float facing = -dot(d, box.normal);
    if (facing <= 0)
      return V(.1f);
    V p = d * (distance / facing) - box.p;
    bool inside = abs(dot(p, box.axis)) < side * .5f && abs(dot(p, box.up)) < side * .5f;
    return inside ? radiance : V(.1f);
  };
  Stage chance{mesh, {}, {}, std::nullopt, noGlass, clay, panel};
  Ray ray{{.35f, .3f, 5}, {0, 0, -1}};
  V a = average(sampled, ray, 1 << 18).light.studio, b = average(chance, ray, 1 << 20).light.studio;
  check(photo::luma(b) > .5f && length(a - b) < .01f * length(b),
        "sampled softbox agrees with brute force");
}

// An accent light sealed in frosted glass: sampled as an orb, or found by chance as a mesh.
void sealedAccentMatchesBruteForce() {
  const V center(.2f, 0, .1f), radiance(20, 8, 1);
  const float radius = .15f;
  auto block = [] {
    Mesh m = geometry::box({1.2f, 1, 1});
    for (auto &f : m.faces)
      f.kind = Crystal;
    return m;
  };
  Mesh bare = block(), full = block(), ball = geometry::sphere(radius, 64);
  int base = int(full.points.size());
  for (auto &v : ball.points)
    full.put({v.p + center, v.n});
  for (auto &f : ball.faces)
    full.face(base + f.a, base + f.b, base + f.c, Accent);
  bare.build();
  full.build();
  Dielectric frosted(1, glass(.3f, V(.98f), V(expf(-1.f)), .2f));
  auto pick = [&](const Vertex &) -> const Dielectric & { return frosted; };
  auto emit = [&](const Vertex &, V n) { return Opaque{V(0), n, .8f, 0, 0, radiance}; };
  auto dark = [](V, bool) { return V(0); };
  Stage sampled{bare, {}, {{center, radius, radiance}}, std::nullopt, pick, emit, dark};
  Stage chance{full, {}, {}, std::nullopt, pick, emit, dark};
  Ray ray{{-.2f, .15f, 5}, {0, 0, -1}};
  V a = average(sampled, ray, 1 << 18).light.accent, b = average(chance, ray, 1 << 20).light.accent;
  check(b.x > .1f && length(a - b) < .02f * length(b), "sealed accent agrees with brute force");
}

float toSrgb(double x) {
  return float(x <= .0031308 ? 12.92 * x : 1.055 * std::pow(x, 1 / 2.4) - .055);
}
double toLinear(double x) { return x <= .04045 ? x / 12.92 : std::pow((x + .055) / 1.055, 2.4); }

// Composited by a browser in sRGB, a flat area must average to the light it stands for, even
// between two display steps. That is what keeps slow fades free of rings.
void layersReproduceTheTarget() {
  struct Case {
    const char *name;
    V keep, accent; // page light kept, and accent light added, as fractions of the page
    float clear;
  };
  const Case cases[] = {{"open page", V(1), V(0), 1},
                        {"shadow", V(.55f, .56f, .58f), V(0), 1},
                        {"added light", V(1.06f, 1.03f, 1.01f), V(0), 1},
                        {"end of a fade", V(1.004f, 1.003f, 1.002f), V(.003f, .001f, 0), 1},
                        {"tinted glass", V(.42f, .61f, .55f), V(0), .42f},
                        {"accent on a shadow", V(.5f), V(.4f, .18f, .02f), 1},
                        {"accent behind glass", V(.3f, .34f, .33f), V(.6f, .25f, .03f), .3f}};
  constexpr int side = 64, count = side * side;
  for (V page : {V(240, 236, 228) / 255.f, V(16, 12, 9) / 255.f})
    for (auto &c : cases) {
      V linear(float(toLinear(page.x)), float(toLinear(page.y)), float(toLinear(page.z)));
      auto fill = [](auto value) { return std::vector(size_t(count), value); };
      Plates plates{side,
                    side,
                    fill(V(0)),
                    fill(V(0)),
                    fill(linear * c.keep),
                    fill(linear * c.accent),
                    fill(c.clear),
                    fill(0.f)};
      auto layers = develop(plates, 1, page);
      auto over = [](const uint8_t *t, V under) {
        float a = t[3] / 255.f;
        return V(t[0], t[1], t[2]) * (a / 255) + under * (1 - a);
      };
      V base, lit;
      float opacity = 0;
      for (size_t i = 0; i < count; ++i) {
        opacity = max(opacity, (layers.base[i * 4 + 3] + layers.glow[i * 4 + 3]) / 255.f);
        V shown = over(&layers.base[i * 4], page);
        base += shown / float(count);
        lit += over(&layers.glow[i * 4], shown) / float(count);
      }
      // An 8-bit texel colour is off by half a step at most, scaled by its opacity.
      const float tolerance = (.05f + .5f * opacity) / 255;
      for (int k = 0; k < 3; ++k) {
        float wantBase = toSrgb(min(1.0, double(linear[k]) * c.keep[k]));
        float wantLit = toSrgb(min(1.0, double(linear[k]) * (c.keep[k] + c.accent[k])));
        if (abs(base[k] - wantBase) > tolerance || abs(lit[k] - wantLit) > tolerance) {
          std::cerr << "FAIL " << c.name << " channel " << k << ": base " << base[k] * 255 << "/"
                    << wantBase * 255 << ", lit " << lit[k] * 255 << "/" << wantLit * 255 << "\n";
          std::exit(1);
        }
      }
      if (c.clear == 1 && c.keep.x == 1 && c.accent.x == 0)
        check(std::all_of(layers.base.begin(), layers.base.end(), [](int b) { return b == 0; }) &&
                  layers.base == layers.glow,
              "an untouched page stays transparent");
    }
}

// A half-covered pixel is the average of the full object and the page, with no bright outline.
void silhouettesBlend() {
  const V page = V(240, 236, 228) / 255.f, light(.5f, .45f, .4f);
  auto shown = [&](float covered) {
    V behind(float(toLinear(page.x)), float(toLinear(page.y)), float(toLinear(page.z)));
    Plates p{
        1,        1, {light * covered}, {V(0)}, {behind * (1 - covered)}, {V(0)}, {1 - covered},
        {covered}};
    auto t = develop(p, 1, page).base;
    float a = t[3] / 255.f;
    return V(t[0], t[1], t[2]) * (a / 255) + page * (1 - a);
  };
  V object = shown(1), half = shown(.5f);
  for (int k = 0; k < 3; ++k)
    check(abs(half[k] - toSrgb(.5 * toLinear(object[k]) + .5 * toLinear(page[k]))) < 2.f / 255,
          "a silhouette pixel blends object and page");
}

// An outline pixel shows its surface at the brightness of the pixels just inside, even when each
// pixel holds only a few noisy samples.
void outlinesAreClean() {
  Mesh mesh = geometry::box({1, 1, 1});
  for (auto &f : mesh.faces)
    f.kind = Crystal;
  mesh.build();
  Dielectric frosted(1, glass(.3f, V(.98f), V(expf(-1.f)), .2f));
  Stage stage{mesh,
              {},
              {{{0, 0, .1f}, .1f, V(40)}},
              std::nullopt,
              [&](const Vertex &) -> const Dielectric & { return frosted; },
              [](const Vertex &, V n) { return Opaque{V(0), n}; },
              [](V, bool) { return V(0); }};
  // Rolled, so the outline crosses pixels at every coverage.
  Lens lens({0, 0, 6}, {0, 0, 0}, 18, 0, unit(V(.3f, 1, 0)));
  Shot shot;
  shot.width = shot.height = 96;
  shot.spp = 16;
  auto plates = expose(stage, lens, shot);
  float error = 0;
  int outline = 0;
  for (int y = 2; y < 94; ++y)
    for (int x = 2; x < 94; ++x) {
      size_t i = size_t(y) * 96 + x;
      if (plates.covered[i] < .25f || plates.covered[i] == 1)
        continue;
      float inside = 0;
      int count = 0;
      for (int dy = -2; dy <= 2; ++dy)
        for (int dx = -2; dx <= 2; ++dx)
          if (size_t j = size_t(y + dy) * 96 + x + dx; plates.covered[j] == 1) {
            inside += plates.accent[j].x;
            ++count;
          }
      if (!count)
        continue;
      error += abs(plates.accent[i].x / plates.covered[i] * count / inside - 1);
      ++outline;
    }
  check(outline > 100, "the scene has an outline");
  check(error / outline < .1f, "outlines carry no sampling noise");
}

// One still with floor, glass and accent: same bytes for any worker count, shadow under the
// object, and an untouched page away from it.
void stillIsDeterministicAndGrounded() {
  Mesh mesh = geometry::roundedBlock({.8f, .5f, .8f}, .05f);
  int stone = int(mesh.points.size());
  Mesh side = geometry::roundedBlock({.8f, .5f, .8f}, .05f);
  for (auto &f : mesh.faces)
    f.kind = Crystal;
  for (auto &v : mesh.points)
    v.p = v.p + V(.45f, .7f, 0);
  for (auto &v : side.points)
    mesh.put({v.p + V(-.45f, .7f, 0), v.n});
  for (auto &f : side.faces)
    mesh.face(stone + f.a, stone + f.b, stone + f.c, Solid);
  mesh.build();
  Dielectric frosted(1, glass(.25f, V(.98f), V(expf(-1.02f)), .15f));
  Floor floor;
  floor.reach_x = floor.reach_z = 1;
  Stage stage{mesh,
              {Softbox({5, 7, 3}, {0, .7f, 0}, V(60), 2, 2, 1, 1, 0)},
              {{{.5f, .7f, 0}, .05f, V(60, 24, 2)}},
              floor,
              [&](const Vertex &) -> const Dielectric & { return frosted; },
              [](const Vertex &, V n) { return Opaque{V(.5f), n}; },
              [](V, bool) { return V(.3f); }};
  Lens lens({0, 2.4f, 8}, {0, .5f, 0}, 30, 0, {0, 1, 0}, 4.f / 3);
  Shot shot;
  shot.width = 96;
  shot.height = 72;
  shot.spp = 24;
  shot.page = V(240, 236, 228) / 255.f;
  auto take = [&](int workers) {
    shot.workers = workers;
    return develop(expose(stage, lens, shot), 1, shot.page);
  };
  auto one = take(1), many = take(7);
  check(one.base == many.base && one.glow == many.glow, "worker count does not change the still");
  auto alpha = [&](int x, int y) { return one.base[(size_t(y) * 96 + x) * 4 + 3]; };
  int darkest = 0;
  for (int x = 24; x < 60; ++x)
    darkest = max(darkest, int(alpha(x, 50)));
  check(alpha(2, 40) == 0 && alpha(93, 40) == 0, "the open floor leaves the page untouched");
  check(darkest > 20, "the object casts a shadow on the page");
}

// A block seen at two places while the shutter is open leaves half of itself in each, and all of
// itself where the two overlap.
void movementBlurs() {
  auto blockAt = [](float x) {
    Mesh mesh = geometry::box({1, 1, 1});
    for (auto &v : mesh.points)
      v.p.x += x;
    mesh.build();
    return mesh;
  };
  const Mesh left = blockAt(-.4f), right = blockAt(.4f);
  auto stageOf = [](const Mesh &mesh) {
    return Stage{mesh,
                 {},
                 {},
                 std::nullopt,
                 [](const Vertex &) -> const Dielectric & { throw std::logic_error("no glass"); },
                 [](const Vertex &, V n) { return Opaque{V(.5f), n}; },
                 [](V, bool) { return V(1); }};
  };
  Lens lens({0, 0, 6}, {0, 0, 0}, 25);
  Shot shot;
  shot.width = shot.height = 32;
  shot.spp = 16;
  Exposure exposure(shot, 2);
  exposure.add(stageOf(left), lens);
  exposure.add(stageOf(right), lens);
  const auto plates = exposure.finish();
  auto covered = [&](int x) { return plates.covered[size_t(16) * 32 + x]; };
  check(covered(8) == .5f && covered(23) == .5f, "each place shows half of a moving block");
  check(covered(15) == 1, "a block that never leaves a pixel stays solid there");
}

// On a wide picture, so a filter that mixes up width and height fails too.
void neuralFilterRemovesNoise() {
  if (!neuralAvailable()) {
    std::cout << "SKIP neural filter: Open Image Denoise is not installed\n";
    return;
  }
  Mesh mesh = geometry::roundedBlock({2.4f, .8f, .8f}, .05f);
  for (auto &v : mesh.points)
    v.p.y += .5f;
  mesh.build();
  Floor floor;
  floor.reach_x = floor.reach_z = 2;
  Stage stage{mesh,
              {Softbox({5, 7, 3}, {0, .5f, 0}, V(60), 2, 2, 1, 1, 0)},
              {},
              floor,
              [](const Vertex &) -> const Dielectric & { throw std::logic_error("no glass"); },
              [](const Vertex &, V n) { return Opaque{V(.5f), n}; },
              [](V, bool) { return V(.3f); }};
  Lens lens({0, 2.4f, 8}, {0, .5f, 0}, 16, 0, {0, 1, 0}, 2);
  auto take = [&](int spp, Denoiser denoiser) {
    Shot shot;
    shot.width = 128;
    shot.height = 64;
    shot.spp = spp;
    shot.denoiser = denoiser;
    return expose(stage, lens, shot).studio;
  };
  const auto truth = take(1024, Denoiser::None);
  auto error = [&](const std::vector<V> &image) {
    double sum = 0;
    for (size_t i = 0; i < image.size(); ++i)
      sum += sq(length(image[i] - truth[i]));
    return sum;
  };
  check(error(take(8, Denoiser::Neural)) < .3 * error(take(8, Denoiser::None)),
        "the neural filter removes most of the noise");
}
} // namespace

int main() {
  layersReproduceTheTarget();
  silhouettesBlend();
  scatteringConservesEnergy();
  softboxMatchesBruteForce();
  sealedAccentMatchesBruteForce();
  outlinesAreClean();
  stillIsDeterministicAndGrounded();
  movementBlurs();
  neuralFilterRemovesNoise();
  std::cout << "PASS product: layers, silhouettes, outlines, scattering energy, light sampling, "
               "floor, determinism and movement\n";
}
