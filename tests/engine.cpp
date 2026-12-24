// Properties the fast paths must keep: exact hits, stratification, valid PDFs.
#include "../studio/look.hpp"
#include <prisma/mesh.hpp>
#include <prisma/radiance.hpp>
#include <iostream>
#include <set>
using namespace prisma;

static void require(bool ok, const char *what) {
  if (!ok)
    throw std::runtime_error(what);
}

static void hierarchy() {
  Stream random{7};
  Mesh m;
  auto triangle = [&](V a, V b, V c, Kind k) {
    int i = m.put({a});
    m.put({b});
    m.put({c});
    m.face(i, i + 1, i + 2, k);
  };
  for (int i = 0; i < 4000; ++i) {
    V c = random.rnd() * 10;
    auto p = [&] { return c + (random.rnd() - V(.5f)) * .7f; };
    triangle(p(), p(), p(), i % 5 ? Solid : i % 2 ? Crystal : Air);
  }
  // Coincident copies and overlapping coplanar triangles: where
  // surfaces coincide, the wide tree must return the same hit as the binary one.
  for (int i = 0; i < 30; ++i)
    triangle({2, 2, 5}, {8, 2, 5}, {5, 8, 5}, Solid);
  for (int i = 0; i < 300; ++i) {
    auto p = [&] { return V{random.next() * 10, random.next() * 10, 5}; };
    triangle(p(), p(), p(), Solid);
  }
  int reordered = 0;
  auto verify = [&] {
    int hits = 0;
    for (int i = 0; i < 6000; ++i) {
      V o = random.rnd() * 14 - V(2), target = random.rnd() * 10;
      Ray ray{o, unit(target - o)};
      if (i % 7 == 0)
        ray.d = {0, 0, i % 2 ? 1.f : -1.f};
      const uint32_t select = i % 3 ? visible : solid;
      const float stop = i % 4 ? 1e15f : 5.f;
      Hit best{stop};
      for (int j = 0; j < int(m.faces.size()); ++j) {
        const auto &f = m.faces[j];
        if (!((1u << f.kind) & select))
          continue;
        V a = m.points[f.a].p, ab = m.points[f.b].p - a, ac = m.points[f.c].p - a;
        V p = cross(ray.d, ac), s = ray.o - a;
        float det = dot(ab, p);
        if (abs(det) < 1e-16f)
          continue;
        float d = 1 / det, u = dot(s, p) * d;
        V q = cross(s, ab);
        float v = dot(ray.d, q) * d, t = dot(ac, q) * d;
        if (u >= 0 && u <= 1 && v >= 0 && u + v <= 1 && t > eps && t < best.t)
          best = {t, u, v, j};
      }
      auto h = m.trace(ray, select, stop);
      auto old = m.traceBinary(ray, select, stop);
      require(abs(h.t - best.t) <= 1e-5f * best.t && (h.id < 0) == (best.id < 0),
              "closest hit differs from brute force");
      require(h.id == old.id && h.t == old.t && h.u == old.u && h.v == old.v,
              "wide and binary trees disagree");
      reordered += h.id != best.id;
      for (float end : {stop, h.t})
        require((m.trace<true>(ray, select, end).id >= 0) ==
                    (m.traceBinary<true>(ray, select, end).id >= 0),
                "occlusion differs");
      hits += h.id >= 0;
    }
    return hits;
  };
  m.build();
  int hits = verify();
  for (auto &p : m.points)
    p.p = turn(p.p, .3f) * 1.1f;
  m.refit();
  int again = verify();
  require(reordered > 100, "the ties are not exercised");
  std::cout << "PASS hierarchy: " << hits << " + " << again << " hits equal brute force, "
            << reordered << " ties resolved as in the binary tree\n";
}

static void sequence() {
  // Every aligned power-of-two block of one pixel, and every aligned square of
  // pixels, is a (0, m, 2) net: one sample in each elementary interval.
  for (int pair = 0; pair < 9; ++pair)
    for (int bits : {4, 6, 8, 10})
      for (uint32_t block : {0u, 5u, 77u})
        for (int across = 0; across <= bits; ++across) {
          std::set<int> cells;
          for (uint32_t j = 0; j < 1u << bits; ++j) {
            uint32_t order = (block << bits) + j;
            int x = int(blue::sample(order, pair, 0, 3) * (1 << across));
            int y = int(blue::sample(order, pair, 1, 3) * (1 << (bits - across)));
            cells.insert(y << across | x);
          }
          require(cells.size() == 1u << bits, "Sobol net property");
        }
  std::cout << "PASS blue-noise sequence: elementary intervals at every scale\n";
}

static void panorama() {
  constexpr int W = 16, H = 8;
  std::string hdr = "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 8 +X 16\n";
  Stream random{4};
  for (int y = 0; y < H; ++y) {
    hdr += {char(2), char(2), char(0), char(W)};
    for (int k = 0; k < 4; ++k) {
      hdr += char(W);
      for (int x = 0; x < W; ++x)
        hdr += k == 3 ? char(y == 2 ? 0 : 128 + int(random.next() * 4)) : char(random.next() * 255);
    }
  }
  std::istringstream in(hdr);
  photo::Panorama env(in, .4f);
  double area = 0;
  constexpr int N = 512;
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) {
      float pdf = 0, check = 0;
      V d = env.sample((i + .5f) / N, (j + .5f) / N, pdf);
      env.lookup(d, check);
      require(pdf > 0 && abs(length(d) - 1) < 1e-5f, "environment direction");
      // A direction within rounding of a texel edge may look up its neighbour.
      area += abs(check - pdf) < 1e-4f * pdf ? 1. / pdf : 0;
    }
  area /= N * N; // the seven lit rows of eight
  double lit = 4 * pi - tau * (std::cos(pi * 2 / 8.) - std::cos(pi * 3 / 8.));
  require(std::abs(area / lit - 1) < .02, "environment PDF does not integrate to its solid angle");
  std::cout << "PASS panorama: two-coordinate sampling matches its density\n";
}

static void looks() {
  using workbench::Look;
  for (int curve : {Look::Aces, Look::AgX, Look::Punchy, Look::Neutral}) {
    Look look{curve, 1, 0};
    int last = -1;
    for (int i = 0; i < 200; ++i) {
      auto rgb = look.develop({V(.0005f * powf(1.08f, float(i)))}, 1);
      auto g = static_cast<unsigned char>(rgb[1]);
      require(rgb[0] == rgb[1] || abs(int(static_cast<unsigned char>(rgb[0])) - g) <= 1,
              "neutral axis");
      require(g >= last, "tone curve is not monotonic");
      last = g;
    }
    require(last > 235, "highlights never reach display white");
  }
  // Khronos Neutral keeps a mid-range product colour within the 4% toe offset.
  V c = Look::neutral({.3f + .04f, .1f + .04f, .2f + .04f});
  require(abs(c.x - Look::encode(.3f)) + abs(c.y - Look::encode(.1f)) < 1e-4f, "neutral colour");
  std::vector<V> image(64 * 64, V(.2f));
  image[32 * 64 + 32] = V(500);
  double before = 0, after = 0;
  for (V v : image)
    before += v.x;
  Look{0, 1, .1f}.scatter(image, 64);
  for (V v : image)
    after += v.x;
  require(std::abs(after / before - 1) < .05, "glare does not conserve energy");
  std::cout << "PASS looks: monotonic neutral curves and energy-preserving glare\n";
}

int main() {
  hierarchy();
  sequence();
  panorama();
  looks();
}
