#include <prisma/dynamics.hpp>
#include <prisma/hull.hpp>
#include <cassert>
#include <map>
#include <iostream>
using namespace prisma;

static void closed(const Mesh &mesh) {
  assert(!mesh.faces.empty());
  std::map<std::pair<int, int>, int> edges;
  float volume = 0;
  for (auto f : mesh.faces) {
    for (auto e : {std::pair{f.a, f.b}, std::pair{f.b, f.c}, std::pair{f.c, f.a}})
      edges[e]++;
    volume += dot(mesh.points[f.a].p, cross(mesh.points[f.b].p, mesh.points[f.c].p)) / 6;
  }
  assert(volume > 0);
  for (auto [e, n] : edges) {
    auto reverse = std::pair{e.second, e.first};
    assert(n == 1 && edges.at(reverse) == 1);
  }
  for (auto &v : mesh.points)
    assert(abs(length(v.n) - 1) < 1e-4f);
}

template <class F> static void rejects(F f) {
  bool ok = false;
  try {
    f();
  } catch (const std::invalid_argument &) {
    ok = true;
  }
  assert(ok);
}

static void silhouettes() {
  sculpt::Silhouette ring{{"111111", "110011", "100001", "100001", "110011", "111111"}};
  auto depths = ring.inflate();
  assert(depths.size() == 36 && depths[0] > 0 && depths[15] == 0);
  for (int i = 0; i < 36; ++i)
    assert(depths[i] == depths[35 - i] && depths[i] <= 1);
  closed(sculpt::visualHull({50, 55, 18}, ring, {}, 36, true));
  closed(sculpt::visualHull({50, 55, 18}, ring, {}, 36));
  rejects([&] { sculpt::visualHull({50, 55, 18}, ring, ring, 36, true); });
  rejects([] { sculpt::Silhouette{{"01", "111"}}.inflate(); });
  rejects([] { sculpt::Silhouette{{"00", "00"}}.inflate(); });
  // An ambiguous face requires the tetrahedral fallback. Reuse of edge
  // slots must never join different layers or create uncapped seams.
  sculpt::Grid lattice({V(-4), V(4)}, 16, 1);
  lattice.sample([](V v) {
    if (max({abs(v.x), abs(v.y), abs(v.z)}) >= 3)
      return 1.f;
    return sinf(3 * v.x) * sinf(3 * v.y) + .03f;
  });
  closed(lattice.surface());
}

int main() {
  using namespace dynamics;
  silhouettes();
  auto shell = sculpt::sculpt({{{}, V(20)}, {{}, V(10), true}}, 1, 36);
  closed(shell);
  auto joined = sculpt::sculpt({{{}, V(20, 16, 22)}, {{24, 0, 0}, V(15)}}, 4, 42);
  closed(joined);
  Cloth sheet(18, 16, 90, 90, 0, 1);
  Cloth skirt(28, 16, 42, 50, 2, 1.7);
  auto fixed = skirt.p;
  for (int i = 0; i < 25; i++) {
    sheet.advance(1.f / 120, V(0, -9810, 0), -32, {{{0, -30, 0}, 21}});
    skirt.advance(1.f / 120, V(800, -9810, 0), -80, {});
  }
  for (auto p : sheet.p)
    assert(p.y >= -32 && length(p - V(0, -30, 0)) >= 20.999f);
  for (int i = 0; i < 28; i++)
    assert(length(skirt.p[i] - fixed[i]) == 0);
  assert(length(skirt.p.back() - fixed.back()) > .2f);
  assert(sheet.mesh().faces.size() == 17 * 15 * 2 && skirt.mesh().faces.size() == 28 * 15 * 2);
  Liquid water(5, 5, {0, -40, 0});
  closed(water.mesh(40));
  rejects([&] { water.advance(0, V(), -10, 5, {}); });
  rejects([&] { water.advance(.01f, V(), -10, -5, {}); });
  for (int i = 0; i < 18; i++)
    water.advance(1.f / 120, V(0, -9810, 0), -48, 45, {});
  for (auto p : water.p)
    assert(p.y >= -45.5f && abs(p.x) <= 45 && abs(p.z) <= 45);
  assert(water.p.size() == 125);
  auto surface = water.mesh(48);
  std::cout << "sculpt, cloth, liquid: " << surface.faces.size() << " fluid faces\n";
}
