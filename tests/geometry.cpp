#include <prisma/geometry.hpp>
#include <cassert>
#include <iostream>
#include <map>
using namespace prisma;
using namespace prisma::geometry;

// Weld positions, not normals. Every edge must be traversed once each way.
static void solidMesh(const Mesh &m, int holes = 0) {
  std::map<std::array<float, 3>, int> index;
  std::map<std::pair<int, int>, int> edges;
  double volume = 0;
  for (auto f : m.faces) {
    auto a = m.points[f.a], b = m.points[f.b], c = m.points[f.c];
    V n = cross(b.p - a.p, c.p - a.p);
    assert(dot(n, a.n + b.n + c.n) > 0);
    volume += dot(n, a.p) / 6.;
    auto id = [&](Vertex v) {
      assert(std::abs(length(v.n) - 1) < 1.e-4f);
      return index.emplace(std::array{v.p.x, v.p.y, v.p.z}, int(index.size())).first->second;
    };
    int i = id(a), j = id(b), k = id(c);
    edges[{i, j}]++;
    edges[{j, k}]++;
    edges[{k, i}]++;
  }
  assert(volume > 0);
  for (auto [pair, count] : edges) {
    assert(count == 1 && edges.contains({pair.second, pair.first}));
  }
  assert(int(index.size()) - int(edges.size()) / 2 + int(m.faces.size()) == 2 - 2 * holes);
}
int main() {
  solidMesh(box({3, 4, 6}));
  solidMesh(box({4, 1, 6}, .4f, .2f));
  solidMesh(cylinder(3, 5, .1f));
  solidMesh(sphere(2));
  solidMesh(torus(4, 1), 1);
  solidMesh(sweep(std::array<V, 4>{{{0, 0, 0}, {0, 1, 0}, {1, 2, 0}, {2, 2, 1}}}, .1f));
  auto tray = drilledPlate(13, 7, 8.3f, 2, 2.9f);
  solidMesh(tray, 91);
  tray.build();
  solidMesh(mirror(tray, 2), 91);
  solidMesh(mirror(sphere(7), 1));
  for (int i = -6; i <= 6; i++)
    for (int j = -3; j <= 3; j++) {
      V p{i * 8.3f, 2, j * 8.3f};
      assert(tray.trace({p, {0, -1, 0}}).id == -1);
      assert(tray.trace({p + V(3.7f, 0, .1f), {0, -1, 0}}).id >= 0);
      assert(tray.trace({p - V(0, 2, 0), unit(V(1, 0, .03f))}).id >= 0);
    }
  auto invalid = [](auto make) {
    try {
      make();
      assert(false);
    } catch (const std::invalid_argument &) {
    }
  };
  invalid([] { checkProfile({}, false); });
  invalid([] { mirror(sphere(1), -1); });
  invalid([] { drilledPlate(1, 1, 9, 1, 1.e-20f); });
  invalid([] { drilledPlate(2, 1, 10, 2, 5); });
  invalid([] { box({1, -1, 1}); });
  invalid([] { cylinder(0, 3); });
  invalid([] { sphere(1, 2); });
  invalid([] { torus(1, 2); });
  invalid([] { sweep(std::array<V, 2>{}, 1); });
  invalid([] { extrude(std::array<V, 3>{}, 1); });
  invalid([] { lathe(std::array<Section, 2>{{{2, 10}, {2, 0}}}); });
  invalid([] { lathe(std::array<Section, 4>{{{2, 0}, {3, 4}, {3, 2}, {2, 6}}}); });
  // A coarse circle becomes round, corners and straight walls survive.
  auto round = curve(std::array<Section, 5>{{{0, -10}, {7.0711f, -7.0711f}, {10, 0}, {7.0711f, 7.0711f}, {0, 10}}});
  assert(round.size() > 20 && !round.front().radius && !round.back().radius);
  for (auto s : round)
    assert(abs(hypotf(s.radius, s.y) - 10) < .06f);
  std::array<Section, 4> can{{{0, 0}, {20, 0}, {20, 50}, {0, 50}}};
  assert(curve(can).size() == can.size());
  for (auto s : curve(std::array<Section, 5>{{{18, 0}, {20, 2}, {20, 98}, {18, 100}, {12, 101}}}))
    assert(s.radius < 20.02f && s.y >= 0 && s.y <= 101);
  std::array<Section, 5> cup{{{17, 0}, {19, 1}, {20, 4}, {18, 4}, {15, 2}}};
  assert(curve(cup, true).size() > 5);
  for (auto s : curve(cup, true))
    assert(s.y >= 0 && s.y <= 4);
  solidMesh(lathe(round, 64, false, true, sharpCorner));
  std::vector<V> zigzag;
  for (int i = 0; i < 512; i++)
    zigzag.push_back({float(i % 2), float(i), 0});
  assert(curve(zigzag).size() <= 512);
  solidMesh(sweep(curve(std::array<V, 3>{{{0, 0, 0}, {0, 9, 0}, {9, 9, 0}}}), 1));
  std::cout << "PASS geometry: winding, volume, welded incidence, Euler and bore rays\n";
}
