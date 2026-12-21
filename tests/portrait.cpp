#include <prisma/portrait.hpp>
#include <cassert>
#include <iostream>

using namespace prisma;
using namespace prisma::portrait;

template <class F> void rejects(F f) {
  try {
    f();
  } catch (const std::invalid_argument &) {
    return;
  }
  assert(false);
}

int main() {
  V texels[] = {0, 1, .25f, .75f, .5f, .125f};
  Reference image(texels, 3, 2);
  assert(image.sample(-1, 2).x == .75f);
  assert(image.sample(.5f, .5f).x == .5625f);
  assert(image.sample(20, 0).x == .25f);
  rejects([&] { Reference bad(texels, 2, 2); });
  rejects([&] { image.sample(NAN, 0); });
  Projection projector{{5, 2, 1}, {2, 0, 0}, {0, -1, 0}};
  assert(projector.color(image, {5.5f, 2, 1}, {0, 0, 1}, .1f).x == 1);
  assert(projector.color(image, {5.5f, 2, -1}, {0, 0, -1}, .1f).x == .1f);

  rejects([&] { Projection{}.color(image, {}, {0, 0, 1}, 0); });
  // Known parallel stripes; the sign comes from the guide, never the gradient.
  std::array<V, 121> stripes{};
  Reference chart(stripes, 11, 11);
  V guide = unit({.5f, -1, 0});
  assert(length(chart.direction(0, 0, guide) - guide) < 1.e-5f);
  for (int i = 0; i < 121; ++i)
    stripes[i] = float(i % 11) / 10;
  assert(chart.direction(5, 5, guide).y < -.999f);
  assert(chart.direction(5, 5, -guide).y > .999f);
  rejects([&] { chart.direction(5, 5, {}); });
  for (int i = 0; i < 121; ++i)
    stripes[i] = float(i / 11) / 10;
  assert(chart.direction(5, 5, guide).x > .999f);
  V path[10];
  auto n =
      comb(chart, path, {1, 5, 0}, 1, [](V) { return V{1, 0, 0}; }, [](V p) { return p.x < 6; });
  assert(n == 5 && path[4].x == 5);

  Section rows[] = {{0, -2, 2, 0, 3}, {3, -3, 3, 0, 4}, {6, -2, 2, 0, 3}};
  Profile skull(rows);
  auto flat = [](float, float) { return 0.f; };
  auto bump = [](float, float) { return .5f; };
  assert(skull.section(-2).left == -2 && skull.section(12).right == 2);
  Root root = skull.attach(0, 3, bump);
  assert(length(root.p - V(0, -3, 4.5f)) < 1.e-5f && root.n.z > .999f);
  assert(skull.attach(4, 3, flat).n.x > .99f);
  assert(abs(skull.point(3, pi, bump).z + 4) < 1.e-5f);
  rows[1].y = 0;
  rejects([&] { Profile bad(rows); });
  Mesh mesh;
  skull.append(mesh, 32, 9, bump);
  mesh.build();
  auto hit = mesh.trace({{0, -3, 10}, {0, 0, -1}});
  assert(hit.id >= 0 && abs(hit.t - 5.5f) < .0001f && mesh.normal(hit).z > .99f);

  Mesh hair;
  Root lock[] = {{{0, 0, 0}, {0, 0, 1}}, {{0, 1, 0}, {0, 1, 0}}, {{0, 2, 0}, {0, 0, 1}}};
  ribbon(hair, lock, .5f, {.2f, 0, 0}, .1f);
  assert(hair.points.size() == 6 && hair.faces.size() == 4);
  assert(abs(length(hair.points[5].p - hair.points[4].p) - .1f) < 1.e-5f);
  for (auto &v : hair.points)
    assert(length(v.n) > .99f && abs(dot(v.local, v.n)) < 1.e-5f);
  rejects([&] { ribbon(hair, lock, 0); });
  rejects([&] { ribbon(hair, lock, .1f, {}, -1); });
  lock[1] = lock[0];
  rejects([&] { ribbon(hair, lock, .5f); });
  assert(hair.points.size() == 6);
  hair.build();
  auto strand = hair.trace({{0, .5f, 2}, {0, 0, -1}});
  assert(strand.id >= 0 && hair.faces[strand.id].kind == Accent);
  assert(abs(hair.sample(strand).attr.x - .2f) < 1.e-5f);
  assert(coverage(texels, 3, {0, 0, 2, 2}) == .5625);
  rejects([&] { coverage(texels, 3, {0, 0, 4, 2}); });
  rejects([&] { coverage(texels, 3, {0, 0, 0, 1}); });
  assert(length(skin(.5f, {1, 2, 3}, 0).bump) == 0);
  std::cout << "PASS portrait projection, comb, profile, ribbon, skin and coverage\n";
}
