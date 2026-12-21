#pragma once
#include <prisma/portrait.hpp>

namespace mira {
using namespace prisma;
using namespace prisma::portrait;
// All landmarks belong to this example, in pixels of the 1254-square chart.
// The back of each section and the unobserved depths are estimates.
constexpr Section head[] = {
    {19, 592, 666, -50, 15},   {31, 545, 720, -50, 86},   {52, 487, 774, -47, 159},
    {86, 427, 820, -40, 207},  {128, 405, 877, -38, 251}, {170, 345, 917, -32, 274},
    {224, 291, 957, -26, 301}, {295, 271, 981, -19, 319}, {363, 274, 978, -16, 326},
    {427, 302, 954, -9, 315},  {516, 325, 930, -5, 290},  {604, 353, 909, -3, 292},
    {664, 371, 892, 3, 298},   {757, 391, 870, 18, 275},  {848, 407, 853, 43, 245},
    {902, 437, 825, 82, 209},  {949, 487, 772, 133, 155}, {985, 545, 721, 192, 101},
    {1007, 603, 667, 215, 54}, {1010, 628, 644, 220, 18}};
constexpr Section neck[] = {
    {758, 433, 825, -74, 176},   {870, 433, 825, -70, 213},   {1018, 438, 817, -62, 249},
    {1080, 418, 842, -56, 246},  {1126, 379, 879, -55, 256},  {1180, 310, 960, -55, 271},
    {1222, 219, 1033, -58, 290}, {1255, 139, 1124, -68, 311}, {1300, 70, 1200, -80, 340}};
constexpr Section ear[] = {{525, 307, 320, 0, 6},  {541, 296, 341, 0, 23},  {578, 294, 363, 2, 37},
                           {645, 305, 386, 5, 37}, {697, 319, 395, 10, 43}, {745, 350, 390, 15, 31},
                           {756, 363, 379, 19, 11}};
constexpr auto flat = [](float, float) { return 0.f; };
inline float relief(float x, float y) {
  if (y < 300 || abs(x - 633) > 265)
    return 0.f;
  float a = abs(x - 633);
  auto g = [&](float u, float v, float w, float h) {
    return bell((a - u) / w) * bell((y - v) / h);
  };
  // Brow, sockets, lids, cheekbones.
  float z = 30 * g(138, 484, 84, 38) - 31 * g(127, 554, 80, 54) + 25 * g(125, 557, 46, 26) +
            34 * g(184, 647, 86, 78) - 12 * g(198, 762, 61, 69);
  float lid = sq((a - 126) / 63);
  z += bell(lid) * (7 * bell((y - 533 - 23 * lid) / 9) + 5 * bell((y - 579 + 17 * lid) / 8));
  // Bridge, tip, wings and nostrils.
  z += 57 * g(0, 637, 36, 105) + 71 * g(0, 703, 40, 36) + 39 * g(45, 718, 20, 23) -
       21 * g(33, 730, 12, 8) + 17 * g(0, 738, 13, 14) - 10 * g(0, 771, 10, 25);
  // Lips, seam and chin.
  z += 20 * g(0, 824, 104, 67) + 14 * g(26, 822, 52, 16) + 24 * g(0, 858, 72, 20) -
       10 * g(0, 839, 82, 5) - 9 * g(0, 898, 65, 17) + 21 * g(0, 955, 79, 47);
  return z * ease(265, 235, a);
}
inline void bust(Mesh &mesh, const Profile &skull) {
  skull.append(mesh, 400, 320, relief);
  Profile(neck).append(mesh, 144, 96, flat, {1, 0, 0});
  for (bool right : {false, true}) {
    auto rows = std::to_array(ear);
    if (right)
      for (auto &s : rows) {
        float l = 1258 - s.right;
        s.right = 1258 - s.left;
        s.left = l;
      }
    Profile(rows).append(mesh, 72, 88,
                         [&](float x, float y) {
                           float u = right ? 1258 - x : x;
                           return 15 * bell((u - 312) / 11) * bell((y - 612) / 84) -
                                  17 * bell((u - 335) / 13) * bell((y - 615) / 52);
                         },
                         {2, 0, 0});
  }
}

// A hairline plus short sideburns. Keep roots and guides inside the fitted region.
inline float border(float x) {
  float a = abs(x - 626);
  return 246 + 17 * bell((x - 607) / 43) + .00128f * a * a + 106 * ease(154, 267, a) +
         208 * ease(249, 271, a);
}
inline V sweep(V p) {
  float temple = ease(290, 520, p.y);
  V crest{mix(-.65f, 1.f, ease(270, 496, p.x)), -.63f + .91f * ease(485, 937, p.x), 0};
  return unit(mix(crest, {p.x < 627 ? .22f : -.22f, -1, 0}, temple));
}
inline int groom(Mesh &mesh, const Profile &skull, const Reference &ref, int bundles) {
  Stream rand{4321};
  int count = 0;
  constexpr int steps = 10;
  for (int i = 0; i < bundles; ++i) {
    float y = rand.between(25, 630);
    auto row = skull.section(y);
    float x = rand.between(row.left, row.right);
    // Concentrate short wisps around the curved sides.
    if (i % 5 == 0 && y > 314) {
      float inset = rand.between(2, 42);
      x = rand.next() < .5f ? row.left + inset : row.right - inset;
    }
    if (y > border(x) + rand.between(-6, 5))
      continue;
    float distance = rand.between(34, 98) * mix(1.f, .55f, ease(290, 545, y));
    V guide[steps + 1];
    auto insideScalp = [&](V p) {
      auto edge = skull.section(p.y);
      return p.y >= 23 && p.y <= border(p.x) + 7 && p.x >= edge.left + 1 && p.x <= edge.right - 1;
    };
    int last = int(comb(ref, guide, {x, y, 0}, distance / steps, sweep, insideScalp)) - 1;
    if (last < 3)
      continue;
    for (int k = 0; k < 7; ++k) {
      float delta = rand.between(-4, 4), lift = rand.between(1, 9);
      float jitter = rand.between(-3, 3);
      Root path[steps + 1];
      bool inside = true;
      for (int j = 0; j <= last; ++j) {
        float t = float(j) / last;
        V d = unit(guide[min(j + 1, last)] - guide[max(0, j - 1)]);
        V q = guide[j] + V(-d.y, d.x, 0) * (delta + jitter * t + 1.2f * sinf(t * 5 + delta));
        auto edge = skull.section(q.y);
        if (q.x < edge.left || q.x > edge.right || q.y < 21) {
          inside = false;
          break;
        }
        path[j] = skull.attach(q.x, q.y, relief);
        path[j].p += path[j].n * (t * 2 + lift * sinf(t * pi));
      }
      if (!inside)
        continue;
      float tint = rand.between(.72f, 1.28f);
      ribbon(mesh, {path, size_t(last + 1)}, rand.between(.29f, .68f), {tint, 0, 0});
      count++;
    }
  }
  return count;
}
} // namespace mira
