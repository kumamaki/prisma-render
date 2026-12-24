#include "mira.hpp"
#include "textures.hpp"
#include <chrono>
#include <iostream>

namespace {
using namespace prisma;
using namespace prisma::portrait;
using Clock = std::chrono::steady_clock;

enum class View { Beauty, Fibers, Mask };

struct Shot {
  const Mesh &mesh;
  Reference ref;
  int width;
  float yaw;
  View view;
  static constexpr float span = 1330;
  static constexpr V center{627, -587, 205};
  static constexpr Projection projector{{}, {1, 0, 0}, {0, -1, 0}};
  V operator()(int x, int y, Samples s) const {
    float u = (x + s.at(0)) / width - .5f, v = (y + s.at(1)) / width - .5f;
    Ray ray{center + turn({span * u, -span * v, 1600}, yaw), turn({0, 0, -1}, yaw)};
    Hit hit = mesh.trace(ray);
    bool fiber = hit.id >= 0 && mesh.faces[hit.id].kind == Accent;
    if (view == View::Mask)
      return V(fiber ? 1.f : 0.f);
    if (hit.id < 0)
      return V(.012f, .016f, .025f) * (.45f + 1.3f * bell((u + .18f) * 2) * bell((v + .12f) * 2));
    Vertex surface = mesh.sample(hit);
    V n = surface.n, p = surface.p;
    V light = turn(unit({-.46f + .48f * (s.at(2) - .5f), .65f + .5f * (s.at(3) - .5f), 1}), yaw);
    V half = unit(light - ray.d);
    bool visible = dot(n, light) > 0 && mesh.trace<true>({p + n * .48f, light}, solid).id < 0;
    float rim = sq(1 - sat(dot(n, -ray.d)));
    if (fiber) {
      float sheen = bell(dot(unit(surface.local), half) / .17f);
      V chestnut{.047f, .014f, .008f};
      V base = view == View::Fibers ? chestnut : mix(ref.sample(p.x, -p.y), chestnut, .14f);
      return base * surface.attr.x * (.69f + (visible ? .55f : 0.f)) +
             V(1, .68f, .52f) * ((visible ? .015f : .001f) * sheen + .026f * rim);
    }
    if (view == View::Fibers)
      return V(.48f, .51f, .56f) * (.23f + (visible ? .77f * sat(dot(n, light)) : 0.f)) +
             .09f * rim;
    bool neck = surface.attr.x > .5f && surface.attr.x < 1.5f;
    // The chart ends at the silhouette. Extend nearby pigment instead of
    // projecting the backdrop onto the newly visible side of a turned bust.
    V chart = p;
    float edge = ease(.32f, .02f, surface.local.z);
    if (neck) {
      chart.x = mix(p.x, 627.f, .07f * edge);
      float hidden = ease(1015, 965, -p.y) * ease(198, 115, abs(p.x - 630));
      chart.y = mix(p.y, -1021.f, hidden);
    }
    V fallback = ref.sample(mix(chart.x, 627.f, .07f), -chart.y);
    if (surface.attr.x < .5f && (-p.y > 730 || surface.local.z < -.52f))
      fallback = {.23f, .105f, .06f};
    V base = projector.color(ref, chart, n, fallback);
    Finish skinLayer = skin(base, p * .45f);
    V normal = unit(n + skinLayer.bump);
    float diffuse = sat((dot(normal, light) + skinLayer.wrap) / (1 + skinLayer.wrap));
    // The chart already contains studio illumination; keep the new key subtle.
    float gloss = powf(sat(dot(normal, half)), 16 / sq(skinLayer.rough)) * skinLayer.gloss;
    return skinLayer.base * (.84f + (visible ? .24f * diffuse : 0.f)) +
           skinLayer.tint * (visible ? .029f * gloss : 0.f) + V(.026f, .025f, .024f) * rim;
  }
};

int number(const char *arg, int low, int high) {
  size_t end = 0;
  int value = std::stoi(arg, &end);
  if (arg[end] || value < low || value > high)
    throw std::invalid_argument("portrait argument out of range");
  return value;
}
} // namespace

int main(int argc, char **argv) try {
  if (argc != 9)
    throw std::invalid_argument(
        "portrait chart.ppm output.ppm width spp yaw beauty|fibers|mask bundles workers");
  int width = number(argv[3], 32, 4096), spp = number(argv[4], 1, 256),
      yaw = number(argv[5], -30, 30);
  std::string mode = argv[6];
  if (mode != "beauty" && mode != "fibers" && mode != "mask")
    throw std::invalid_argument("portrait mode");
  int bundles = number(argv[7], 0, 16000), workers = number(argv[8], 1, 128);
  workbench::Map chart(argv[1], true);
  if (chart.w != 1254 || chart.h != 1254)
    throw std::invalid_argument("expected Mira chart");
  std::vector<V> texels;
  for (int i = 0; i < chart.w * chart.h; ++i)
    texels.push_back(chart.texel(i));
  Reference ref(texels, chart.w, chart.h);
  auto start = Clock::now();
  Mesh mesh;
  Profile skull(mira::head);
  mira::bust(mesh, skull);
  int fibers = mira::groom(mesh, skull, ref, bundles);
  auto built = Clock::now();
  mesh.build();
  auto ready = Clock::now();
  View view = mode == "beauty" ? View::Beauty : mode == "mask" ? View::Mask : View::Fibers;
  Frame frame = integrate(width, spp, workers, Shot{mesh, ref, width, rad(yaw), view});
  auto end = Clock::now();
  save(frame.linear, width, width, argv[2]);
  auto ms = [](auto duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
  };
  std::cout << "{\"fibers\":" << fibers << ",\"triangles\":" << mesh.faces.size()
            << ",\"samples\":" << frame.samples << ",\"geometry_ms\":" << ms(built - start)
            << ",\"bvh_ms\":" << ms(ready - built) << ",\"render_ms\":" << ms(end - ready);
  if (view == View::Mask) {
    Region top{width * 3 / 8, width / 8, width * 5 / 8, width / 5};
    std::cout << ",\"crown_fraction\":" << coverage(frame.linear, width, top);
    Region part{width * 36 / 100, width * 16 / 100, width * 38 / 100, width * 23 / 100};
    std::cout << ",\"part_fraction\":" << coverage(frame.linear, width, part);
  }
  std::cout << "}\n";
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
