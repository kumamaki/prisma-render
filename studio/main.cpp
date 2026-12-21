// Persistent geometry and rendering worker. The public entry point is ./prisma.
#include "develop.hpp"
#include "../examples/compute/stream.hpp"
#include <bit>
#include <iomanip>
#include <iostream>
#include <chrono>
using namespace workbench;
using Clock = std::chrono::steady_clock;
static_assert(sizeof(float) == 4 && std::endian::native == std::endian::little);

static void send(const std::vector<char> &bytes) {
  std::cout << "data " << bytes.size() << '\n';
  std::cout.write(bytes.data(), bytes.size());
}
static void geometryBytes(const Mesh &m) {
  std::vector<char> data;
  auto put = [&](auto word) {
    auto bytes = std::bit_cast<std::array<char, 4>>(word);
    data.insert(data.end(), bytes.begin(), bytes.end());
  };
  auto vec = [&](V v) {
    put(v.x);
    put(v.y);
    put(v.z);
  };
  data.reserve(32 + m.points.size() * 24 + m.faces.size() * 12);
  put(uint32_t(m.points.size()));
  put(uint32_t(m.faces.size()));
  Box b;
  for (auto &v : m.points)
    b.add(v.p * .001f);
  vec(b.lo);
  vec(b.hi);
  for (auto &v : m.points)
    vec(v.p * .001f);
  for (auto &v : m.points)
    vec(v.n);
  for (auto f : m.faces) {
    put(uint32_t(f.a));
    put(uint32_t(f.b));
    put(uint32_t(f.c));
  }
  send(data);
}
static Vapor vaporSettings(Reader &r) {
  Vapor config{r.vec() * .01f, r.number() * .01f, r.number(), r.number()};
  if (config.height <= 0 || config.density < 0 || config.density > 10)
    throw std::invalid_argument("invalid vapor parameters");
  return config;
}

static void pixels(const Scene &scene, Reader &r, bool linear, bool photographic,
                   bool rgba = false) {
  int w = r.count(4096), h = r.count(4096), spp = r.count(256), workers = r.count(128),
      depth = r.count(2);
  V eye = r.vec(), target = r.vec(), bg = r.vec();
  float fov = r.number(), light = r.number();
  auto vapor = vaporSettings(r);
  std::unique_ptr<PhotoSet> set;
  if (photographic)
    set = std::make_unique<PhotoSet>(scene, r);
  else
    r.end();
  float aspect = float(w) / float(h);
  Lens lens = set ? set->camera(eye * .01f, target * .01f, fov, aspect)
                  : Lens(eye * .01f, target * .01f, fov, 0, {0, 1, 0}, aspect);
  std::unique_ptr<Lighting> studio;
  if (!set)
    studio = std::make_unique<Lighting>(scene, bg, light);
  std::unique_ptr<Develop> develop;
  if (set && set->denoise && !linear && spp > 1)
    develop = std::make_unique<Develop>(w, h);
  int threads = workers ? workers : defaultWorkers();
  if (rgba) {
    if (!set)
      throw std::invalid_argument("RGBA output requires Photoreal");
    auto frame = integrateRectRGBA(w, h, spp, threads, [&](int x, int y, const Samples &s) {
      auto ray = lens.ray((x + s.at(0)) / w, (y + s.at(1)) / h, s);
      auto sample = set->traceRGBA(ray, s, vapor);
      if (develop)
        develop->add(x, y, sample.rgb);
      return sample;
    });
    if (develop) {
      Lens guide(eye * .01f, target * .01f,
                 set->focal ? 2 * atanf(18 / set->focal) * 180 / pi : fov, 0, {0, 1, 0}, aspect);
      develop->filterRGBA(frame, spp, threads, *set, guide);
    }
    std::vector<char> data;
    data.reserve(size_t(w) * h * 4);
    for (size_t i = 0; i < frame.linear.size(); ++i) {
      V v = frame.linear[i];
      for (int k = 0; k < 3; k++)
        data.push_back(char(photo::film(v[k] * set->exposure)));
      data.push_back(char(int(255 * sat(frame.alpha[i]) + .5f)));
    }
    send(data);
    return;
  }
  auto shade = [&](int x, int y, const Samples &s) {
    auto ray = lens.ray((x + s.at(0)) / w, (y + s.at(1)) / h, s);
    if (set) {
      V L = set->trace(ray, s, vapor);
      if (develop)
        develop->add(x, y, L);
      return L;
    }
    return studio->shade(ray, s, depth, vapor);
  };
  auto frame = w == h ? integrate(w, spp, threads, shade) : integrateRect(w, h, spp, threads, shade);
  if (develop) {
    Lens guide(eye * .01f, target * .01f, set->focal ? 2 * atanf(18 / set->focal) * 180 / pi : fov,
               0, {0, 1, 0}, aspect);
    develop->filter(frame, spp, threads, *set, guide);
  }
  if (linear) {
    static_assert(sizeof(V) == 12);
    const auto bytes = frame.linear.size() * sizeof(V);
    std::cout << "data " << bytes << '\n';
    std::cout.write(reinterpret_cast<const char *>(frame.linear.data()), bytes);
    return;
  }
  std::vector<char> data;
  data.reserve(size_t(w) * h * 3);
  for (auto v : frame.linear)
    for (int k = 0; k < 3; k++)
      data.push_back(char(set ? photo::film(v[k] * set->exposure) : printChannel(v[k])));
  send(data);
}

static void gpu(const Scene &scene, Reader &r) {
  V eye = r.vec() * .01f, target = r.vec() * .01f, bg = r.vec();
  float fov = r.number(), angle = r.number();
  auto vapor = vaporSettings(r);
  r.end();
  Lighting set(scene, bg, angle);
  compute::Stream stream(scene.mesh, set.boxes, 1);
  stream.put(eye, tanf(rad(fov) * .5f) * length(target - eye));
  stream.put(bg, 0);
  // Studio has one pose. Use the three frame vectors for the forward
  // direction and world bounds, then a table indexed by instance ID.
  stream.put(target - eye, 0);
  stream.put(scene.mesh.bounds().lo, 0);
  stream.put(scene.mesh.bounds().hi, 0);
  stream.put(vapor.base, vapor.height);
  stream.put({vapor.density, vapor.seconds, 0}, 0);
  for (auto &o : scene.objects) {
    auto m = scene.palette[o.ink];
    stream.put(m.color, m.metal);
    stream.put({m.rough, m.ior, m.grain}, m.coat);
    stream.put(o.pos, m.anisotropy);
    stream.put(o.axes.x, 0);
    stream.put(o.axes.y, 0);
    stream.put(o.axes.z, 0);
  }
  auto n = stream.words.size() * 4;
  std::cout << "data " << n << '\n';
  std::cout.write(reinterpret_cast<const char *>(stream.words.data()), n);
}

int main() {
  std::ios::sync_with_stdio(false);
  std::cout << std::setprecision(9);
  Scene scene;
  std::string line;
  while (std::getline(std::cin, line)) {
    try {
      auto start = Clock::now();
      Reader r(line);
      auto command = r.read<std::string>();
      if (command == "update") {
        auto mode = scene.update(r);
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        auto b = scene.mesh.bounds();
        std::cout << "ok " << mode << " " << ms << " " << scene.mesh.faces.size() << " "
                  << scene.cache.size();
        for (V v : {b.lo, b.hi})
          for (int j = 0; j < 3; j++)
            std::cout << " " << v[j] * 100;
        std::cout << '\n';
      } else if (command == "primitive") {
        auto local = makeShape(r);
        r.end();
        geometryBytes(local);
      } else if (scene.objects.empty())
        throw std::invalid_argument("no scene");
      else if (command == "gpu")
        gpu(scene, r);
      else if (command == "pixels" || command == "linear")
        pixels(scene, r, command == "linear", false);
      else if (command == "photo-linear" || command == "photo-pixels")
        pixels(scene, r, command == "photo-linear", true);
      else if (command == "photo-rgba")
        pixels(scene, r, false, true, true);
      else if (command == "bounds") {
        r.end();
        std::cout << "ok";
        size_t offset = 0;
        for (auto &instance : scene.objects) {
          Box bounds;
          for (size_t j = 0; j < instance.shape->points.size(); ++j)
            bounds.add(scene.mesh.points[offset++].p);
          for (V v : {bounds.lo, bounds.hi})
            for (int j = 0; j < 3; ++j)
              std::cout << " " << v[j] * 100;
        }
        std::cout << '\n';
      } else if (command == "mesh") {
        int i = r.count(int(scene.objects.size()) - 1);
        r.end();
        geometryBytes(*scene.objects[i].shape);
      } else
        throw std::invalid_argument("unknown command");
    } catch (const std::exception &e) {
      std::cout << "error " << e.what() << '\n';
    }
    std::cout.flush();
    if (!std::cout)
      return 1;
  }
  return std::cin.eof() ? 0 : 1;
}
