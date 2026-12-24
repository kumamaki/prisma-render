// Persistent geometry and rendering worker. The public entry point is ./prisma.
#include "film.hpp"
#include "photo_gpu.hpp"
#include "../examples/compute/stream.hpp"
#include "bake.hpp"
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

// The denoiser guide is a pinhole, so its edges ignore the aperture.
static Lens pinhole(const PhotoSet &set, V eye, V target, float fov) {
  return {eye, target, set.focal ? 2 * atanf(18 / set.focal) * 180 / pi : fov};
}

static void sendLinear(const Frame &frame) {
  static_assert(sizeof(V) == 12);
  const auto bytes = frame.linear.size() * sizeof(V);
  std::cout << "data " << bytes << '\n';
  std::cout.write(reinterpret_cast<const char *>(frame.linear.data()), bytes);
}

static void pixels(const Scene &scene, Reader &r, bool linear, bool photographic,
                   std::optional<Film> *shutter = nullptr, int index = 0, int count = 1) {
  int w = r.count(4096), spp = r.count(256), workers = r.count(128), depth = r.count(2);
  V eye = r.vec(), target = r.vec(), bg = r.vec();
  float fov = r.number(), light = r.number();
  auto vapor = vaporSettings(r);
  std::unique_ptr<PhotoSet> set;
  if (photographic)
    set = std::make_unique<PhotoSet>(scene, r);
  else
    r.end();
  Lens lens =
      set ? set->camera(eye * .01f, target * .01f, fov) : Lens(eye * .01f, target * .01f, fov);
  workers = workers ? workers : defaultWorkers();
  Frame frame;
  if (set) {
    const Lens guide = pinhole(*set, eye * .01f, target * .01f, fov);
    std::optional<Film> single;
    auto &film = shutter ? *shutter : single;
    if (!film)
      film.emplace();
    auto result = film->add(index, count, w, spp, workers, linear, *set, lens, guide, vapor);
    if (!result) {
      std::cout << "ok slice\n";
      return;
    }
    frame = std::move(*result);
    film.reset();
  } else {
    Lighting studio(scene, bg, light);
    frame = integrate(w, spp, workers, [&](int x, int y, const Samples &s) {
      return studio.shade(lens.ray((x + s.at(0)) / w, (y + s.at(1)) / w, s), s, depth, vapor);
    });
  }
  if (linear)
    return sendLinear(frame);
  if (set)
    return send(set->look.develop(std::move(frame.linear), w));
  std::vector<char> data;
  data.reserve(w * w * 3);
  for (auto v : frame.linear)
    for (int k = 0; k < 3; k++)
      data.push_back(char(printChannel(v[k])));
  send(data);
}

static void gpu(const Scene &scene, Reader &r) {
  V eye = r.vec() * .01f, target = r.vec() * .01f, bg = r.vec();
  float fov = r.number(), angle = r.number();
  auto vapor = vaporSettings(r);
  r.end();
  Lighting set(scene, bg, angle);
  if (!scene.skins.empty())
    throw std::invalid_argument("Fast GPU does not support imported materials");
  const Mesh &mesh = scene.world.merged();
  compute::Stream stream(mesh, set.boxes, 1);
  stream.put(eye, tanf(rad(fov) * .5f) * length(target - eye));
  stream.put(bg, 0);
  // Studio has one pose. Use the three frame vectors for the forward
  // direction and world bounds, then a table indexed by instance ID.
  stream.put(target - eye, 0);
  stream.put(mesh.bounds().lo, 0);
  stream.put(mesh.bounds().hi, 0);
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

// Denoise and develop float32 sample sums returned by Dawn like a CPU frame.
static void photoDevelop(const Scene &scene, Reader &r) {
  int w = r.count(2048), spp = r.count(256), linear = r.count(1);
  if (w < 1 || spp < 1)
    throw std::invalid_argument("invalid Photoreal develop parameters");
  // Take the fixed-length body first: a live session must stay in step.
  std::vector<std::array<float, 4>> values(size_t(w) * w);
  if (!std::cin.read(reinterpret_cast<char *>(values.data()), values.size() * 16))
    throw std::runtime_error("short Photoreal input");
  V eye = r.vec() * .01f, target = r.vec() * .01f;
  (void)r.vec();
  float fov = r.number();
  (void)r.number();
  (void)vaporSettings(r);
  PhotoSet set(scene, r);
  auto frame =
      Film().adopt(values, w, spp, linear, defaultWorkers(), set, pinhole(set, eye, target, fov));
  linear ? sendLinear(frame) : send(set.look.develop(std::move(frame.linear), w));
}

static void photoGpu(const Scene &scene, Reader &r) {
  V eye = r.vec() * .01f, target = r.vec() * .01f;
  (void)r.vec(); // Fast backdrop, unused by PhotoSet.
  float fov = r.number();
  (void)r.number(); // Fast light angle.
  auto vapor = vaporSettings(r);
  PhotoSet set(scene, r);
  PhotoPacket packet(set, eye, target, fov, vapor);
  auto n = packet.words.size() * sizeof(uint32_t);
  std::cout << "data " << n << '\n';
  std::cout.write(reinterpret_cast<const char *>(packet.words.data()), n);
}

int main() {
  std::ios::sync_with_stdio(false);
  std::cout << std::setprecision(9);
  Scene scene;
  std::optional<Film> shutter;
  std::string line;
  while (std::getline(std::cin, line)) {
    try {
      auto start = Clock::now();
      Reader r(line);
      auto command = r.read<std::string>();
      if (command == "update") {
        auto mode = scene.update(r);
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        auto b = scene.world.bounds();
        std::cout << "ok " << mode << " " << ms << " " << scene.world.triangles() << " "
                  << scene.cache.size();
        for (V v : {b.lo, b.hi})
          for (int j = 0; j < 3; j++)
            std::cout << " " << v[j] * 100;
        std::cout << " " << scene.skipped << " " << (scene.world.instanced() ? "instanced" : "flat")
                  << '\n';
      } else if (command == "primitive") {
        auto local = makeShape(r);
        r.end();
        geometryBytes(local);
      } else if (command == "photo-cancel") {
        r.end();
        shutter.reset();
        std::cout << "ok canceled\n";
      } else if (scene.objects.empty()) {
        throw std::invalid_argument("no scene");
      } else if (command == "photo-slice" || command == "photo-slice-linear") {
        int index = r.count(255), count = r.count(256);
        pixels(scene, r, command == "photo-slice-linear", true, &shutter, index, count);
      } else if (command == "gpu")
        gpu(scene, r);
      else if (command == "photo-gpu")
        photoGpu(scene, r);
      else if (command == "photo-develop")
        photoDevelop(scene, r);
      else if (command == "pixels" || command == "linear")
        pixels(scene, r, command == "linear", false);
      else if (command == "photo-linear" || command == "photo-pixels")
        pixels(scene, r, command == "photo-linear", true);
      else if (command == "coverage") {
        int w = r.count(1024);
        V eye = r.vec(), target = r.vec();
        Lens lens(eye * .01f, target * .01f, r.number());
        r.end();
        if (w < 1)
          throw std::invalid_argument("missing mask width");
        // Pinhole centre sample, including glass. Zero denotes background.
        // Two bytes per pixel, or four once a scene has more parts than that.
        const int size = scene.objects.size() < 65536 ? 2 : 4;
        std::vector<char> ids(size_t(size) * w * w);
        for (int y = 0; y < w; y++)
          for (int x = 0; x < w; x++) {
            auto ray = lens.ray((x + .5f) / w, (y + .5f) / w, Samples{0, 0});
            auto hit = scene.trace(ray);
            if (hit.id < 0)
              continue;
            const uint32_t id = 1 + uint32_t(scene.world.object(hit));
            for (int k = 0; k < size; ++k)
              ids[size_t(size) * (y * w + x) + k] = char(id >> (8 * k));
          }
        send(ids);
      } else if (command == "ray") {
        // First part along one ray in mm, and how far it is. -1 is a miss.
        V from = r.vec(), to = r.vec();
        r.end();
        auto hit = scene.trace(Ray{from * .01f, unit(to)});
        std::cout << "ok " << (hit.id < 0 ? -1 : int(scene.world.object(hit))) << ' '
                  << (hit.id < 0 ? 0 : hit.t * 100) << '\n';
      } else if (command == "bounds") {
        r.end();
        std::cout << "ok";
        size_t offset = 0, index = 0;
        std::vector<Box> placed;
        if (scene.world.instanced())
          placed = scene.world.boxes(scene.objects.size());
        for (auto &instance : scene.objects) {
          Box bounds;
          if (!placed.empty())
            bounds = placed[index++];
          else
            for (size_t j = 0; j < instance.shape->points.size(); ++j)
              bounds.add(scene.mesh.points[offset++].p);
          for (V v : {bounds.lo, bounds.hi})
            for (int j = 0; j < 3; ++j)
              std::cout << " " << v[j] * 100;
        }
        std::cout << '\n';
      } else if (command == "relief") {
        int i = r.count(int(scene.objects.size()) - 1);
        Maps maps;
        Texture tex(r, maps);
        r.end();
        if (!tex.height)
          throw std::invalid_argument("missing height map");
        geometryBytes(displaced(*scene.objects[i].shape, tex));
      } else if (command == "bake") {
        send(bake(scene, r));
      } else if (command == "mesh") {
        int i = r.count(int(scene.objects.size()) - 1);
        r.end();
        geometryBytes(*scene.objects[i].shape);
      } else
        throw std::invalid_argument("unknown command");
    } catch (const std::exception &e) {
      shutter.reset();
      std::cout << "error " << e.what() << '\n';
    }
    std::cout.flush();
    if (!std::cout)
      return 1;
  }
  return std::cin.eof() ? 0 : 1;
}
