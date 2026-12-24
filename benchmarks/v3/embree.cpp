// Prisma's BVH against Intel Embree 4 on identical rays, one ray per call.
#include "../../studio/scene.hpp"
#include <algorithm>
#include <chrono>
#include <embree4/rtcore.h>
#include <iostream>
#include <prisma/render.hpp>
using namespace prisma;
using namespace workbench;

struct Embree {
  RTCDevice device = rtcNewDevice("threads=1");
  RTCScene scene = rtcNewScene(device);
  explicit Embree(const Mesh &m) {
    rtcSetSceneBuildQuality(scene, RTC_BUILD_QUALITY_HIGH);
    auto g = rtcNewGeometry(device, RTC_GEOMETRY_TYPE_TRIANGLE);
    auto *p = static_cast<float *>(rtcSetNewGeometryBuffer(g, RTC_BUFFER_TYPE_VERTEX, 0,
                                                           RTC_FORMAT_FLOAT3, 12, m.points.size()));
    for (auto &v : m.points)
      for (int k = 0; k < 3; ++k)
        *p++ = v.p[k];
    auto *f = static_cast<unsigned *>(
        rtcSetNewGeometryBuffer(g, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, 12, m.faces.size()));
    for (auto &t : m.faces)
      for (int i : {t.a, t.b, t.c})
        *f++ = unsigned(i);
    rtcCommitGeometry(g);
    rtcAttachGeometry(scene, g);
    rtcReleaseGeometry(g);
    rtcCommitScene(scene);
    if (rtcGetDeviceError(device) != RTC_ERROR_NONE)
      throw std::runtime_error("Embree failed");
  }
  ~Embree() {
    rtcReleaseScene(scene);
    rtcReleaseDevice(device);
  }
  static RTCRay ray(const Ray &r, float far) {
    return {r.o.x, r.o.y, r.o.z, eps, r.d.x, r.d.y, r.d.z, 0, far, ~0u, 0, 0};
  }
  float closest(const Ray &r) const {
    RTCRayHit h{ray(r, 1e15f), {}};
    h.hit.geomID = RTC_INVALID_GEOMETRY_ID;
    rtcIntersect1(scene, &h);
    return h.hit.geomID == RTC_INVALID_GEOMETRY_ID ? 1e15f : h.ray.tfar;
  }
  bool blocked(const Ray &r) const {
    auto q = ray(r, 1e15f);
    rtcOccluded1(scene, &q);
    return q.tfar < 0;
  }
};

int main() {
  Scene scene;
  std::string line;
  std::getline(std::cin, line);
  Reader update(line);
  update.read<std::string>();
  scene.update(update);
  auto &m = scene.mesh;
  auto b = m.bounds();
  std::cout << "ok build 0 " << m.faces.size() << " " << scene.cache.size();
  for (V v : {b.lo, b.hi})
    for (int k = 0; k < 3; ++k)
      std::cout << ' ' << v[k];
  std::cout << std::endl;
  std::getline(std::cin, line);
  Reader r(line);
  r.read<std::string>();
  V eye = r.vec() * .01f, target = r.vec() * .01f;
  r.vec();
  Lens lens(eye, target, r.number());
  Embree other(m);

  constexpr int W = 384;
  std::vector<Ray> primary, bounce;
  Stream random{3};
  for (int y = 0; y < W; ++y)
    for (int x = 0; x < W; ++x)
      primary.push_back(lens.ray((x + .5f) / W, (y + .5f) / W, {0, 0}));
  // Cosine-distributed rays from every primary hit, in pixel order.
  for (auto &p : primary) {
    auto h = m.trace(p, visible);
    if (h.id < 0)
      continue;
    V n = m.geometricNormal(h);
    n = dot(n, p.d) < 0 ? n : -n;
    V d = random.rnd() * 2 - V(1);
    bounce.push_back({p.at(h.t) + n * (2 * eps), unit(unit(d) * .999f + n)});
  }
  auto rate = [&](const std::vector<Ray> &rays, auto trace) {
    double best = 1e30;
    volatile float keep = 0;
    for (int k = 0; k < 7; ++k) {
      auto t = std::chrono::steady_clock::now();
      float sum = 0;
      for (auto &q : rays)
        sum += trace(q);
      keep = sum;
      best = std::min(best,
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
    }
    (void)keep;
    return rays.size() / best * 1e-6;
  };
  std::ostringstream out;
  out.precision(3);
  auto report = [&](const char *name, const std::vector<Ray> &rays) {
    size_t different = 0;
    for (auto &q : rays) {
      float a = m.trace(q, visible).t, e = other.closest(q);
      different += abs(a - e) > 1e-3f * min(a, e);
    }
    auto pa = rate(rays, [&](auto &q) { return m.trace(q, visible).t; });
    auto pe = rate(rays, [&](auto &q) { return other.closest(q); });
    auto sa = rate(rays, [&](auto &q) { return float(m.trace<true>(q, visible, 1e15f).id >= 0); });
    auto se = rate(rays, [&](auto &q) { return float(other.blocked(q)); });
    out << "\n  " << name << ": closest " << pa << " vs Embree " << pe << " Mray/s ("
        << 100 * pa / pe << "%), any-hit " << sa << " vs " << se << " (" << 100 * sa / se << "%), "
        << different << "/" << rays.size() << " distances differ";
  };
  out << m.faces.size() << " triangles, one thread";
  report("primary", primary);
  report("bounce", bounce);
  auto s = out.str();
  std::cout << "data " << s.size() << '\n' << s << std::flush;
}
