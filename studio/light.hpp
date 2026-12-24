#pragma once
#include "scene.hpp"

namespace workbench {
// Integrate a bounded plume in front of the first camera hit. The noise field
// advects upward in world space, not screen space. No secondary scattering.
struct Vapor {
  V base;
  float height, density, seconds;
  V apply(Ray ray, float hit, V background) const {
    if (density == 0)
      return background;
    V delta = (ray.o - base) / height - V(0, .5f, 0);
    float mid = -dot(delta, ray.d);
    V closest = delta + ray.d * mid;
    float reach = .43f - dot(closest, closest);
    if (reach <= 0)
      return background;
    float halfSpan = sqrtf(reach);
    float start = max(0.f, mid - halfSpan), end = min(hit / height, mid + halfSpan);
    if (end <= start)
      return background;
    constexpr int steps = 24;
    float step = (end - start) / steps, depth = 0;
    for (int i = 0; i < steps; ++i) {
      V p = delta + ray.d * (start + (i + .5f) * step) + V(0, .5f, 0);
      if (p.y <= 0 || p.y >= 1)
        continue;
      float y = p.y;
      float drift = y - .46f * seconds;
      float curl = sinf(7.f * drift + seconds);
      p.x -= .13f * y * curl;
      p.z += .08f * y * cosf(9.f * drift);
      float radius = .16f + .08f * y;
      float d2 = (sq(p.x) + sq(p.z)) / sq(radius);
      if (d2 > 4)
        continue;
      V q = V(p.x, drift, p.z) * V(10, 3.5f, 10);
      float n = noise(q) + .4f * noise(q * 2.4f);
      float envelope = ease(0, .13f, y) * ease(1, .18f, y) * ease(4, 2, d2);
      depth += envelope * expf(-d2) * sq(sat(.48f + n));
    }
    float alpha = 1 - expf(-depth * step * density);
    return mix(background, V(.84f, .9f, .98f), alpha);
  }
};

// Studio units are decimetres. Keep panels outside the direct camera view.
struct Lighting {
  const Scene &scene;
  V backdrop;
  std::vector<Softbox> boxes;
  Lighting(const Scene &s, V bg, float shift) : scene(s), backdrop(bg) {
    auto panel = [&](V p, float w, float h, float power, V tint, float tilt) {
      V target{0, 1.5f, 0};
      boxes.emplace_back(target + turn(p - target, rad(shift)), target, tint, w, h, power, 1, tilt);
    };
    panel({-3.4f, 3.6f, 2.4f}, 1.85f, 5.4f, 16, {1, .90f, .77f}, -.08f);
    panel({3.6f, 2.5f, 1.6f}, 1.05f, 5.5f, 10, {.82f, .93f, 1}, .05f);
    panel({-1.65f, 3.7f, -3.4f}, 2.0f, 4.6f, 13, {1, .72f, .50f}, .14f);
    panel({.7f, 5.9f, 0}, 4, 2, 15, {1, .94f, .87f}, .2f);
  }
  Surface material(const Vertex &v, Kind, bool) const {
    auto &object = scene.objects[int(v.attr.x + .5f)];
    auto &m = scene.palette[object.ink];
    if (m.ior > 1)
      return Surface::boundary({m.ior, (V(1) - m.color) * 2.f});
    V base = m.color;
    if (!scene.skins.empty()) {
      const auto &skin = scene.skins[object.ink];
      Ink worn = m;
      skin.apply(worn, v);
      base = vmin(worn.color * v.local + skin.light(v), 1);
    }
    if (m.grain > 0) {
      V p = v.local * V(.41f, .025f, .41f);
      float g = .45f * noise(p) + .28f * noise(p * 2.2f) +
                .18f * sinf(length(V(p.x, 0, p.z)) * 17 + noise(p) * 6);
      base *= 1 + m.grain * g;
    }
    Surface finish{base * (1 - m.metal), mix(V(.04f), base, m.metal), m.rough};
    finish.coat = m.coat;
    finish.anisotropy = m.anisotropy;
    if (m.anisotropy > 0) {
      V axis = abs(dot(v.n, object.axes.y)) < .999f ? object.axes.y : object.axes.x;
      finish.tangent = unit(axis - v.n * dot(v.n, axis));
    }
    return finish;
  }
  V environment(Ray r, float blur) const {
    V d = r.d;
    float a = atan2f(d.x, d.z);
    V color = V(.009f, .012f, .021f) + V(.16f, .18f, .22f) * ease(-.22f, .75f, d.y);
    color += backdrop * (.25f + 1.6f * ease(.35f, -.45f, d.z)) * ease(-.34f, -.08f, d.y);
    color += V(.65f, .68f, .73f) * bell((a + .18f) / (.19f + blur)) * ease(-.44f, .3f, d.y);
    if (d.y < -.0001f && r.o.y >= 0) {
      V p = r.o - d * (r.o.y / d.y);
      V floor = backdrop * (.55f + .52f * bell(p.x / 2.5f));
      color = mix(color, floor, ease(45, 3, dot(p, p)));
    }
    for (auto &l : boxes)
      color += l.rgb * l.silk(r.o, d, blur);
    return color;
  }
  V direct(const Vertex &v, V n) const {
    V e(.31f);
    for (auto &b : boxes) {
      V d = b.p - v.p;
      float distance = length(d);
      float cos = sat(dot(n, unit(d)));
      if (cos > 0) {
        auto shadow = scene.trace({v.p + n * (4 * eps), unit(d)}, visible, distance);
        bool occluded = false;
        if (shadow.id >= 0) {
          int slot = scene.objects[scene.world.object(shadow)].ink;
          occluded = scene.palette[slot].ior == 1;
        }
        e += b.rgb * (b.power * cos * (occluded ? .18f : 1.f) / max(.5f, dot(d, d)));
      }
    }
    return e;
  }
  V shade(Ray r, const Samples &s, int reflections, const Vapor &vapor) const {
    auto h = scene.trace(r);
    V rgb = surface(r, s, reflections, h);
    return vapor.apply(r, h.t, rgb);
  }
  V surface(Ray r, const Samples &s, int reflections, Contact h) const {
    if (h.id < 0) {
      // Project a graduated cyclorama onto a plane facing the camera.
      V back = unit(V(r.o.x, 0, r.o.z)), side = cross(V(0, 1, 0), back);
      V q = r.at(-dot(r.o, back) / min(-.001f, dot(r.d, back)));
      float u = dot(q, side);
      float glow = bell((u + .96f - .32f * q.y) / 1.95f) * bell((q.y - 1.65f) / 1.75f);
      V wall = backdrop * (.12f + 2.1f * glow);
      if (r.d.y >= -.0001f || r.o.y <= 0)
        return wall;
      V p = r.at(-r.o.y / r.d.y);
      float radius = sq(p.x * .44f) + sq(p.z * .34f);
      float halo = expf(-radius * .53f);
      V floor = mix(wall, backdrop * (.5f + .85f * halo + .45f * ease(3, -3, u)),
                    ease(-4, 0, dot(p, back)));
      if (radius < 8) {
        float shadow = 0;
        for (int i = 0; i < 2; i++) {
          auto &b = boxes[i];
          V toward = b.sample(s.at(4 + i * 2), s.at(5 + i * 2)) - p;
          if (scene.trace<true>(scene.world, {p + V(0, eps, 0), unit(toward)}, length(toward), 0)
                  .id >= 0)
            shadow += (i ? .24f : .48f);
        }
        floor *= 1 - shadow * ease(8, 3, radius);
        auto bounds = scene.world.bounds();
        V span = bounds.hi - bounds.lo;
        if (bounds.lo.y < .02f) {
          V d = (p - (bounds.lo + bounds.hi) * .5f) / vmax(span, .01f);
          floor *= 1 - .85f * bell(d.x * 2.65f) * bell(d.z * 2.2f);
        }
      }
      return floor;
    }
    return transportFromHit(
        scene, r, h, [&](auto &v, Kind k, bool front) { return material(v, k, front); },
        [&](Ray b, float blur) { return environment(b, blur); },
        [&](auto &v, V n) { return direct(v, n); }, 10, reflections);
  }
};
} // namespace workbench
