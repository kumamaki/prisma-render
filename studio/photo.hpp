#pragma once
#include "atmosphere.hpp"
#include "light.hpp"
#include "look.hpp"
#include "textures.hpp"
#include <optional>

namespace workbench {
struct PhotoSet {
  const Scene &scene;
  const World *world;
  Mesh relief; // displaced copy of the flat mesh
  std::map<std::pair<const Mesh *, int>, Mesh> reliefs; // or of each shape and material
  World raised;
  photo::Panorama env;
  float gain, radius, rough, focal, stop, focus, exposure;
  V floor, front;
  float start, curve;
  bool marble, denoise, energy, physical;
  float metalEdge, glassRough, dispersion;
  int bounces;
  bool blue = false, neural = false, detail = false;
  float noise = 0; // stop sampling a pixel below this visible error; 0 = never
  Look look;
  uint32_t seed = 0;
  // What the camera sees first, averaged over the pixel: denoiser guides.
  struct Features {
    V albedo, normal;
  };
  Maps maps;
  std::vector<Texture> textures;
  std::vector<Softbox> boxes;
  std::optional<Sky> sun;
  Haze haze;
  Glowing glowing;
  bool extras = false; // any light beyond the boxes and the panorama

  PhotoSet(const PhotoSet &) = delete;
  PhotoSet &operator=(const PhotoSet &) = delete;
  PhotoSet(const Scene &s, Reader &r) : scene(s), world(&s.world) {
    auto path = assetPath(r);
    float rotation = rad(r.number());
    gain = r.number();
    if (!path.empty()) {
      std::ifstream in(path, std::ios::binary);
      env = photo::Panorama(in, rotation);
    }
    floor = r.vec();
    radius = .01f * r.number();
    rough = r.number();
    front = turn({0, 0, 1}, rad(r.number()));
    start = r.number() * .01f;
    curve = r.number() * .01f;
    marble = r.count(1);
    denoise = r.count(1);
    focal = r.number();
    stop = r.number();
    focus = r.number();
    exposure = exp2f(r.number());
    bounces = r.count(32);
    int count = r.count();
    for (int i = 0; i < count; ++i) {
      V p = r.vec() * .01f, target = r.vec() * .01f;
      float w = r.number() * .01f, h = r.number() * .01f;
      boxes.emplace_back(p, target, r.vec(), w, h, 1, 1, 0);
    }
    for (size_t i = 0; i < scene.palette.size(); i++)
      textures.emplace_back(r, maps);
    r.readOptions();
    // Engine extensions. Defaults keep the reference renderer bit for bit.
    blue = r.option("sampler", 0, 0, 1) > 0;
    seed = uint32_t(r.option("seed", 0, 0, 65535));
    neural = r.option("oidn", 0, 0, 1) > 0;
    detail = r.option("detail", 0, 0, 1) > 0;
    noise = r.option("noise", 0, 0, 1);
    look = {int(r.option("tonemap", 0, 0, 3)), exposure, r.option("glare", 0, 0, .5f)};
    float flag = r.option("energy", 0, 0, 1);
    if (flag != 0 && flag != 1)
      throw std::invalid_argument("energy must be 0 or 1");
    energy = flag == 1;
    metalEdge = r.option("metal_edge", 0, 0, 1);
    glassRough = r.option("glass_rough", 0, 0, 1);
    dispersion = r.option("dispersion", 0, 0, 1);
    if (r.option("sky", 0, 0, 1) > 0) {
      const float azimuth = r.option("sky_azimuth", 135, -360, 360),
                  elevation = r.option("sky_elevation", 35, -90, 90),
                  strength = r.option("sky_sun", 1, 0, 100),
                  size = r.option("sky_size", .53f, .05f, 60),
                  dust = r.option("sky_haze", 1, 0, 20), light = r.option("sky_gain", 1, 0, 100);
      sun.emplace(azimuth, elevation, strength, size, dust);
      env = sun->panorama(light, floor);
    }
    haze.density = r.option("haze", 0, 0, 1000) * .1f; // per metre to per dm
    haze.g = r.option("haze_forward", 0, -.95f, .95f);
    haze.color = {r.option("haze_red", 1, 0, 1), r.option("haze_green", 1, 0, 1),
                  r.option("haze_blue", 1, 0, 1)};
    haze.box = world->bounds();
    const V room = (haze.box.hi - haze.box.lo) * .25f + V(.5f);
    haze.box = {haze.box.lo - room, haze.box.hi + room};
    if (!scene.skins.empty())
      glowing.collect(scene);
    if (sun && !(photo::luma(sun->irradiance) > 0))
      sun->solid = 0; // below the horizon
    extras = (sun && sun->solid > 0) || !glowing.panels.empty() || !scene.lamps.empty();
    if (!env.mean && boxes.empty() && !extras)
      boxes.emplace_back(V(-4, 6, 3), V(0, 1, 0), V(6, 5.7f, 5.4f), 5, 5, 1, 1, 0);
    physical = energy || metalEdge > 0 || glassRough > 0 || dispersion > 0;
    r.endOptions();
    if (std::any_of(textures.begin(), textures.end(), [](auto &t) { return t.height; }))
      displace();
  }
  // Displace a private copy along a fixed local axis. Split normals at a
  // shared position must give the same offset, including at primitive seams.
  void displace() {
    if (scene.world.instanced())
      return displaceShapes();
    relief.points = scene.mesh.points;
    relief.faces = scene.mesh.faces;
    for (auto &v : relief.points) {
      const auto &o = scene.objects[int(v.attr.x)];
      const auto &map = textures[o.ink];
      if (!map.height)
        continue;
      v.p += o.axes(map.offset(v.local)) * .01f;
      v.n = {};
    }
    for (auto f : relief.faces) {
      auto &a = relief.points[f.a], &b = relief.points[f.b], &c = relief.points[f.c];
      if (!textures[scene.objects[int(a.attr.x)].ink].height)
        continue;
      V g = cross(b.p - a.p, c.p - a.p);
      a.n += g;
      b.n += g;
      c.n += g;
    }
    for (auto &v : relief.points)
      if (textures[scene.objects[int(v.attr.x)].ink].height)
        v.n = unit(v.n);
    relief.build();
    raised.wrap(relief);
    world = &raised;
  }
  // The same on shapes in their own space, once per shape and height map.
  void displaceShapes() {
    std::vector<std::pair<const Mesh *, Placement>> list;
    for (const auto &o : scene.objects) {
      Placement place(o.pos, o.axes);
      const Mesh *shape = o.shape.get();
      const auto &map = textures[o.ink];
      if (map.height && !shape->faces.empty()) {
        auto [it, fresh] = reliefs.try_emplace({shape, o.ink});
        auto &copy = it->second;
        if (fresh) {
          copy.points = shape->points;
          copy.faces = shape->faces;
          copy.tint = shape->tint;
          for (auto &v : copy.points) {
            v.local = v.p;
            v.p += map.offset(v.local);
            v.n = {};
          }
          for (auto f : copy.faces) {
            auto &a = copy.points[f.a], &b = copy.points[f.b], &c = copy.points[f.c];
            const V g = cross(b.p - a.p, c.p - a.p);
            a.n += g;
            b.n += g;
            c.n += g;
          }
          for (auto &v : copy.points)
            v.n = unit(v.n);
          copy.build();
        }
        shape = &copy;
        place.relief = true;
      } else if (shape->faces.empty())
        place = Placement({}, {V(), V(), V()});
      list.emplace_back(shape, place);
    }
    raised.place(std::move(list));
    world = &raised;
  }
  Lens camera(V eye, V target, float fov) const {
    float mm = focal ? focal : 18 / tanf(rad(fov) * .5f);
    if (focal)
      fov = 2 * atanf(18 / focal) * 180 / pi;
    if (focus)
      target = eye + unit(target - eye) * (.01f * focus);
    return Lens(eye, target, fov, stop ? .005f * mm / stop : 0);
  }
  Samples samples(Samples s, int x, int y, int spp) const {
    if (blue)
      return s.ordered(x, y, spp, seed);
    if (seed)
      s.pixel = hash32(s.pixel + 0x9e3779b9u * seed);
    return s;
  }
  // A floor disc, optionally continued into a seamless paper sweep. The
  // same intersections participate in lighting, visibility and reflections.
  float plane(Ray ray, V *normal = nullptr) const {
    float t = 1e15f;
    if (!radius)
      return t;
    float x = -dot(ray.o, front) - start, dx = -dot(ray.d, front);
    auto accept = [&](float d, V n) {
      if (d <= eps || d >= t)
        return;
      V p = ray.at(d);
      if (curve ? abs(dot(p, cross(front, {0, 1, 0}))) > radius || dot(p, front) > radius
                : sq(p.x) + sq(p.z) > sq(radius))
        return;
      if (normal)
        *normal = n;
      t = d;
    };
    if (ray.o.y > 0 && ray.d.y < -1e-6f) {
      float d = -ray.o.y / ray.d.y;
      if (!curve || x + d * dx <= 0)
        accept(d, {0, 1, 0});
    }
    if (!curve)
      return t;
    if (dx > 1.e-6f) {
      float d = (curve - x) / dx;
      if (ray.at(d).y >= curve)
        accept(d, front);
    }
    float y = ray.o.y - curve, dy = ray.d.y, a = sq(dx) + sq(dy), b = x * dx + y * dy;
    float disc = sq(b) - a * (sq(x) + sq(y) - sq(curve));
    if (a > 1e-10f && disc >= 0) {
      float d = (sqrtf(disc) - b) / a;
      float u = x + dx * d, v = y + dy * d;
      if (u >= 0 && v <= 0)
        accept(d, unit(front * u - V(0, v, 0)));
    }
    return t;
  }
  V sky(V d, float &pdf) const {
    pdf = 0;
    if (!env.mean)
      return V(.16f * gain);
    return env.lookup(d, pdf) * gain;
  }
  // Finite one-sided luminous panels. Return their directional density at
  // the previous vertex for the complementary BSDF-sampled MIS term.
  int emitter(Ray ray, float &t, float &pdf) const {
    int id = -1;
    for (int i = 0; i < int(boxes.size()); ++i) {
      const auto &b = boxes[i];
      float c = -dot(ray.d, b.normal);
      if (c < 1e-6f)
        continue;
      float dist = dot(ray.o - b.p, b.normal) / c;
      if (dist < eps || dist >= t)
        continue;
      V p = ray.at(dist) - b.p;
      if (abs(dot(p, b.axis)) > b.width * .5f || abs(dot(p, b.up)) > b.height * .5f)
        continue;
      id = i;
      t = dist;
      pdf = sq(dist) / (c * b.width * b.height * boxes.size());
    }
    return id;
  }
  // Where light samples land: a surface or a point in the haze.
  template <bool Physical> struct OnSurface {
    V g;
    const photo::BSDF &bsdf;
    // Reject before tracing the shadow ray and the full scattering evaluation.
    bool faces(V d) const { return dot(d, g) > 0 && dot(d, bsdf.n) > 0 && bsdf.wo.z > 0; }
    photo::Scatter operator()(V d) const { return bsdf.template eval<Physical>(d); }
  };
  struct InHaze {
    const Haze &haze;
    V travel;
    bool faces(V) const { return true; }
    photo::Scatter operator()(V d) const {
      const float p = haze.phase(dot(d, travel));
      return {V(p), p};
    }
  };
  uint32_t alphaSeed(const photo::PathSamples &s, int use) const {
    return scene.cutouts ? hash32(hash32(s.pixel + 0x51ed270bu * uint32_t(s.source.step)) +
                                  uint32_t(use + 8 * s.depth))
                         : 0;
  }
  // One sample per kind of light, weighted against the scattering sample.
  template <class Receiver, class At>
  V direct(V o, const Receiver &receiver, const photo::PathSamples &s, At at) const {
    V sum;
    auto visibleTo = [&](V d, float t) {
      Ray shadow{o, d};
      if (plane(shadow) < t ||
          scene.trace<true>(*world, shadow, t, alphaSeed(s, 1)).id >= 0)
        return false;
      float near = t - eps, dummy = 0;
      return emitter(shadow, near, dummy) < 0;
    };
    auto sample = [&](V d, float t, const V *panel, float pdf) {
      if (!receiver.faces(d) || pdf <= 0 || !visibleTo(d, t))
        return;
      auto f = receiver(d);
      if (f.pdf <= 0)
        return;
      float dummy = 0;
      // Only project an environment direction into the panorama if visible.
      V light = panel ? *panel : sky(d, dummy);
      if (haze)
        light *= haze.transmit({o, d}, t);
      sum += light * f.value * (photo::powerWeight(pdf, f.pdf) / pdf);
    };
    if (!boxes.empty()) {
      auto &b = boxes[min(int(at(4) * boxes.size()), int(boxes.size()) - 1)];
      V delta = b.sample(at(5), at(6)) - o;
      float t = length(delta);
      V d = unit(delta);
      float c = -dot(b.normal, d);
      if (c > 1e-6f)
        sample(d, t, &b.rgb, sq(t) / (b.width * b.height * c * boxes.size()));
    }
    if (env.mean && gain > 0) {
      float pdf = 0;
      V d = s.source.blue ? env.sample(at(7), at(9), pdf) : env.sample(at(7), at(8), at(9), pdf);
      sample(d, 1e14f, nullptr, pdf);
    }
    if (!extras)
      return sum;
    if (sun && sun->solid > 0) {
      const float c = 1 - at(14) * (1 - sun->cosine), r = sqrtf(max(0.f, 1 - c * c)),
                  phi = tau * at(15);
      const V x = perp(sun->toSun), y = cross(sun->toSun, x), light = sun->disc();
      sample(unit(x * (r * cosf(phi)) + y * (r * sinf(phi)) + sun->toSun * c), 1e14f, &light,
             1 / sun->solid);
    }
    if (!glowing.panels.empty()) {
      const auto it = std::upper_bound(glowing.cdf.begin(), glowing.cdf.end(),
                                       double(at(16)) * glowing.power);
      const auto &panel =
          glowing.panels[min(size_t(it - glowing.cdf.begin()), glowing.panels.size() - 1)];
      float u = at(17), v = at(18);
      if (u + v > 1) {
        u = 1 - u;
        v = 1 - v;
      }
      const auto &skin = scene.skins[panel.ink];
      const V delta = panel.a + panel.ab * u + panel.ac * v - o, d = unit(delta);
      const float t = length(delta);
      const V n = unit(cross(panel.ab, panel.ac));
      const float c = dot(n, d);
      if (abs(c) > 1e-4f && t > 4 * eps) {
        const V light = skin.light(
            Vertex({}, {}, {}, panel.ta * (1 - u - v) + panel.tb * u + panel.tc * v));
        sample(d, t - max(2 * world->away(o), t * 1e-4f), &light, glowing.density(skin, t, c));
      }
    }
    if (!scene.lamps.empty()) {
      auto arrives = [&](const Lamp &l, V &d, float &t) {
        if (l.kind == Lamp::Sun) {
          d = -l.direction;
          t = 1e14f;
          return l.rgb;
        }
        const V delta = l.p - o;
        t = length(delta);
        d = unit(delta);
        const float cone = l.kind == Lamp::Spot ? ease(l.outer, l.inner, -dot(d, l.direction)) : 1;
        return l.rgb * (cone * 100 / max(1e-4f, sq(t)));
      };
      float total = 0;
      V d;
      float t = 0;
      for (const auto &l : scene.lamps) {
        const V light = arrives(l, d, t);
        total += receiver.faces(d) ? photo::luma(light) : 0;
      }
      float pick = at(19) * total;
      for (const auto &l : scene.lamps) {
        const V light = arrives(l, d, t);
        const float share = receiver.faces(d) ? photo::luma(light) : 0;
        pick -= share;
        if (share <= 0 || pick >= 0)
          continue;
        // A lamp has no size, so nothing competes with this sample.
        if (visibleTo(d, t))
          sum += light * receiver(d).value * ((haze ? haze.transmit({o, d}, t) : 1) * total / share);
        break;
      }
    }
    return sum;
  }
  V trace(Ray ray, const Samples &sample, const Vapor &vapor, Features *seen = nullptr) const {
    // Branch once per camera ray; the legacy instantiation has no per-hit
    // material option tests or extra path dimensions.
    return physical ? tracePath<true>(ray, sample, vapor, seen)
                    : tracePath<false>(ray, sample, vapor, seen);
  }
  template <bool Physical>
  V tracePath(Ray ray, const Samples &sample, const Vapor &vapor, Features *seen) const {
    Ray primary = ray;
    V result, weight(1);
    float prev = 0, first = 1e15f;
    Medium medium;
    int channel = -1;
    for (int depth = 0; depth <= bounces; ++depth) {
      photo::PathSamples s{sample, depth};
      V groundNormal;
      float ground = plane(ray, &groundNormal), pdf = 0;
      auto h = scene.trace(*world, ray, ground, alphaSeed(s, 0));
      float t = min(h.t, ground);
      int light = emitter(ray, t, pdf);
      if (depth == 0)
        first = t;
      if (float from, to; haze && medium.ior == 1 && haze.span(ray, t, from, to)) {
        const float share = 1 - expf(-haze.density * (to - from));
        const V p = ray.at(from - log1pf(-s.extra(0) * share) / haze.density);
        result += weight * haze.color * share *
                  direct(p, InHaze{haze, ray.d}, s, [&](int i) { return s.extra(i + 10); });
        if (depth == bounces)
          weight *= 1 - share;
        else if (s.extra(1) < share) {
          if (seen && t < 1e14f && light < 0) {
            // The denoiser still needs the surface behind the dust.
            const V n = h.id >= 0 ? world->sample(h).n : groundNormal;
            seen->albedo += h.id >= 0 ? scene.palette[scene.objects[world->object(h)].ink].color
                                      : floor;
            seen->normal += dot(n, ray.d) > 0 ? -n : n;
          } else if (seen)
            seen->albedo += V(1);
          seen = nullptr;
          const V d = haze.scatter(ray.d, s.extra(2), s.extra(3));
          prev = haze.phase(dot(d, ray.d));
          weight = weight * haze.color;
          ray = {p, d};
          if (depth >= 3) {
            if (s.at(13) >= .8f)
              break;
            weight = weight / .8f;
          }
          continue;
        }
      }
      if (light >= 0 || t >= 1e14f) {
        V L = light >= 0 ? boxes[light].rgb : sky(ray.d, pdf);
        if (light < 0 && sun && sun->solid > 0 && dot(ray.d, sun->toSun) >= sun->cosine)
          result += weight * sun->disc() *
                    (prev > 0 ? photo::powerWeight(prev, 1 / sun->solid) : 1);
        if (seen)
          seen->albedo += vmin(weight * L, 1);
        result += weight * L * (prev > 0 ? photo::powerWeight(prev, pdf) : 1);
        break;
      }
      if (depth == bounces)
        break;
      weight = weight * medium.transmit(t);
      V p = ray.at(t), g{0, 1, 0}, n = g, axis{1, 0, 0};
      const float away = world->away(p);
      Ink m;
      if (h.id < 0) {
        n = g = groundNormal;
        m = floorInk(p, floor, rough, marble, n);
      } else {
        auto v = world->sample(h);
        const auto &obj = scene.objects[world->object(h)];
        m = scene.palette[obj.ink];
        g = world->geometricNormal(h);
        bool front = dot(g, ray.d) < 0;
        if (!front)
          g = -g;
        n = dot(v.n, g) >= 0 ? v.n : -v.n;
        if (m.ior > 1) {
          if (dot(n, ray.d) >= 0)
            n = g;
          Medium next = front ? Medium{m.ior, (V(1) - m.color) * 2.f} : Medium{};
          if constexpr (Physical) {
            if (glassRough > 0 || dispersion > 0) {
              // Glass never uses next-event estimation. Only refracted paths
              // change the medium, and once assigned the RGB band persists.
              auto event = photo::sampleGlass(ray.d, n, g, medium.ior, next.ior, glassRough,
                                              dispersion, channel, glassRough > 0 ? s.at(4) : 0,
                                              glassRough > 0 ? s.at(5) : 0, s.at(12),
                                              dispersion > 0 && channel < 0 ? s.at(6) : 0);
              if (!(event.weight.x || event.weight.y || event.weight.z))
                break;
              weight = weight * event.weight;
              if (event.transmitted) {
                medium = {event.nextIor, next.absorption};
                channel = event.channel;
              }
              ray = {p + g * (event.transmitted ? -away : away), event.direction};
              prev = 0; // The glass estimator has no competing light sample.
              continue;
            }
          }
          auto split = dielectric(ray.d, n, medium.ior, next.ior);
          // A smooth shading normal can bend the ray to the wrong side of
          // the actual interface. In that case use the geometric normal.
          if (dot(split.transmitted, g) > 0)
            split = dielectric(ray.d, g, medium.ior, next.ior);
          if (s.at(12) < split.reflection) {
            V d = reflect(ray.d, n);
            ray = {p + g * away, dot(d, g) > 0 ? d : reflect(ray.d, g)};
          } else {
            ray = {p - g * away, split.transmitted};
            medium = next;
          }
          prev = 0;
          continue;
        }
        if (!scene.skins.empty()) {
          const auto &skin = scene.skins[obj.ink];
          m.color = m.color * world->tint(h);
          skin.apply(m, v);
          if (skin.lit)
            result += weight * skin.light(v) *
                      (prev > 0 ? photo::powerWeight(prev, glowing.density(skin, t, dot(g, ray.d)))
                                : 1);
          if (skin.normal) {
            float side = 1;
            const V tangent = world->tangent(h, n, side);
            n = skin.bend(n, tangent, side, v);
          }
        }
        textures[obj.ink].apply(m, n, v.local, obj.axes);
        axis = obj.axes.x;
      }
      if (dot(n, ray.d) > -.0001f || dot(n, g) < .15f)
        n = g;
      photo::BSDF bsdf(n, axis, -ray.d, m.color, m.metal, m.rough, m.anisotropy, m.coat);
      if constexpr (Physical)
        bsdf.physical(m.color, m.metal, energy, metalEdge);
      if (seen) {
        seen->albedo += weight * m.color;
        seen->normal += n;
        seen = nullptr;
      }
      V origin = p + g * away;
      result += weight * direct(origin, OnSurface<Physical>{g, bsdf}, s,
                                [&](int i) { return i < 14 ? s.at(i) : s.extra(i); });
      V d = bsdf.sample(s.at(10), s.at(11), s.at(12));
      if (dot(g, d) <= 0)
        break;
      auto f = bsdf.eval<Physical>(d);
      if (f.pdf <= 1e-12f)
        break;
      prev = f.pdf;
      weight = weight * (f.value / prev);
      ray = {origin, unit(d)};
      if (depth >= 3) {
        float survive = std::clamp(max(weight.x, max(weight.y, weight.z)), .1f, .95f);
        if (s.at(13) >= survive)
          break;
        weight = weight / survive;
      }
    }
    return vapor.apply(primary, first, result);
  }
};
} // namespace workbench
