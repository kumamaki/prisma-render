#pragma once
#include "scene.hpp"
#include <prisma/photoreal.hpp>
#include <prisma/radiance.hpp>

namespace workbench {
// A clear daytime sky and its sun, from single scattering in a spherical
// atmosphere (Nishita et al. 1993) with Rayleigh, aerosol and ozone layers.
// Sun and sky share one unit, so their ratio and the red of a low sun follow
// from the elevation instead of being chosen.
struct Sky {
  static constexpr float radiance = 4.6f; // solar irradiance above the air
  V toSun, irradiance; // direction to the sun and what arrives on a facing surface
  float cosine = 1, solid = 0; // angular radius and solid angle of the disc
  float haze;
  Sky(float azimuth, float elevation, float strength, float size, float haze) : haze(haze) {
    const float a = rad(azimuth), e = rad(elevation);
    toSun = {cosf(e) * sinf(a), sinf(e), cosf(e) * cosf(a)};
    const double half = double(size) * .5 * 3.141592653589793 / 180;
    cosine = float(std::cos(half));
    solid = float(2 * 3.141592653589793 * 2 * std::pow(std::sin(half * .5), 2));
    irradiance = vexp(-depth(origin(), toSun)) * (radiance * strength);
  }
  V disc() const { return irradiance / solid; }

  // Distances in km. Densities fall with height; ozone is a layer at 25 km.
  static constexpr float ground = 6360, top = 6420;
  static V origin() { return {0, ground + .2f, 0}; }
  static V rayleigh() { return {5.8e-3f, 13.5e-3f, 33.1e-3f}; }
  static V ozone() { return {.65e-3f, 1.881e-3f, .085e-3f}; }
  float mie() const { return 2.0e-3f * haze; }
  struct Air {
    float molecules, dust, ozone;
  };
  static Air air(V p) {
    const float h = max(0.f, length(p) - ground);
    return {expf(-h / 8), expf(-h / 1.2f), max(0.f, 1 - abs(h - 25) / 15)};
  }
  static float exit(V o, V d) {
    const float b = dot(o, d), c = dot(o, o) - sq(top);
    return -b + sqrtf(max(0.f, sq(b) - c));
  }
  static bool buried(V o, V d) {
    const float b = dot(o, d), c = dot(o, o) - sq(ground);
    return b < 0 && sq(b) - c > 0;
  }
  V extinction(Air a) const {
    return rayleigh() * a.molecules + V(mie() * 1.11f * a.dust) + ozone() * a.ozone;
  }
  V depth(V o, V d) const {
    if (buried(o, d))
      return V(1e3f);
    constexpr int steps = 12;
    const float step = exit(o, d) / steps;
    V sum;
    for (int i = 0; i < steps; ++i)
      sum += extinction(air(o + d * ((i + .5f) * step)));
    return sum * step;
  }
  V scattered(V d) const {
    const V o = origin();
    const float end = exit(o, d), c = dot(d, toSun);
    const float g = .76f, clear = 3 / (16 * pi) * (1 + sq(c)),
                dusty = 3 / (8 * pi) * (1 - sq(g)) * (1 + sq(c)) /
                        ((2 + sq(g)) * powf(1 + sq(g) - 2 * g * c, 1.5f));
    constexpr int steps = 24;
    V through(1), sum;
    float before = 0;
    for (int i = 0; i < steps; ++i) {
      // Short steps near the ground, where the air is dense.
      const float after = end * sq((i + 1.f) / steps), step = after - before;
      const V p = o + d * (before + step * .5f);
      const Air a = air(p);
      const V slab = vexp(-extinction(a) * step);
      const V light = vexp(-depth(p, toSun));
      const V source = rayleigh() * (a.molecules * clear) + V(mie() * a.dust * dusty);
      sum += through * light * source * step * .5f * (V(1) + slab);
      through = through * slab;
      before = after;
    }
    return sum * radiance;
  }
  // Panorama texels: sky above the horizon, a hazy ground below it.
  photo::Panorama panorama(float strength, V soil) const {
    constexpr int w = 512, h = 256;
    std::vector<V> pixels(w * h);
    detail::parallelRows(h / 2, defaultWorkers(), [&](int y) {
      for (int x = 0; x < w; ++x) {
        const float theta = pi * (y + .5f) / h, phi = ((x + .5f) / w - .5f) * tau;
        const V d{sinf(theta) * sinf(phi), max(.004f, cosf(theta)), sinf(theta) * cosf(phi)};
        pixels[y * w + x] = scattered(unit(d)) * strength;
      }
    });
    V horizon, dome;
    for (int y = 0; y < h / 2; ++y)
      for (int x = 0; x < w; ++x) {
        const float theta = pi * (y + .5f) / h;
        dome += pixels[y * w + x] * (sinf(theta) * cosf(theta) * (pi / h) * (tau / w));
      }
    const V bounce = soil * (dome + irradiance * max(0.f, toSun.y)) * (1 / pi);
    for (int y = h / 2; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const float down = -cosf(pi * (y + .5f) / h);
        pixels[y * w + x] = mix(bounce, pixels[(h / 2 - 1) * w + x], expf(-down * 22));
      }
    return photo::Panorama(w, h, std::move(pixels), 0);
  }
};

// Dust in the air of the scene: a homogeneous medium in a box. Every segment
// gathers light at one point inside it, which draws light shafts cleanly, and
// a share of the paths also scatters there for the higher orders.
struct Haze {
  float density = 0; // extinction per scene unit
  V color{1};
  float g = 0;
  Box box;
  explicit operator bool() const { return density > 0; }
  // Entry and exit of the ray, or an empty span.
  bool span(const Ray &ray, float t, float &from, float &to) const {
    from = 0;
    to = t;
    for (int k = 0; k < 3; ++k) {
      const float d = ray.d[k], o = ray.o[k];
      if (abs(d) < 1e-9f) {
        if (o < box.lo[k] || o > box.hi[k])
          return false;
        continue;
      }
      const float a = (box.lo[k] - o) / d, b = (box.hi[k] - o) / d;
      from = max(from, min(a, b));
      to = min(to, max(a, b));
    }
    return to > from;
  }
  float transmit(const Ray &ray, float t) const {
    float a, b;
    return span(ray, t, a, b) ? expf(-density * (b - a)) : 1;
  }
  // Henyey-Greenstein. The cosine is between travel directions.
  float phase(float c) const {
    return (1 - sq(g)) / (4 * pi * powf(max(1e-4f, 1 + sq(g) - 2 * g * c), 1.5f));
  }
  V scatter(V d, float u, float v) const {
    const float c = abs(g) < 1e-3f
                        ? 1 - 2 * u
                        : (1 + sq(g) - sq((1 - sq(g)) / (1 - g + 2 * g * u))) / (2 * g);
    const float s = sqrtf(max(0.f, 1 - c * c)), phi = tau * v;
    const V x = perp(d), y = cross(d, x);
    return unit(x * (s * cosf(phi)) + y * (s * sinf(phi)) + d * c);
  }
};

// Triangles of materials that emit light, sampled by area times brightness.
struct Glowing {
  struct Panel {
    V a, ab, ac;
    V ta, tb, tc; // texture coordinates
    int ink;
  };
  std::vector<Panel> panels;
  std::vector<double> cdf;
  double power = 0;
  void collect(const Scene &scene) {
    for (const auto &o : scene.objects) {
      const auto &skin = scene.skins[o.ink];
      if (!skin.lit)
        continue;
      const Placement place(o.pos, o.axes);
      for (const auto &f : o.shape->faces) {
        const auto &a = o.shape->points[f.a], &b = o.shape->points[f.b], &c = o.shape->points[f.c];
        const V p = place.point(a.p);
        const Panel panel{p,      place.point(b.p) - p, place.point(c.p) - p, a.attr,
                          b.attr, c.attr,               o.ink};
        const double add = .5 * length(cross(panel.ab, panel.ac)) * photo::luma(skin.emission);
        if (!(add > 0))
          continue;
        power += add;
        panels.push_back(panel);
        cdf.push_back(power);
      }
    }
  }
  // Density over directions at distance t, for the light sample or its rival.
  float density(const Skin &skin, float t, float cosine) const {
    return float(photo::luma(skin.emission) / power) * sq(t) / max(1e-6f, abs(cosine));
  }
};
} // namespace workbench
