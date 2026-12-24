#pragma once
#include "mesh.hpp"

namespace prisma {
// Square perspective film. Aperture is a radius in scene units. The plane
// through target, perpendicular to the optical axis, stays in focus.
class Lens {
  V eye, forward, right, up;
  float radius, halfSpan, aspectRatio;

public:
  Lens(V origin, V target, float fovDegrees, float aperture = 0, V vertical = {0, 1, 0},
       float aspect = 1.f)
      : eye(origin), forward(target - eye), radius(aperture), aspectRatio(aspect) {
    float distance = length(forward);
    right = unit(cross(forward, vertical));
    if (!(distance > eps && std::isfinite(distance) && dot(right, right) > .99f && fovDegrees > 0 &&
          fovDegrees < 179 && aperture >= 0 && std::isfinite(aperture) && aspect > 0 &&
          std::isfinite(aspect)))
      throw std::invalid_argument("invalid perspective lens");
    up = unit(cross(right, forward));
    halfSpan = distance * tanf(rad(fovDegrees) * .5f);
  }
  Ray ray(float u, float v, const Samples &s) const {
    V offset;
    if (radius > 0) {
      float r = radius * sqrtf(s.at(2)), phi = tau * s.at(3);
      offset = (right * cosf(phi) + up * sinf(phi)) * r;
    }
    V film = (right * ((2 * u - 1) * aspectRatio) + up * (1 - 2 * v)) * halfSpan;
    return {eye + offset, unit(forward + film - offset)};
  }
};

struct Medium {
  float ior = 1;
  V absorption{}; // inverse scene units, per RGB channel
  V transmit(float distance) const {
    if (absorption.x == 0 && absorption.y == 0 && absorption.z == 0)
      return V(1);
    return vexp(-absorption * distance);
  }
};
struct Split {
  V transmitted;
  float reflection;
};

// Unpolarized dielectric interface. d and n are unit vectors; n faces the source.
inline Split dielectric(V d, V n, float from, float to) {
  if (from == to)
    return {d, 0};
  float ci = sat(-dot(d, n)), eta = from / to;
  float k = 1 - sq(eta) * (1 - sq(ci));
  if (k <= 0)
    return {{}, 1};
  float ct = sqrtf(k);
  float rs = (from * ci - to * ct) / (from * ci + to * ct);
  float rp = (from * ct - to * ci) / (from * ct + to * ci);
  return {unit(d * eta + n * (eta * ci - ct)), sat(.5f * (sq(rs) + sq(rp)))};
}

// A boundary's normal points from inside to outside. An opaque finish has
// diffuse albedo, RGB reflectance at normal incidence and a reflection width.
struct Surface {
  V albedo{}, f0{.04f};
  float roughness = 0;
  bool clear = false;
  Medium inside{}, outside{};
  // Optional clear surface layer and directional reflection width.
  // Supply a unit tangent perpendicular to the shading normal.
  float coat = 0, anisotropy = 0;
  V tangent{};
  float width(V view, V normal) const {
    if (!anisotropy)
      return roughness;
    float along = dot(tangent, view), across = dot(cross(normal, tangent), view);
    return sat(roughness * (1 + .85f * anisotropy * (sq(across) - sq(along))));
  }
  static Surface boundary(Medium inner, Medium outer = {}) {
    Surface m;
    m.clear = true;
    m.inside = inner;
    m.outside = outer;
    return m;
  }
};

// One deterministic transmitted chain, plus bounded reflected branches.
// Environment(ray, blur) returns linear light; direct(vertex, normal) returns
// diffuse irradiance / pi. Surface lookup receives the vertex, kind and front-face flag.
// The optional first hit must come from mesh.trace(ray), not an any-hit query.
// Geometry is a Mesh or anything with its trace, sample, kind and normal.
template <class Geometry, class Contact, class Material, class Environment, class Direct>
V transportFromHit(const Geometry &mesh, Ray ray, Contact first, Material &&material,
                   Environment &&environment, Direct &&direct, int events, int reflections) {
  if (events < 1 || events > 64 || reflections < 0 || reflections > 2)
    throw std::out_of_range("invalid transport budget");
  if (first.id >= 0 && !mesh.contains(first))
    throw std::invalid_argument("invalid first hit");
  auto walk = [&](auto &&self, Ray r, int left, int splits, V weight, Medium medium,
                  Contact initial) -> V {
    V sum;
    while (left-- > 0) {
      Contact h = initial.id >= 0 ? initial : mesh.trace(r);
      initial.id = -1;
      if (h.id < 0)
        return sum + weight * environment(r, 0.f);
      Vertex v = mesh.sample(h);
      // The geometric side, not a smoothed normal, determines the medium.
      V g = mesh.geometricNormal(h);
      bool entering = dot(r.d, g) < 0;
      Surface m = material(v, mesh.kind(h), entering);
      if (!entering)
        g = -g;
      V n = dot(g, v.n) > 0 ? v.n : -v.n;
      if (dot(r.d, n) >= 0 || dot(reflect(r.d, n), g) <= 0)
        n = g;
      V mirror = unit(reflect(r.d, n));
      Ray bounce{v.p + g * (3 * eps), mirror};
      if (!m.clear) {
        weight = weight * medium.transmit(h.t);
        float edge = p5(1 - sat(-dot(r.d, n)));
        if (m.coat > 0) {
          // Thin dielectric overcoat: reflect a share of the incident
          // energy into the studio, then shade the base with the rest.
          float layer = m.coat * (.04f + .96f * edge);
          sum += weight * layer * environment(bounce, .08f);
          weight *= 1 - layer;
        }
        V f = mix(m.f0, V(1), edge);
        float width = m.width(r.d, n);
        V reflected = environment(bounce, width);
        // A sharp secondary view of nearby objects, faded for broad finishes.
        if (splits && left && width < .5f) {
          Contact next = mesh.trace(bounce);
          if (next.id >= 0)
            reflected = mix(reflected, self(self, bounce, left, splits - 1, V(1), medium, next),
                            1 - ease(.02f, .5f, width));
        }
        return sum + weight * ((V(1) - f) * m.albedo * direct(v, n) + f * reflected);
      }
      Medium a = entering ? m.outside : m.inside;
      Medium b = entering ? m.inside : m.outside;
      weight = weight * a.transmit(h.t);
      Split optical = dielectric(r.d, n, a.ior, b.ior);
      if (dot(optical.transmitted, g) > 0)
        optical = dielectric(r.d, g, a.ior, b.ior);
      if (optical.reflection == 1) {
        medium = a;
        r = bounce;
        continue;
      }
      if (splits && optical.reflection > .0005f)
        sum += self(self, bounce, left, splits - 1, weight * optical.reflection, a, {});
      medium = b;
      weight *= 1 - optical.reflection;
      r = {v.p - g * (3 * eps), optical.transmitted};
    }
    return sum; // Unresolved energy is discarded, never leaked through the solid.
  };
  return walk(walk, ray, events, reflections, V(1), {}, first);
}

template <class Material, class Environment, class Direct>
V transport(const Mesh &mesh, Ray ray, Material &&material, Environment &&environment,
            Direct &&direct, int events = 12, int reflections = 1) {
  return transportFromHit(mesh, ray, Hit{}, material, environment, direct, events, reflections);
}
} // namespace prisma
