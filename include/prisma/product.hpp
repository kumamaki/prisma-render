#pragma once
// Product stills for a web page: glass transmits the page behind it, the floor returns only the
// light the object changes, and accent light lands in its own layer.
//
// Light samples cross glass in a straight line with Fresnel loss and medium attenuation. Paths
// that refract into the same light are dropped instead of counted twice, so there are no
// refractive caustics.
#include "oidn.hpp"
#include "openpbr_transport.hpp"
#include "photoreal.hpp"
#include "reconstruct.hpp"
#include "render.hpp"
#include "studio.hpp"
#include <array>
#include <optional>

namespace prisma::product {

struct Radiance {
  V studio{}, accent{};
  Radiance &operator+=(const Radiance &o) {
    studio += o.studio;
    accent += o.accent;
    return *this;
  }
  Radiance scaled(V s) const { return {studio * s, accent * s}; }
};

// Shading of a face whose Kind is not Crystal. Emission feeds the accent layer.
struct Opaque {
  V albedo, normal;
  float roughness = .8f, metal = 0, chalk = 0;
  V emission{};
};

// Shading of a Crystal face, with its medium resolved once. Id 0 is reserved for air.
struct Dielectric {
  openpbr::Params surface;
  openpbr::MediumEntry medium;
  Dielectric(uint32_t id, const openpbr::Params &p)
      : surface(p), medium(openpbr::MediumEntry::from_material(id, p)) {
    if (id == 0 || p.transmission_weight <= 0.f)
      throw std::invalid_argument("a dielectric needs a nonzero id and transmission");
  }
};

// Spherical accent light. It may sit inside a scattering medium.
struct Orb {
  V center;
  float radius;
  V radiance;
};

// Page-coloured floor at y = 0. Changes hold inside the ellipse and vanish at twice its size.
struct Floor {
  V albedo{.8f}, center{};
  float reach_x = 2.4f, reach_z = 1.8f;
  V pool{}; // display-linear light added to the page under the object

  float distance(V p) const {
    return sqrtf(sq((p.x - center.x) / reach_x) + sq((p.z - center.z) / reach_z));
  }
  float fade(V p) const { return ease(2.f, 1.f, distance(p)); }
  V glow(V p) const { return pool * bell(distance(p)); }
};

// glass: const Dielectric &(const Vertex &), called for Crystal faces.
// stone: Opaque(const Vertex &, V normal), called for every other visible face.
// room:  V(V direction, bool direct), where direct means only specular events so far.
template <class Glass, class Stone, class Room> struct Stage {
  const Mesh &mesh;
  std::vector<Softbox> softboxes;
  std::vector<Orb> orbs;
  std::optional<Floor> floor;
  Glass glass;
  Stone stone;
  Room room;
};
template <class G, class S, class R>
Stage(const Mesh &, std::vector<Softbox>, std::vector<Orb>, std::optional<Floor>, G, S, R)
    -> Stage<G, S, R>;

// Atrous needs nothing else. Neural keeps more detail from fewer samples, and needs Open Image
// Denoise 2 on this machine.
enum class Denoiser { None, Atrous, Neural };

struct Shot {
  int width = 960, height = 720, spp = 64;
  int workers = defaultWorkers();
  int max_events = 96;
  float exposure = 1;
  float sample_limit = 12;
  V page{1}; // sRGB-encoded page background, in whole 8-bit steps
  Denoiser denoiser = Denoiser::Atrous;
};

// Linear results before the display transform. Page plates are display-linear.
struct Plates {
  int width = 0, height = 0;
  std::vector<V> studio, accent;           // light leaving the object
  std::vector<V> page_studio, page_accent; // page light reaching the camera
  std::vector<float> clear;                // share of the pixel that shows the page
  std::vector<float> covered;              // share of the pixel inside the object's outline
};

// Straight-alpha sRGB images. The glow composited over the base restores the accent light.
struct Layers {
  int width = 0, height = 0;
  std::vector<uint8_t> base, glow;
};

inline float encode(float x) {
  x = sat(x);
  return x < .0031308f ? 12.92f * x : 1.055f * powf(x, 1 / 2.4f) - .055f;
}
inline float decode(float x) {
  return x <= .04045f ? x / 12.92f : powf((x + .055f) / 1.055f, 2.4f);
}
inline V encode(V v) { return {encode(v.x), encode(v.y), encode(v.z)}; }
inline V decode(V v) { return {decode(v.x), decode(v.y), decode(v.z)}; }

// Filmic curve on the peak channel. A per-channel curve would drift saturated amber to yellow.
inline V film(V light) {
  light = vmax(light, V(0));
  float peak = openpbr::max_comp(light);
  if (peak <= 1e-6f)
    return {};
  float mapped = sat(peak * (2.40f * peak + .04f) / (peak * (2.30f * peak + .58f) + .12f));
  return mix(light * (mapped / peak), V(mapped), ease(1.6f, 6.5f, peak) * .45f);
}

namespace detail {
constexpr float far = 1e15f;

// Ten stratified coordinates for the first 33 events, hashed coordinates after that.
class Draws {
  const Samples &sample;
  int event;
  std::optional<photo::PathSamples> table;

public:
  Draws(const Samples &s, int e) : sample(s), event(e) {
    if (e <= 32)
      table.emplace(s, e);
  }
  float at(int i) const { return table ? table->at(4 + i) : orb(i); }
  float orb(int i) const {
    return Samples{hash32(sample.pixel + 0x9e3779b9u * uint32_t(event + 1)), sample.step}.at(i);
  }
};
enum Draw { Pick, AreaU, AreaV, Lobe, LobeU, LobeV, Survive, Channel, Distance };

// How light sampling at the previous vertex already covers a light this path now hits.
enum class Cover { None, Shared, Full };

struct Path {
  Ray ray;
  V weight{1};
  openpbr::MediumStack media{};
  Cover cover = Cover::None;
  float pdf = 0;
  bool through = false; // nothing but transmission since the camera
  bool direct = true;   // nothing but specular events
};

struct Arrival {
  Radiance light, page;
  V clear{};
};

struct Aim {
  V direction, radiance;
  float distance = 0, pdf = 0;
};

enum class Segment { Clear, Scattered, Lost };

struct Passage {
  V transmittance{1};
  bool crossed = false;
};
} // namespace detail

template <class S> class Tracer {
  using Path = detail::Path;
  using Cover = detail::Cover;
  using Draws = detail::Draws;

  const S &stage;
  int max_events;
  V page;
  std::vector<float> pick; // running share of softbox power

  static constexpr int cells = 48;
  std::vector<V> irradiance; // unobstructed floor light, sampled over the floor's fade range

public:
  Tracer(const S &s, const Shot &shot)
      : stage(s), max_events(shot.max_events), page(decode(shot.page)) {
    float total = 0;
    for (const auto &box : stage.softboxes)
      pick.push_back(total += photo::luma(box.rgb) * box.width * box.height);
    for (auto &p : pick)
      p /= total;
    if (stage.floor)
      measureFloor();
  }

  // `edge` fades floor changes toward the frame so no image boundary shows on the page.
  detail::Arrival camera(Ray ray, const Samples &samples, float edge = 1) const {
    Path path{ray};
    path.through = true;
    return follow(path, samples, 0, edge);
  }

private:
  // ---------- Lights ----------

  float share(size_t i) const { return pick[i] - (i ? pick[i - 1] : 0.f); }

  struct Panel {
    float t = detail::far, pdf = 0;
    V radiance{};
  };
  Panel panel(Ray ray, float limit) const {
    Panel found;
    found.t = limit;
    for (size_t i = 0; i < stage.softboxes.size(); ++i) {
      const auto &box = stage.softboxes[i];
      float facing = -dot(ray.d, box.normal);
      if (facing <= 1e-6f)
        continue;
      float t = dot(ray.o - box.p, box.normal) / facing;
      if (t <= eps || t >= found.t)
        continue;
      V p = ray.at(t) - box.p;
      if (abs(dot(p, box.axis)) <= box.width * .5f && abs(dot(p, box.up)) <= box.height * .5f)
        found = {t, share(i) * sq(t) / (box.width * box.height * facing), box.rgb};
    }
    return found;
  }

  std::optional<detail::Aim> aimPanel(V origin, const Draws &u) const {
    if (pick.empty())
      return {};
    float choice = u.at(detail::Pick);
    size_t i = 0;
    while (i + 1 < pick.size() && choice >= pick[i])
      ++i;
    const auto &box = stage.softboxes[i];
    V delta = box.sample(u.at(detail::AreaU), u.at(detail::AreaV)) - origin;
    float distance = length(delta);
    V d = delta / distance;
    float facing = -dot(d, box.normal);
    if (facing <= 1e-6f)
      return {};
    return detail::Aim{d, box.rgb, distance,
                       share(i) * sq(distance) / (box.width * box.height * facing)};
  }

  static float sphere(Ray ray, const Orb &orb, float limit) {
    V o = ray.o - orb.center;
    float b = dot(o, ray.d), root = sq(b) - dot(o, o) + sq(orb.radius);
    if (root <= 0)
      return limit;
    float t = -b - sqrtf(root);
    return t > eps && t < limit ? t : limit;
  }
  static float cone(V origin, const Orb &orb) {
    V d = orb.center - origin;
    float sine2 = sq(orb.radius) / dot(d, d);
    // 1 - cos without cancellation for small, distant orbs.
    return sine2 >= 1 ? 2.f : sine2 / (1 + sqrtf(1 - sine2));
  }
  float orbPdf(V origin, const Orb &orb) const {
    return 1 / (tau * cone(origin, orb) * float(stage.orbs.size()));
  }

  std::optional<detail::Aim> aimOrb(V origin, const Draws &u) const {
    if (stage.orbs.empty())
      return {};
    const auto &orb =
        stage.orbs[min(int(u.orb(0) * stage.orbs.size()), int(stage.orbs.size()) - 1)];
    V axis = orb.center - origin;
    float cap = cone(origin, orb);
    if (cap >= 1)
      return {};
    float z = 1 - u.orb(1) * cap, r = sqrtf(max(0.f, 1 - sq(z))), turnBy = tau * u.orb(2);
    V n = unit(axis), t = perp(n), b = cross(n, t);
    V d = unit(t * (r * cosf(turnBy)) + b * (r * sinf(turnBy)) + n * z);
    float distance = sphere({origin, d}, orb, length(axis));
    return detail::Aim{d, orb.radiance, distance, orbPdf(origin, orb)};
  }

  // Straight-line attenuation between a vertex and a light sample.
  detail::Passage passage(Ray ray, float distance, const openpbr::MediumStack &inside) const {
    detail::Passage result;
    for (const auto &orb : stage.orbs)
      if (sphere(ray, orb, distance) < distance)
        return {V(0), false};
    Hit h = stage.mesh.trace(ray, visible, distance);
    if (h.id < 0 && inside.empty())
      return result;
    if (h.id >= 0 && stage.mesh.faces[h.id].kind != Crystal)
      return {V(0), false};
    openpbr::MediumStack media = inside;
    for (int crossing = 0; crossing < 24; ++crossing) {
      auto active = media.active();
      result.transmittance = result.transmittance * active.transmittance(h.id < 0 ? distance : h.t);
      if (h.id < 0)
        return result;
      if (stage.mesh.faces[h.id].kind != Crystal || photo::luma(result.transmittance) < 1e-4f)
        return {V(0), false};
      const Dielectric &glass = stage.glass(stage.mesh.sample(h));
      V g = stage.mesh.geometricNormal(h);
      bool entering = dot(ray.d, g) < 0;
      auto face = media.classify(glass.medium, entering);
      if (!face.is_null) {
        float loss = openpbr::fresnel_dielectric(abs(dot(ray.d, g)), min(face.eta_i, face.eta_t),
                                                 max(face.eta_i, face.eta_t));
        result.transmittance = result.transmittance * (1 - loss);
        result.crossed = true;
      }
      media.commit_transmission(glass.medium, entering);
      ray.o = ray.at(h.t + 3 * eps);
      distance -= h.t + 3 * eps;
      if (distance <= eps)
        return result;
      h = stage.mesh.trace(ray, visible, distance);
    }
    return {V(0), false};
  }

  // eval(direction) returns the scattered value, cosine included, and its sampling density.
  template <class Eval>
  Radiance lights(V origin, const openpbr::MediumStack &media, const Draws &u, Eval eval) const {
    auto arrive = [&](const std::optional<detail::Aim> &aim) -> V {
      if (!aim)
        return {};
      photo::Scatter f = eval(aim->direction);
      if (f.pdf <= 0)
        return {};
      auto way = passage({origin, aim->direction}, aim->distance - 4 * eps, media);
      float weight = way.crossed ? 1.f : photo::powerWeight(aim->pdf, f.pdf);
      return f.value * aim->radiance * way.transmittance * (weight / aim->pdf);
    };
    return {arrive(aimPanel(origin, u)), arrive(aimOrb(origin, u))};
  }

  static float remaining(const Path &path, float lightPdf) {
    switch (path.cover) {
    case Cover::None:
      return 1;
    case Cover::Shared:
      return photo::powerWeight(path.pdf, lightPdf);
    case Cover::Full:
      return 0;
    }
    throw std::logic_error("unknown light coverage");
  }

  // ---------- Floor ----------

  V floorPoint(int x, int z) const {
    const auto &f = *stage.floor;
    auto place = [](int i) { return 4.f * float(i) / float(cells) - 2.f; };
    return {f.center.x + f.reach_x * place(x), 0, f.center.z + f.reach_z * place(z)};
  }
  V openIrradiance(V p) const {
    constexpr int grid = 12, sky = 512;
    V sum;
    for (const auto &box : stage.softboxes)
      for (int i = 0; i < grid * grid; ++i) {
        V delta = box.sample((i % grid + .5f) / grid, (float(i / grid) + .5f) / grid) - p;
        float d2 = dot(delta, delta);
        V d = delta / sqrtf(d2);
        float facing = -dot(d, box.normal);
        if (facing > 0 && d.y > 0)
          sum += box.rgb * (d.y * facing * box.width * box.height / (d2 * grid * grid));
      }
    for (int i = 0; i < sky; ++i)
      sum += stage.room(upward((i + .5f) / sky, fract(.618033989f * i)), false) * (pi / sky);
    return sum;
  }
  static V upward(float u, float v) {
    float r = sqrtf(u);
    return {r * cosf(tau * v), sqrtf(max(0.f, 1 - u)), r * sinf(tau * v)};
  }
  void measureFloor() {
    irradiance.resize(size_t(cells + 1) * (cells + 1));
    for (int z = 0; z <= cells; ++z)
      for (int x = 0; x <= cells; ++x)
        irradiance[size_t(z) * (cells + 1) + x] = openIrradiance(floorPoint(x, z));
  }
  V openIrradianceAt(V p) const {
    const auto &f = *stage.floor;
    auto locate = [](float x) { return std::clamp((x + 2) * .25f, 0.f, 1.f) * cells; };
    float x = locate((p.x - f.center.x) / f.reach_x), z = locate((p.z - f.center.z) / f.reach_z);
    int i = min(int(x), cells - 1), j = min(int(z), cells - 1);
    auto row = [&](int k) {
      const V *start = &irradiance[size_t(k) * (cells + 1) + i];
      return mix(start[0], start[1], x - i);
    };
    return mix(row(j), row(j + 1), z - j);
  }

  // Light the object adds to or removes from the floor, relative to the open floor. The same
  // draws serve both sides of the difference, so an unaffected point is exactly zero.
  Radiance floorChange(V p, const Samples &samples, int event) const {
    Draws u(samples, event);
    V origin = p + V(0, 3 * eps, 0);
    auto diffuse = [](V d) { return photo::Scatter{V(max(0.f, d.y) / pi), max(0.f, d.y) / pi}; };
    Radiance change = lights(origin, {}, u, diffuse);
    if (auto aim = aimPanel(origin, u)) {
      auto f = diffuse(aim->direction);
      if (f.pdf > 0)
        change.studio +=
            -(f.value * aim->radiance) * (photo::powerWeight(aim->pdf, f.pdf) / aim->pdf);
    }
    Path path{{origin, upward(u.at(detail::LobeU), u.at(detail::LobeV))}};
    path.cover = Cover::Shared;
    path.pdf = path.ray.d.y / pi;
    path.direct = false;
    if (touchesObject(path.ray)) {
      change += follow(path, samples, event + 1, 0).light;
      auto open = panel(path.ray, detail::far);
      change.studio += -(open.pdf > 0 ? open.radiance * photo::powerWeight(path.pdf, open.pdf)
                                      : stage.room(path.ray.d, false));
    }
    return change.scaled(V(pi) / vmax(openIrradianceAt(p), V(1e-6f)));
  }
  bool touchesObject(Ray ray) const {
    for (const auto &orb : stage.orbs)
      if (sphere(ray, orb, detail::far) < detail::far)
        return true;
    return stage.mesh.trace(ray).id >= 0;
  }

  Radiance backdrop(V p, const Samples &samples, int event, float edge) const {
    const auto &floor = *stage.floor;
    float strength = floor.fade(p) * edge;
    if (strength <= 0)
      return {page, {}};
    Radiance change = floorChange(p, samples, event).scaled(V(strength));
    V lit = page + floor.glow(p) * strength;
    return {lit * (V(1) + change.studio), lit * change.accent};
  }

  // ---------- Path ----------

  detail::Arrival follow(Path path, const Samples &samples, int event, float edge) const {
    detail::Arrival out;
    const int last = event + max_events;
    for (; event < last; ++event) {
      Draws u(samples, event);
      Hit h = stage.mesh.trace(path.ray);
      float t = h.id >= 0 ? h.t : detail::far;
      const Orb *orb = nullptr;
      for (const auto &o : stage.orbs)
        if (float d = sphere(path.ray, o, t); d < t) {
          t = d;
          orb = &o;
        }
      if (!path.media.empty()) {
        auto segment = scatter(path, t, u, out);
        if (segment == detail::Segment::Lost)
          break;
        if (segment == detail::Segment::Scattered)
          continue;
      }
      if (orb) {
        out.light.accent += path.weight * orb->radiance * remaining(path, orbPdf(path.ray.o, *orb));
        break;
      }
      bool ground = stage.floor && path.ray.d.y < -1e-6f && path.ray.o.y > 0 &&
                    -path.ray.o.y / path.ray.d.y < t;
      if (ground)
        t = -path.ray.o.y / path.ray.d.y;
      if (!path.through) {
        auto box = panel(path.ray, t);
        if (box.pdf > 0) {
          out.light.studio += path.weight * box.radiance * remaining(path, box.pdf);
          break;
        }
      }
      if (path.through && (ground || t >= detail::far)) {
        Radiance behind =
            ground ? backdrop(path.ray.at(t), samples, event, edge) : Radiance{page, {}};
        out.page += behind.scaled(path.weight);
        out.clear += path.weight;
        break;
      }
      if (t >= detail::far) {
        out.light.studio += path.weight * stage.room(path.ray.d, path.direct);
        break;
      }
      bool alive = true;
      if (ground) {
        Opaque finish{stage.floor->albedo, V(0, 1, 0)};
        alive = shade(path, path.ray.at(t), V(0, 1, 0), finish, u, out);
      } else if (stage.mesh.faces[h.id].kind == Crystal) {
        alive = cross_glass(path, h, u, out);
      } else {
        Vertex v = stage.mesh.sample(h);
        V g = stage.mesh.geometricNormal(h);
        if (dot(g, path.ray.d) > 0)
          g = -g;
        Opaque finish = stage.stone(v, dot(v.n, g) >= 0 ? v.n : -v.n);
        out.light.accent += path.weight * finish.emission;
        alive = shade(path, v.p, g, finish, u, out);
      }
      if (!alive || (event >= 3 && !path.through && !survives(path, u)))
        break;
    }
    return out;
  }

  static bool survives(Path &path, const Draws &u) {
    // Lossless walks keep going. Killing them at random would blow up the survivors' weight.
    float keep = std::clamp(openpbr::max_comp(path.weight), .05f, 1.f);
    if (u.at(detail::Survive) >= keep)
      return false;
    path.weight = path.weight / keep;
    return true;
  }

  // Attenuates the segment, or stops inside it at a scattering point.
  detail::Segment scatter(Path &path, float t, const Draws &u, detail::Arrival &out) const {
    const auto medium = path.media.active();
    if (!medium.has_scattering()) {
      path.weight = path.weight * medium.transmittance(t);
      return detail::Segment::Clear;
    }
    const V sigma = medium.sigma_t();
    int channel = min(2, int(u.at(detail::Channel) * 3));
    float reach = -logf(max(1e-7f, 1 - u.at(detail::Distance))) / max(sigma[channel], 1e-6f);
    V through = medium.transmittance(min(reach, t));
    auto mean = [](V v) { return max(1e-12f, (v.x + v.y + v.z) / 3); };
    if (reach >= t) {
      path.weight = path.weight * (through / mean(through));
      return detail::Segment::Clear;
    }
    path.weight = path.weight * (through * medium.sigma_s / mean(through * sigma));
    V p = path.ray.at(reach), incoming = path.ray.d;
    out.light += lights(p, path.media, u, [&](V d) {
                   float phase = openpbr::hg_phase(dot(incoming, d), medium.g);
                   return photo::Scatter{V(phase), phase};
                 }).scaled(path.weight);
    path.ray = {p, openpbr::sample_hg(incoming, medium.g, u.at(detail::LobeU), u.at(detail::LobeV),
                                      path.pdf)};
    path.cover = Cover::Shared;
    path.through = path.direct = false;
    return survives(path, u) ? detail::Segment::Scattered : detail::Segment::Lost;
  }

  bool shade(Path &path, V p, V g, const Opaque &finish, const Draws &u,
             detail::Arrival &out) const {
    V n = dot(finish.normal, g) > .15f && dot(finish.normal, path.ray.d) < 0 ? finish.normal : g;
    photo::BSDF bsdf(n, perp(n), -path.ray.d, finish.albedo, finish.metal, finish.roughness, 0, 0,
                     finish.chalk);
    V origin = p + g * (3 * eps);
    auto eval = [&](V d) { return dot(d, g) > 0 ? bsdf.eval(d) : photo::Scatter{}; };
    out.light += lights(origin, path.media, u, eval).scaled(path.weight);
    V d = bsdf.sample(u.at(detail::Lobe), u.at(detail::LobeU), u.at(detail::LobeV));
    auto f = eval(d);
    if (f.pdf <= 1e-9f)
      return false;
    path.weight = path.weight * (f.value / f.pdf);
    path.ray = {origin, unit(d)};
    path.cover = Cover::Shared;
    path.pdf = f.pdf;
    path.through = path.direct = false;
    return true;
  }

  bool cross_glass(Path &path, Hit h, const Draws &u, detail::Arrival &out) const {
    Vertex v = stage.mesh.sample(h);
    const Dielectric &glass = stage.glass(v);
    V g = stage.mesh.geometricNormal(h);
    const bool entering = dot(path.ray.d, g) < 0;
    if (!entering)
      g = -g;
    auto face = path.media.classify(glass.medium, entering);
    if (face.is_null) {
      path.media.commit_transmission(glass.medium, entering);
      path.ray.o = v.p - g * (3 * eps);
      return true;
    }
    V n = dot(v.n, g) >= 0 ? v.n : -v.n;
    if (dot(n, path.ray.d) >= 0)
      n = g;
    openpbr::Params surface = glass.surface;
    surface.specular_ior = face.eta_t;
    openpbr::BSDF bsdf(surface, n, perp(n), -path.ray.d, face.eta_i);
    V outside = v.p + g * (3 * eps);
    const bool sampled = entering && !bsdf.is_delta();
    if (sampled)
      out.light += lights(outside, path.media, u, [&](V d) {
                     if (dot(d, g) <= 0)
                       return photo::Scatter{};
                     auto f = bsdf.eval(d);
                     return photo::Scatter{f.value, f.pdf};
                   }).scaled(path.weight);
    auto next = bsdf.sample(u.at(detail::Lobe), u.at(detail::LobeU), u.at(detail::LobeV));
    if (next.pdf <= 1e-9f || (dot(next.wi, g) < 0) != next.is_transmission)
      return false;
    path.weight = path.weight * (next.value / next.pdf);
    if (next.is_transmission) {
      path.media.commit_transmission(glass.medium, entering);
      path.ray = {v.p - g * (3 * eps), next.wi};
      if (path.cover != Cover::None)
        path.cover = Cover::Full;
      return true;
    }
    path.ray = {outside, next.wi};
    path.cover = sampled ? Cover::Shared : Cover::None;
    path.pdf = next.pdf;
    path.through = false;
    return true;
  }
};

namespace detail {
// One surface seen by the first hits of a pixel. Normal and depth are sums over its samples.
struct Patch {
  uint32_t id = 0;
  int samples = 0;
  V normal{};
  float depth = 0;
};
// Pixels rarely show more than three surfaces. Later ones join the last patch.
struct Pixel {
  std::array<Patch, 3> patches{};
  int count = 0;

  void add(const aov::AovSample &s) {
    int i = 0;
    while (i < count && patches[i].id != s.instance_id)
      ++i;
    if (i == int(patches.size()))
      --i;
    else if (i == count)
      patches[count++].id = s.instance_id;
    Patch &p = patches[i];
    ++p.samples;
    p.normal += s.shading_normal;
    p.depth += s.depth;
  }
};
struct Guides {
  std::vector<Pixel> pixels;
  std::vector<V> albedo, normal;
  std::vector<float> depth;
  std::vector<uint32_t> id;
};
constexpr uint32_t page_id = 1, stone_id = 2, glass_id = 16, edge_id = 0x80000000u;

template <class S> aov::AovSample guide(const S &stage, Ray ray) {
  aov::AovSample s;
  s.albedo = V(1);
  s.instance_id = page_id;
  Hit h = stage.mesh.trace(ray);
  if (h.id < 0)
    return s;
  Vertex v = stage.mesh.sample(h);
  s.depth = h.t;
  s.shading_normal = v.n;
  if (stage.mesh.faces[h.id].kind == Crystal) {
    s.instance_id = glass_id + stage.glass(v).medium.material_id;
    return s;
  }
  Opaque finish = stage.stone(v, v.n);
  s.albedo = vmax(finish.albedo, V(.03f));
  s.shading_normal = finish.normal;
  s.instance_id = stone_id;
  return s;
}

// Filtered colour of the surface in `patch`, from the nearest pixels that show nothing else.
inline std::optional<V> surfaceNear(const std::vector<V> &image, const Guides &guides, int width,
                                    int height, int x, int y, const Patch &patch) {
  const V normal = patch.normal / float(patch.samples);
  const float depth = patch.depth / float(patch.samples);
  for (int reach = 1; reach <= 3; ++reach) {
    V sum;
    float total = 0;
    for (int Y = max(0, y - reach); Y <= min(height - 1, y + reach); ++Y)
      for (int X = max(0, x - reach); X <= min(width - 1, x + reach); ++X) {
        const size_t j = size_t(Y) * width + X;
        if (guides.pixels[j].count != 1 || guides.id[j] != patch.id)
          continue;
        // Separate layers can share a material, so the donor must also lie on the same surface.
        if (depth > 0 && abs(guides.depth[j] - depth) > .02f * depth)
          continue;
        float facing = depth > 0 ? sat(dot(normal, guides.normal[j])) : 1.f;
        float weight = (.05f + facing * facing) / float(sq(X - x) + sq(Y - y));
        sum += image[j] * weight;
        total += weight;
      }
    if (total > 0)
      return sum / total;
  }
  return {};
}

// The filter cannot match a pixel that mixes surfaces, which would leave a noisy outline. Such a
// pixel is the blend of its clean neighbours by exact coverage. Slivers without a clean
// neighbour keep their own samples.
inline void rebuildSilhouettes(std::vector<V> &image, const Guides &guides, int width, int height,
                               int workers) {
  const std::vector<V> filtered = image;
  prisma::detail::parallelRows(height, workers, [&](int y) {
    for (int x = 0; x < width; ++x) {
      const size_t i = size_t(y) * width + x;
      const Pixel &pixel = guides.pixels[i];
      if (pixel.count < 2)
        continue;
      V sum;
      int samples = 0;
      bool complete = true;
      for (int k = 0; k < pixel.count && complete; ++k) {
        const Patch &patch = pixel.patches[k];
        auto color = surfaceNear(filtered, guides, width, height, x, y, patch);
        complete = color.has_value();
        if (complete)
          sum += *color * float(patch.samples);
        samples += patch.samples;
      }
      if (complete)
        image[i] = sum / float(samples);
    }
  });
}

inline std::vector<V> smooth(const aov::Film &film, const Guides &guides, bool stone, int workers) {
  reconstruct::FrameBuffers frame;
  frame.width = film.width();
  frame.height = film.height();
  frame.beauty = film.resolve_beauty();
  frame.normal = guides.normal;
  frame.depth = guides.depth;
  frame.instance_id = guides.id;
  if (stone)
    frame.albedo = guides.albedo;
  frame.variance.resize(film.pixel_count());
  for (size_t i = 0; i < frame.variance.size(); ++i)
    frame.variance[i] = film.variance(i) / float(max(1u, film.sample_count(i)));
  reconstruct::AtrousConfig config;
  config.sigma_color_min = .002f;
  config.demodulate_albedo = stone;
  config.workers = workers;
  // Rounded edges turn faster than the default tolerance allows, which leaves the kernel's grid
  // showing along every bevel.
  config.sigma_normal = 24;
  config.iterations = 5;
  auto image = reconstruct::denoise_atrous(frame, config);
  rebuildSilhouettes(image, guides, int(frame.width), int(frame.height), workers);
  return image;
}

// Smallest straight-alpha texel, at least `opacity`, that shows `target` over `under`.
inline void cover(V target, V under, float opacity, uint8_t *texel) {
  float alpha = opacity;
  for (int k = 0; k < 3; ++k) {
    float change = target[k] - under[k];
    alpha =
        max(alpha, change > 0 ? change / max(1 - under[k], 1e-6f) : -change / max(under[k], 1e-6f));
  }
  // Below half a display step the page already shows the target.
  V gap = target - under;
  bool same = max(abs(gap.x), max(abs(gap.y), abs(gap.z))) < .5f / 255;
  int steps = same && opacity < .5f / 255 ? 0 : std::clamp(int(ceilf(sat(alpha) * 255)), 0, 255);
  texel[3] = uint8_t(steps);
  float a = steps / 255.f;
  for (int k = 0; k < 3; ++k)
    texel[k] = steps ? uint8_t(sat((target[k] - under[k] * (1 - a)) / a) * 255 + .5f) : 0;
}
} // namespace detail

// Rounds to display steps with a threshold that varies over a 4x4 tile, so a slow fade mixes two
// steps instead of forming rings. Random thresholds look the same but make the image files
// several times larger. A colour that is already a whole step never moves.
inline V dither(V encoded, int x, int y) {
  constexpr int tile[4][4] = {{0, 8, 2, 10}, {12, 4, 14, 6}, {3, 11, 1, 9}, {15, 7, 13, 5}};
  const float shift = (float(tile[y & 3][x & 3]) + .5f) / 16 - .5f;
  auto step = [&](float value) {
    return std::clamp(floorf(value * 255 + .5f + shift), 0.f, 255.f) / 255;
  };
  return {step(encoded.x), step(encoded.y), step(encoded.z)};
}

// What a browser shows for a texel with normal blending.
inline V composite(const uint8_t *texel, V under) {
  float a = texel[3] / 255.f;
  return V(texel[0], texel[1], texel[2]) * (a / 255) + under * (1 - a);
}

// One frame, collected over one or more moments while the shutter is open. Each moment brings its
// own stage, so whatever moves between them blurs along its path.
class Exposure {
  Shot shot;
  int moments, next = 0;
  aov::Film studio, accent, pageStudio, pageAccent, clear, first;
  std::vector<int> hits;
  detail::Guides guides;

  static aov::Film film(const Shot &shot, float limit, aov::AovMask channels) {
    if (shot.width < 1 || shot.height < 1 || shot.spp < 1 || shot.max_events < 1)
      throw std::invalid_argument("invalid shot size, samples or event limit");
    aov::FilmConfig c;
    c.width = uint32_t(shot.width);
    c.height = uint32_t(shot.height);
    c.target_spp = uint32_t(shot.spp);
    c.max_sample_luminance = limit;
    c.aovs = channels;
    return aov::Film(c);
  }
  static constexpr aov::AovMask light =
      aov::aovBit(aov::Aov::Beauty) | aov::aovBit(aov::Aov::Variance);

  std::vector<V> neural(std::vector<V> image) {
    Oidn::shared().filter(image, guides.albedo, guides.normal, shot.width, shot.height,
                          shot.workers);
    return image;
  }

public:
  explicit Exposure(const Shot &settings, int count = 1)
      : shot(settings), moments(count), studio(film(shot, shot.sample_limit, light)),
        accent(film(shot, shot.sample_limit, light)),
        pageStudio(film(shot, shot.sample_limit, light)),
        pageAccent(film(shot, shot.sample_limit, light)), clear(film(shot, 0, light)),
        first(film(shot, 0,
                   aov::aovBit(aov::Aov::Albedo) | aov::aovBit(aov::Aov::ShadingNormal) |
                       aov::aovBit(aov::Aov::Depth))),
        hits(size_t(shot.width) * shot.height) {
    if (count < 1 || shot.spp % count)
      throw std::invalid_argument("samples must divide evenly over the moments");
    if (shot.denoiser == Denoiser::Neural)
      Oidn::shared(); // Fail before the render, not after it.
    guides.pixels.resize(hits.size());
  }

  template <class S, class Camera> void add(const S &stage, const Camera &lens) {
    if (next == moments)
      throw std::logic_error("the shutter is already closed");
    const Tracer<S> tracer(stage, shot);
    const int w = shot.width, h = shot.height, from = next++;
    prisma::detail::parallelRows(h, shot.workers, [&](int y) {
      for (int x = 0; x < w; ++x) {
        const size_t i = size_t(y) * w + x;
        auto store = [i](aov::Film &f, V value) {
          aov::AovSample s;
          s.beauty = value;
          f.add_sample(i, s);
        };
        // Every moment takes samples from the whole pattern, so each one covers the pixel evenly.
        for (int step = from; step < shot.spp; step += moments) {
          Samples s{hash32(uint32_t(i) ^ 0x517cc1b7u), step};
          float u = (x + s.at(0)) / w, v = (y + s.at(1)) / h;
          float edge = ease(0, .12f, min(u, 1 - u)) * ease(0, .12f, min(v, 1 - v));
          Ray ray = lens.ray(u, v, s);
          auto seen = tracer.camera(ray, s, edge);
          store(studio, seen.light.studio);
          store(accent, seen.light.accent);
          store(pageStudio, seen.page.studio);
          store(pageAccent, seen.page.accent);
          store(clear, seen.clear);
          auto g = detail::guide(stage, ray);
          first.add_sample(i, g);
          hits[i] += g.instance_id == detail::page_id ? 0 : 1;
          guides.pixels[i].add(g);
        }
      }
    });
  }

  Plates finish() {
    if (next != moments)
      throw std::logic_error("the shutter is still open");
    const size_t n = hits.size();
    guides.id.resize(n);
    guides.albedo.resize(n);
    guides.normal.resize(n);
    guides.depth.resize(n);
    for (size_t i = 0; i < n; ++i) {
      // A silhouette pixel gets an id of its own, so the filter neither reads nor blurs it.
      const auto &pixel = guides.pixels[i];
      guides.id[i] = pixel.count == 1 ? pixel.patches[0].id : detail::edge_id + uint32_t(i);
      guides.albedo[i] = first.albedo(i);
      // The network expects the mean over the pixel, so a barely covered one hardly shows. The
      // filter compares directions and needs unit length.
      const V normal = first.shading_normal(i);
      guides.normal[i] = shot.denoiser == Denoiser::Neural ? normal
                         : guides.id[i] == detail::page_id ? V(0, 1, 0)
                                                           : unit(normal);
      guides.depth[i] = first.depth(i);
    }
    auto clean = [&](const aov::Film &f, bool stone) -> std::vector<V> {
      switch (shot.denoiser) {
      case Denoiser::None:
        return f.resolve_beauty();
      case Denoiser::Atrous:
        return detail::smooth(f, guides, stone, shot.workers);
      case Denoiser::Neural:
        return neural(f.resolve_beauty());
      }
      throw std::logic_error("unknown denoiser");
    };
    Plates out{shot.width,
               shot.height,
               clean(studio, true),
               clean(accent, true),
               clean(pageStudio, false),
               clean(pageAccent, false),
               std::vector<float>(n),
               std::vector<float>(n)};
    const auto share = clean(clear, false);
    for (size_t i = 0; i < n; ++i) {
      out.clear[i] = sat(min(share[i].x, min(share[i].y, share[i].z)));
      out.covered[i] = float(hits[i]) / float(shot.spp);
    }
    if (shot.denoiser == Denoiser::Neural) {
      // Coverage must follow the filtered light, or blurred edges break up into dots.
      std::vector<V> covered(out.covered.begin(), out.covered.end());
      covered = neural(std::move(covered));
      for (size_t i = 0; i < n; ++i)
        out.covered[i] = sat(covered[i].x);
    }
    return out;
  }
};

template <class S, class Camera>
Plates expose(const S &stage, const Camera &lens, const Shot &shot) {
  Exposure exposure(shot);
  exposure.add(stage, lens);
  return exposure.finish();
}

inline Layers develop(const Plates &plates, float exposure, V page) {
  const size_t n = size_t(plates.width) * plates.height;
  for (auto *plate : {&plates.studio, &plates.accent, &plates.page_studio, &plates.page_accent})
    if (plate->size() != n)
      throw std::invalid_argument("plates disagree on size");
  if (plates.clear.size() != n || plates.covered.size() != n)
    throw std::invalid_argument("plates disagree on size");
  for (int k = 0; k < 3; ++k)
    if (abs(page[k] * 255 - roundf(page[k] * 255)) > .005f)
      // Dithering would speckle the open page.
      throw std::invalid_argument("page colour is not a whole 8-bit step");
  Layers out{plates.width, plates.height, std::vector<uint8_t>(n * 4), std::vector<uint8_t>(n * 4)};
  for (size_t i = 0; i < n; ++i) {
    // The curve is not linear, so it applies to the covered part and coverage blends the result.
    // Developing the pixel average would outline every silhouette in light.
    auto display = [&](V light) {
      float covered = plates.covered[i];
      return covered > 0 ? film(light * (exposure / covered)) * covered : V(0);
    };
    const int x = int(i % size_t(plates.width)), y = int(i / size_t(plates.width));
    V dim = dither(encode(display(plates.studio[i]) + plates.page_studio[i]), x, y);
    V lit = dither(encode(display(plates.studio[i] + plates.accent[i]) + plates.page_studio[i] +
                          plates.page_accent[i]),
                   x, y);
    uint8_t *base = &out.base[i * 4];
    detail::cover(dim, page, 1 - plates.clear[i], base);
    detail::cover(lit, composite(base, page), 0, &out.glow[i * 4]);
  }
  return out;
}

} // namespace prisma::product
