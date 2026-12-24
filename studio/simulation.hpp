#pragma once
#include <prisma/dynamics.hpp>
#include <string>
#include <map>
#include <variant>

namespace workbench {
// Bounded checkpoints keyed by the entire local simulation specification
// except for time. Never depend on object identity or render request order.
struct Checkpoints {
  using State = std::variant<prisma::dynamics::Cloth, prisma::dynamics::Liquid>;
  struct Entry {
    int tick;
    State state;
  };
  std::map<std::string, Entry> entries;
  template <class T, class Init, class Advance>
  T &get(const std::string &key, int ticks, Init init, Advance advance) {
    auto it = entries.find(key);
    if (it == entries.end() || ticks < it->second.tick) {
      if (it == entries.end() && entries.size() >= 8)
        entries.erase(entries.begin());
      it = entries.insert_or_assign(key, Entry{0, init()}).first;
    }
    auto &e = it->second;
    auto &data = std::get<T>(e.state);
    for (; e.tick < ticks; e.tick++)
      advance(data);
    return data;
  }
};
template <class Reader>
prisma::Mesh simulation(const std::string &kind, int resolution, Reader &r, Checkpoints *cache) {
  using namespace prisma;
  using namespace prisma::dynamics;
  if (kind == "sculpt") {
    float blend = r.number();
    std::vector<sculpt::Brush> brushes(r.count());
    for (auto &b : brushes)
      b = {r.vec(), r.vec(), bool(r.count(1))};
    return sculpt::sculpt(brushes, blend, resolution);
  }
  int ticks = r.count();
  check(!r.input.eof(), "incomplete simulation");
  std::string key =
      kind + " " + std::to_string(resolution) + r.input.str().substr(size_t(r.input.tellg()));
  Checkpoints local;
  auto &store = cache ? *cache : local;
  float floor = r.number();
  V acceleration = r.vec();
  std::vector<Ball> obstacles(r.count());
  for (auto &b : obstacles) {
    b = {r.vec(), r.number()};
    check(b.radius > 0, "invalid obstacle");
  }
  constexpr float dt = 1.f / 120;
  if (kind == "cloth") {
    int rows = r.count(512), pattern = r.count(2);
    float width = r.number(), drop = r.number(), flare = r.number();
    auto &sheet = store.get<Cloth>(
        key, ticks, [&] { return Cloth(resolution, rows, width, drop, pattern, flare); },
        [&](Cloth &c) { c.advance(dt, acceleration, floor, obstacles); });
    return sheet.mesh();
  }
  int n = r.count(48);
  float pitch = r.number(), width = r.number();
  check(width >= n * pitch, "tank too narrow");
  V initial = r.vec();
  auto &body = store.get<Liquid>(
      key, ticks, [&] { return Liquid(n, pitch, initial); },
      [&](Liquid &l) { l.advance(dt, acceleration, floor, .5f * (width - pitch), obstacles); });
  return body.mesh(resolution);
}
} // namespace workbench
