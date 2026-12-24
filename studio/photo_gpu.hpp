#pragma once
#include "photo.hpp"
#include <bit>
#include <iterator>
#include <limits>

namespace workbench {
// PGP1: little-endian 32-bit words. Section offsets are in words, not bytes.
// Keep the header, strides and camera slots in sync with photo.wgsl.
struct PhotoPacket {
  enum Header {
    Magic,
    Words,
    Nodes,
    NodeCount,
    Triangles,
    Objects,
    Materials,
    Textures,
    Maps,
    Lights,
    LightCount,
    Layer,
    Sobol,
    Bounces,
    Marble,
    Environment,
    HeaderSize
  };
  std::vector<uint32_t> words = std::vector<uint32_t>(HeaderSize);
  void put(float f) { words.push_back(std::bit_cast<uint32_t>(f)); }
  void put(V v, float w = 0) {
    for (float f : {v.x, v.y, v.z, w})
      put(f);
  }
  void uint4(uint32_t x, uint32_t y = 0, uint32_t z = 0, uint32_t w = 0) {
    words.insert(words.end(), {x, y, z, w});
  }
  uint32_t offset() const {
    if (words.size() > std::numeric_limits<uint32_t>::max())
      throw std::length_error("Photoreal packet exceeds address space");
    return uint32_t(words.size());
  }
  PhotoPacket(const PhotoSet &set, V eye, V target, float fov, const Vapor &vapor) {
    if (set.physical || set.blue || set.seed || set.neural || set.detail || set.noise > 0)
      throw std::invalid_argument("Photoreal GPU does not support this engine option");
    // Derive the actual lens basis on the CPU, including Lens validation.
    (void)set.camera(eye, target, fov);
    const float mm = set.focal ? set.focal : 18 / tanf(rad(fov) * .5f);
    if (set.focal)
      fov = 2 * atanf(18 / set.focal) * 180 / pi;
    if (set.focus)
      target = eye + unit(target - eye) * (.01f * set.focus);
    const V forward = target - eye, right = unit(cross(forward, {0, 1, 0}));
    words[Magic] = 0x31504750u;
    words[Bounces] = uint32_t(set.bounces);
    words[Marble] = uint32_t(set.marble);
    put(eye, set.stop ? .005f * mm / set.stop : 0);
    put(forward, length(forward) * tanf(rad(fov) * .5f));
    put(right, set.exposure);
    put(unit(cross(right, forward)), set.gain);
    put(set.floor, set.radius);
    put(set.front, set.start);
    put({set.curve, set.rough, vapor.density}, vapor.seconds);
    put(vapor.base, vapor.height);

    if (!set.scene.skins.empty() || set.sun || set.haze)
      throw std::invalid_argument("Photoreal GPU does not support imported materials, sky or haze");
    const Mesh &mesh = set.world->merged();
    const auto nodes = mesh.linearNodes();
    words[Nodes] = offset();
    words[NodeCount] = uint32_t(nodes.size());
    for (const auto &n : nodes) {
      put(n.box.lo, std::bit_cast<float>(uint32_t(n.first)));
      put(n.box.hi, std::bit_cast<float>(uint32_t(n.count)));
    }
    words[Triangles] = offset();
    for (const auto &f : mesh.faces) {
      const auto &a = mesh.points[f.a], &b = mesh.points[f.b], &c = mesh.points[f.c];
      put(a.p, std::bit_cast<float>(uint32_t(f.kind)));
      put(b.p - a.p);
      put(c.p - a.p);
      put(a.n, a.attr.x);
      put(b.n, b.attr.x);
      put(c.n, c.attr.x);
      put(a.local);
      put(b.local);
      put(c.local);
    }
    words[Objects] = offset();
    for (const auto &o : set.scene.objects) {
      put(o.pos, std::bit_cast<float>(uint32_t(o.ink)));
      put(o.axes.x);
      put(o.axes.y);
      put(o.axes.z);
    }
    words[Materials] = offset();
    for (const auto &m : set.scene.palette) {
      put(m.color, m.metal);
      put({m.rough, m.ior, m.anisotropy}, m.coat);
    }
    words[Textures] = offset();
    std::map<const Map *, uint32_t> ids;
    uint32_t id = 1; // 0 = no map
    for (const auto &entry : set.maps.cache)
      ids.emplace(&entry.second, id++);
    auto mapId = [&](const Map *map) { return map ? ids.at(map) : 0; };
    for (const auto &t : set.textures) {
      put(t.u, t.scale);
      put(t.v, t.amount);
      put(t.axis, std::bit_cast<float>(uint32_t(t.pattern)));
      uint4(mapId(t.color), mapId(t.roughness), mapId(t.normal), mapId(t.height));
    }
    words[Maps] = offset();
    uint32_t desc = offset();
    words.resize(words.size() + size_t(id) * 4);
    for (const auto &entry : set.maps.cache) {
      const auto &map = entry.second;
      size_t slot = desc + size_t(ids.at(&map)) * 4;
      words[slot] = offset();
      words[slot + 1] = uint32_t(map.w);
      words[slot + 2] = uint32_t(map.h);
      for (int i = 0; i < map.w * map.h; ++i)
        put(map.texel(i));
    }
    words[Lights] = offset();
    words[LightCount] = uint32_t(set.boxes.size());
    for (const auto &l : set.boxes) {
      put(l.p, l.width);
      put(l.axis, l.height);
      put(l.up);
      put(l.normal);
      put(l.rgb);
    }
    words[Layer] = offset();
    static const photo::LayerEnergy lut;
    auto energy = [&](V e) {
      put(e.x);
      put(e.y);
    };
    for (const auto &row : lut.table)
      for (V e : row)
        energy(e);
    for (V e : lut.average)
      energy(e);
    words[Sobol] = offset();
    static constexpr photo::PathSamples::Table sobol;
    for (const auto &row : sobol.data)
      words.insert(words.end(), std::begin(row), std::end(row));
    if (set.env.mean) { // 0 = no panorama
      words[Environment] = offset();
      set.env.pack([&](uint32_t word) { words.push_back(word); });
    }
    words[Words] = offset();
  }
};
} // namespace workbench
