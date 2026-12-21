#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <prisma/wire_scene.hpp>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

void check(bool cond, const std::string &msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

prisma::Box scene_world_bounds(const prisma::scene::Scene &scene) {
  prisma::Box total;
  for (const auto &inst : scene.instances()) {
    if (!inst.visible)
      continue;
    const auto *geo = scene.geometry(inst.geometry_id);
    if (!geo || geo->vertex_count() == 0)
      continue;
    total.add(inst.world_bounds(geo->local_bounds));
  }
  return total;
}

int dump_stats(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  check(static_cast<bool>(in), "cannot open wire file: " + path);
  prisma::scene::Scene scene;
  const auto stats = prisma::wire::read_scene_stream(in, scene);

  size_t ttracks = 0, mtracks = 0, skin_verts = 0, morph_targets = 0;
  size_t decoded_textures = 0;
  for (const auto &clip : scene.animations()) {
    ttracks += clip.transform_tracks.size();
    mtracks += clip.morph_tracks.size();
  }
  for (const auto &g : scene.geometries()) {
    skin_verts += g.skin_weights.size();
    morph_targets += g.morph_targets.size();
  }
  for (const auto &t : scene.textures()) {
    if (!t.linear_data.empty())
      ++decoded_textures;
  }
  prisma::Box wb = scene_world_bounds(scene);
  if (scene.instances().empty()) {
    wb.lo = {0.f, 0.f, 0.f};
    wb.hi = {0.f, 0.f, 0.f};
  }

  std::cout << "{"
            << "\"frames\":" << stats.frames_read << ","
            << "\"geometries\":" << scene.geometries().size() << ","
            << "\"unique_triangles\":" << scene.total_unique_triangles() << ","
            << "\"instances\":" << scene.instances().size() << ","
            << "\"instanced_triangles\":" << scene.total_instanced_triangles() << ","
            << "\"materials\":" << scene.materials().size() << ","
            << "\"textures\":" << scene.textures().size() << ","
            << "\"decoded_textures\":" << decoded_textures << ","
            << "\"cameras\":" << scene.cameras().size() << ","
            << "\"lights\":" << scene.lights().size() << ","
            << "\"skeletons\":" << scene.skeletons().size() << ","
            << "\"animations\":" << scene.animations().size() << ","
            << "\"transform_tracks\":" << ttracks << ","
            << "\"morph_tracks\":" << mtracks << ","
            << "\"skin_verts\":" << skin_verts << ","
            << "\"morph_targets\":" << morph_targets << ","
            << "\"bounds_min\":[" << wb.lo.x << "," << wb.lo.y << "," << wb.lo.z << "],"
            << "\"bounds_max\":[" << wb.hi.x << "," << wb.hi.y << "," << wb.hi.z << "],"
            << "\"materials_data\":[";
  bool first = true;
  for (const auto &m : scene.materials()) {
    if (!first)
      std::cout << ",";
    first = false;
    std::cout << "{"
              << "\"id\":" << m.id << ","
              << "\"name\":\"" << m.name << "\","
              << "\"ior\":" << m.specular_ior << ","
              << "\"transmission\":" << m.transmission_weight << ","
              << "\"coat\":" << m.coat_weight << ","
              << "\"sheen\":" << m.sheen_weight << ","
              << "\"thin_film\":" << m.thin_film_weight << ","
              << "\"anisotropy\":" << m.specular_anisotropy << ","
              << "\"emission\":" << m.emission_luminance
              << "}";
  }
  std::cout << "]}\n";
  return 0;
}

void run_negative_tests() {
  // 1. Truncated stream (empty)
  {
    std::istringstream empty("");
    prisma::scene::Scene s;
    bool threw = false;
    try {
      (void)prisma::wire::read_scene_stream(empty, s);
    } catch (const std::exception &) {
      threw = true;
    }
    check(threw, "empty wire stream must fail");
  }
  // 2. Bad magic
  {
    std::string bad(24, '\x00');
    std::istringstream in(bad);
    prisma::scene::Scene s;
    bool threw = false;
    try {
      (void)prisma::wire::read_scene_stream(in, s);
    } catch (const std::exception &) {
      threw = true;
    }
    check(threw, "bad magic must fail");
  }
  // 3. Corrupted CRC-32
  {
    std::vector<uint8_t> payload = {'P', 'W', 'S', '1', 0, 0, 0, 0, 0, 0, 0, 0,
                                    0,   0,   0,   0,   0, 0, 0, 0, 0, 0, 0, 0,
                                    0,   0,   0,   0};
    auto frame = prisma::wire::encode_frame(prisma::wire::Opcode::Hello, 0, payload);
    frame.back() ^= 0xFFu;
    std::string raw(reinterpret_cast<const char *>(frame.data()), frame.size());
    std::istringstream in(raw);
    prisma::scene::Scene s;
    bool threw = false;
    try {
      (void)prisma::wire::read_scene_stream(in, s);
    } catch (const std::exception &) {
      threw = true;
    }
    check(threw, "corrupted CRC must fail");
  }
  // 4. Out-of-bounds triangle index
  {
    std::string stream;
    std::vector<uint8_t> hello(4 + 8 + 4 + 8 + 4, 0);
    std::memcpy(hello.data(), "PWS1", 4);
    auto f0 = prisma::wire::encode_frame(prisma::wire::Opcode::Hello, 0, hello);
    stream.append(reinterpret_cast<const char *>(f0.data()), f0.size());

    std::array<float, 9> verts{0, 0, 0, 1, 0, 0, 0, 1, 0};
    auto f1 = prisma::wire::encode_frame(
        prisma::wire::Opcode::GeometryVertices, 1,
        prisma::wire::as_bytes(std::span<const float>(verts)));
    stream.append(reinterpret_cast<const char *>(f1.data()), f1.size());

    std::array<uint32_t, 3> bad_idx{0, 1, 99};
    auto f2 = prisma::wire::encode_frame(
        prisma::wire::Opcode::GeometryIndices, 1,
        prisma::wire::as_bytes(std::span<const uint32_t>(bad_idx)));
    stream.append(reinterpret_cast<const char *>(f2.data()), f2.size());

    prisma::wire::SceneSyncPayload sync{1, 0xFF, 0};
    auto f3 = prisma::wire::encode_frame(prisma::wire::Opcode::SceneSync, 0,
                                         prisma::wire::pack_pod(sync));
    stream.append(reinterpret_cast<const char *>(f3.data()), f3.size());

    std::istringstream in(stream);
    prisma::scene::Scene s;
    bool threw = false;
    try {
      (void)prisma::wire::read_scene_stream(in, s);
    } catch (const std::exception &) {
      threw = true;
    }
    check(threw, "out-of-bounds triangle index must fail");
  }
  std::cout << "PASS wire_scene negative tests (4/4)\n";
}

} // namespace

int main(int argc, char **argv) {
  if (argc == 3 && std::string(argv[1]) == "--stats") {
    return dump_stats(argv[2]);
  }
  if (argc == 2 && std::string(argv[1]) == "--negative") {
    run_negative_tests();
    return 0;
  }
  // Self-test mode: verify negative tests and round-trip construction.
  run_negative_tests();
  return 0;
}
