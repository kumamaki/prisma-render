#pragma once
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <istream>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

// Compact binary framing protocol for streaming heavy geometry, texture, and
// scene-state buffers alongside the existing transactional Studio JSONL channel.
// Python counterpart: studio/wire.py.
namespace prisma::wire {

static_assert(std::endian::native == std::endian::little,
              "Prisma wire protocol assumes little-endian byte order");

inline constexpr uint32_t kWireMagic = 0x574D5250u; // "PRMW" little-endian
inline constexpr uint16_t kWireVersion = 1u;
inline constexpr uint32_t kMaxPayloadBytes = 256u * 1024u * 1024u; // 256 MiB

inline constexpr uint32_t kFlagNone = 0u;
inline constexpr uint32_t kFlagIncremental = 1u << 0;
inline constexpr uint32_t kFlagEndOfBatch = 1u << 1;

enum class Opcode : uint16_t {
  Hello = 0x0001,
  Ack = 0x0002,
  Error = 0x0003,
  GeometryVertices = 0x0010,
  GeometryNormals = 0x0011,
  GeometryIndices = 0x0012,
  GeometryUvs = 0x0013,
  GeometryTangents = 0x0014,
  GeometryCurves = 0x0015,
  InstanceTransforms = 0x0020,
  InstanceBatch = 0x0021,
  TextureData = 0x0030,
  MaterialBatch = 0x0040,
  LightBatch = 0x0050,
  CameraState = 0x0060,
  FilmHeader = 0x0070,
  SceneSync = 0x0080
};

#pragma pack(push, 1)
struct FrameHeader {
  uint32_t magic = kWireMagic;
  uint16_t version = kWireVersion;
  uint16_t opcode = 0;
  uint32_t resource_id = 0;
  uint32_t flags = kFlagNone;
  uint32_t payload_length = 0;
  uint32_t crc32 = 0;
};
#pragma pack(pop)

static_assert(sizeof(FrameHeader) == 24, "Wire FrameHeader must be exactly 24 bytes");
static_assert(offsetof(FrameHeader, magic) == 0);
static_assert(offsetof(FrameHeader, version) == 4);
static_assert(offsetof(FrameHeader, opcode) == 6);
static_assert(offsetof(FrameHeader, resource_id) == 8);
static_assert(offsetof(FrameHeader, flags) == 12);
static_assert(offsetof(FrameHeader, payload_length) == 16);
static_assert(offsetof(FrameHeader, crc32) == 20);

struct Frame {
  FrameHeader header{};
  std::vector<uint8_t> payload;

  Opcode opcode() const { return static_cast<Opcode>(header.opcode); }
};

// Standard IEEE 802.3 CRC-32 (reflected polynomial 0xEDB88320u).
// Matches Python zlib.crc32(data) & 0xFFFFFFFF.
inline uint32_t crc32(std::span<const uint8_t> data) {
  static constexpr auto table = [] {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k)
        c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      t[i] = c;
    }
    return t;
  }();
  uint32_t crc = 0xFFFFFFFFu;
  for (uint8_t b : data)
    crc = table[(crc ^ b) & 0xFFu] ^ (crc >> 8);
  return crc ^ 0xFFFFFFFFu;
}

inline void validate_header(const FrameHeader &h) {
  if (h.magic != kWireMagic)
    throw std::runtime_error("wire: invalid magic");
  if (h.version != kWireVersion)
    throw std::runtime_error("wire: unsupported version");
  if (h.payload_length > kMaxPayloadBytes)
    throw std::runtime_error("wire: payload exceeds limit");
}

inline FrameHeader make_header(Opcode op, uint32_t resource_id, std::span<const uint8_t> payload,
                               uint32_t flags = kFlagNone) {
  if (payload.size() > kMaxPayloadBytes)
    throw std::length_error("wire: payload exceeds limit");
  return FrameHeader{kWireMagic,
                     kWireVersion,
                     static_cast<uint16_t>(op),
                     resource_id,
                     flags,
                     static_cast<uint32_t>(payload.size()),
                     crc32(payload)};
}

inline std::vector<uint8_t> encode_frame(Opcode op, uint32_t resource_id,
                                         std::span<const uint8_t> payload,
                                         uint32_t flags = kFlagNone) {
  FrameHeader h = make_header(op, resource_id, payload, flags);
  std::vector<uint8_t> out(sizeof(FrameHeader) + payload.size());
  std::memcpy(out.data(), &h, sizeof(FrameHeader));
  if (!payload.empty())
    std::memcpy(out.data() + sizeof(FrameHeader), payload.data(), payload.size());
  return out;
}

inline Frame decode_frame(std::span<const uint8_t> bytes) {
  if (bytes.size() < sizeof(FrameHeader))
    throw std::runtime_error("wire: truncated frame header");
  Frame frame;
  std::memcpy(&frame.header, bytes.data(), sizeof(FrameHeader));
  validate_header(frame.header);
  const size_t total = sizeof(FrameHeader) + size_t(frame.header.payload_length);
  if (bytes.size() < total)
    throw std::runtime_error("wire: truncated frame payload");
  auto payload_span = bytes.subspan(sizeof(FrameHeader), frame.header.payload_length);
  if (crc32(payload_span) != frame.header.crc32)
    throw std::runtime_error("wire: CRC32 mismatch");
  frame.payload.assign(payload_span.begin(), payload_span.end());
  return frame;
}

inline void write_frame(std::ostream &out, Opcode op, uint32_t resource_id,
                        std::span<const uint8_t> payload, uint32_t flags = kFlagNone) {
  FrameHeader h = make_header(op, resource_id, payload, flags);
  out.write(reinterpret_cast<const char *>(&h), sizeof(FrameHeader));
  if (!payload.empty())
    out.write(reinterpret_cast<const char *>(payload.data()), std::streamsize(payload.size()));
  if (!out)
    throw std::runtime_error("wire: failed writing frame");
}

// Returns false cleanly on EOF before header starts; throws on truncation or bad CRC.
inline bool read_frame(std::istream &in, Frame &frame) {
  FrameHeader h{};
  in.read(reinterpret_cast<char *>(&h), sizeof(FrameHeader));
  if (in.gcount() == 0 && in.eof())
    return false;
  if (in.gcount() != std::streamsize(sizeof(FrameHeader)))
    throw std::runtime_error("wire: truncated frame header");
  validate_header(h);
  frame.header = h;
  frame.payload.resize(h.payload_length);
  if (h.payload_length > 0) {
    in.read(reinterpret_cast<char *>(frame.payload.data()), std::streamsize(h.payload_length));
    if (in.gcount() != std::streamsize(h.payload_length))
      throw std::runtime_error("wire: truncated frame payload");
  }
  if (crc32(frame.payload) != h.crc32)
    throw std::runtime_error("wire: CRC32 mismatch");
  return true;
}

// Typed span helper for trivially copyable GPU ABI or primitive arrays.
template <class T> inline std::span<const uint8_t> as_bytes(std::span<const T> values) {
  static_assert(std::is_trivially_copyable_v<T>);
  return {reinterpret_cast<const uint8_t *>(values.data()), values.size_bytes()};
}

template <class T> inline std::vector<uint8_t> pack_pod(const T &value) {
  static_assert(std::is_trivially_copyable_v<T>);
  std::vector<uint8_t> out(sizeof(T));
  std::memcpy(out.data(), &value, sizeof(T));
  return out;
}

template <class T> inline T unpack_pod(std::span<const uint8_t> payload) {
  static_assert(std::is_trivially_copyable_v<T>);
  if (payload.size() != sizeof(T))
    throw std::runtime_error("wire: unexpected payload size");
  T value{};
  std::memcpy(&value, payload.data(), sizeof(T));
  return value;
}

// 16-byte payload for Opcode::SceneSync.
struct SceneSyncPayload {
  uint64_t version = 0;
  uint32_t dirty_mask = 0;
  uint32_t reserved = 0;
};
static_assert(sizeof(SceneSyncPayload) == 16);

// 16-byte prefix header for Opcode::TextureData before raw pixels.
struct TextureHeaderPayload {
  uint32_t width = 0;
  uint32_t height = 0;
  uint8_t format = 0;      // scene::TextureFormat
  uint8_t color_space = 0; // scene::ColorSpace
  uint16_t channels = 4;
  uint32_t byte_length = 0;
};
static_assert(sizeof(TextureHeaderPayload) == 16);

} // namespace prisma::wire
