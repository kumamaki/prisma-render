#pragma once
#include "aov.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace prisma::exr {

inline constexpr uint32_t kMagic = 20000630u; // 0x01312f76
inline constexpr uint32_t kVersion = 2u;
inline constexpr uint32_t kFlagTiled = 0x200u;
inline constexpr uint32_t kFlagLongNames = 0x400u;
inline constexpr uint32_t kFlagNonImage = 0x800u;
inline constexpr uint32_t kFlagMultiPart = 0x1000u;
inline constexpr uint32_t kPixelTypeFloat = 2u;
inline constexpr uint8_t kCompressionNone = 0u;
inline constexpr uint8_t kLineOrderIncreasingY = 0u;
inline constexpr uint8_t kLineOrderDecreasingY = 1u;
inline constexpr uint32_t kMaxDimension = 8192u;
inline constexpr size_t kMaxFileBytes = 1024ull * 1024ull * 1024ull; // 1 GiB

struct Channel {
  std::string name;
  std::vector<float> pixels;
  bool linear = true;
};

struct Image {
  uint32_t width = 0;
  uint32_t height = 0;
  std::vector<Channel> channels;

  size_t pixel_count() const { return size_t(width) * size_t(height); }

  static bool name_less(const std::string &a, const std::string &b) {
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
      const auto ua = static_cast<unsigned char>(a[i]);
      const auto ub = static_cast<unsigned char>(b[i]);
      if (ua != ub)
        return ua < ub;
    }
    return a.size() < b.size();
  }

  void sort_channels() {
    std::sort(channels.begin(), channels.end(),
              [](const Channel &a, const Channel &b) { return name_less(a.name, b.name); });
  }

  void add_channel(std::string name, std::vector<float> data, bool linear = true) {
    if (name.empty() || name.size() > 255 || name.find('\0') != std::string::npos)
      throw std::invalid_argument("invalid EXR channel name");
    if (data.size() != pixel_count())
      throw std::invalid_argument("EXR channel size does not match image dimensions");
    if (find_channel(name) != nullptr)
      throw std::invalid_argument("duplicate EXR channel name: " + name);
    channels.push_back(Channel{std::move(name), std::move(data), linear});
  }

  const Channel *find_channel(std::string_view name) const {
    for (const auto &ch : channels) {
      if (ch.name == name)
        return &ch;
    }
    return nullptr;
  }

  Channel *find_channel(std::string_view name) {
    for (auto &ch : channels) {
      if (ch.name == name)
        return &ch;
    }
    return nullptr;
  }

  bool has_channel(std::string_view name) const { return find_channel(name) != nullptr; }

  bool validate() const {
    if (width < 1 || height < 1 || width > kMaxDimension || height > kMaxDimension)
      return false;
    if (channels.empty())
      return false;
    const size_t n = pixel_count();
    std::unordered_set<std::string> seen;
    seen.reserve(channels.size());
    for (const auto &ch : channels) {
      if (ch.name.empty() || ch.name.size() > 255 || ch.name.find('\0') != std::string::npos)
        return false;
      if (!seen.insert(ch.name).second)
        return false;
      if (ch.pixels.size() != n)
        return false;
      for (float v : ch.pixels) {
        if (!std::isfinite(v))
          return false;
      }
    }
    return true;
  }
};

namespace detail {

inline void append_u8(std::vector<uint8_t> &buf, uint8_t v) { buf.push_back(v); }

inline void append_u32(std::vector<uint8_t> &buf, uint32_t v) {
  for (int i = 0; i < 4; ++i)
    buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

inline void append_i32(std::vector<uint8_t> &buf, int32_t v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  append_u32(buf, u);
}

inline void append_u64(std::vector<uint8_t> &buf, uint64_t v) {
  for (int i = 0; i < 8; ++i)
    buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

inline void append_f32(std::vector<uint8_t> &buf, float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  append_u32(buf, u);
}

inline void append_cstr(std::vector<uint8_t> &buf, std::string_view s) {
  buf.insert(buf.end(), s.begin(), s.end());
  buf.push_back(0);
}

inline void write_attr(std::vector<uint8_t> &buf, std::string_view name, std::string_view type,
                       const std::vector<uint8_t> &value) {
  append_cstr(buf, name);
  append_cstr(buf, type);
  if (value.size() > std::numeric_limits<uint32_t>::max())
    throw std::overflow_error("EXR attribute exceeds uint32 size");
  append_u32(buf, static_cast<uint32_t>(value.size()));
  buf.insert(buf.end(), value.begin(), value.end());
}

inline void patch_u64(std::vector<uint8_t> &buf, size_t offset, uint64_t v) {
  for (int i = 0; i < 8; ++i)
    buf[offset + size_t(i)] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}

struct Reader {
  const uint8_t *data = nullptr;
  size_t size = 0;
  size_t pos = 0;

  void require(size_t count) const {
    if (count > size || pos > size - count)
      throw std::runtime_error("unexpected end of EXR data");
  }

  uint8_t u8() {
    require(1);
    return data[pos++];
  }

  uint32_t u32() {
    require(4);
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i)
      v |= static_cast<uint32_t>(data[pos++]) << (8 * i);
    return v;
  }

  int32_t i32() {
    uint32_t u = u32();
    int32_t v = 0;
    std::memcpy(&v, &u, sizeof(v));
    return v;
  }

  uint64_t u64() {
    require(8);
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i)
      v |= static_cast<uint64_t>(data[pos++]) << (8 * i);
    return v;
  }

  float f32() {
    uint32_t u = u32();
    float v = 0.f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
  }

  std::string cstr(size_t max_len = 255) {
    size_t start = pos;
    while (pos < size && data[pos] != 0) {
      if (pos - start >= max_len)
        throw std::runtime_error("EXR string exceeds maximum length");
      ++pos;
    }
    if (pos >= size)
      throw std::runtime_error("unterminated EXR string");
    std::string out(reinterpret_cast<const char *>(data + start), pos - start);
    ++pos; // consume null terminator
    return out;
  }
};

struct ChannelSpec {
  std::string name;
  uint32_t pixel_type = 0;
  bool linear = true;
};

} // namespace detail

// Encode an OpenEXR 2.0 uncompressed scanline image with float32 channels sorted alphabetically.
inline std::vector<uint8_t> encode_exr(const Image &input) {
  if (!input.validate())
    throw std::invalid_argument("invalid EXR image (dimensions, channels, or non-finite values)");

  std::vector<const Channel *> sorted;
  sorted.reserve(input.channels.size());
  bool need_long_names = false;
  for (const auto &ch : input.channels) {
    sorted.push_back(&ch);
    if (ch.name.size() > 31)
      need_long_names = true;
  }
  std::sort(sorted.begin(), sorted.end(),
            [](const Channel *a, const Channel *b) { return Image::name_less(a->name, b->name); });

  const uint64_t row_bytes64 =
      uint64_t(input.width) * uint64_t(sorted.size()) * uint64_t(sizeof(float));
  if (row_bytes64 > uint64_t(std::numeric_limits<int32_t>::max()))
    throw std::overflow_error("EXR scanline byte size exceeds int32 limit");
  const int32_t row_bytes = static_cast<int32_t>(row_bytes64);

  const uint64_t total_pixel_bytes = row_bytes64 * uint64_t(input.height);
  if (total_pixel_bytes > kMaxFileBytes)
    throw std::overflow_error("EXR image exceeds maximum supported byte size");

  std::vector<uint8_t> out;
  out.reserve(size_t(total_pixel_bytes) + 4096u + size_t(input.height) * 8u);

  detail::append_u32(out, kMagic);
  detail::append_u32(out, kVersion | (need_long_names ? kFlagLongNames : 0u));

  // channels (chlist)
  {
    std::vector<uint8_t> chlist;
    for (const Channel *ch : sorted) {
      detail::append_cstr(chlist, ch->name);
      detail::append_u32(chlist, kPixelTypeFloat);
      detail::append_u8(chlist, ch->linear ? 1u : 0u);
      detail::append_u8(chlist, 0u);
      detail::append_u8(chlist, 0u);
      detail::append_u8(chlist, 0u);
      detail::append_i32(chlist, 1); // xSampling
      detail::append_i32(chlist, 1); // ySampling
    }
    detail::append_u8(chlist, 0u);
    detail::write_attr(out, "channels", "chlist", chlist);
  }

  // compression
  detail::write_attr(out, "compression", "compression", {kCompressionNone});

  // dataWindow & displayWindow
  {
    std::vector<uint8_t> box;
    detail::append_i32(box, 0);
    detail::append_i32(box, 0);
    detail::append_i32(box, static_cast<int32_t>(input.width - 1));
    detail::append_i32(box, static_cast<int32_t>(input.height - 1));
    detail::write_attr(out, "dataWindow", "box2i", box);
    detail::write_attr(out, "displayWindow", "box2i", box);
  }

  // lineOrder
  detail::write_attr(out, "lineOrder", "lineOrder", {kLineOrderIncreasingY});

  // pixelAspectRatio
  {
    std::vector<uint8_t> par;
    detail::append_f32(par, 1.f);
    detail::write_attr(out, "pixelAspectRatio", "float", par);
  }

  // screenWindowCenter
  {
    std::vector<uint8_t> center;
    detail::append_f32(center, 0.f);
    detail::append_f32(center, 0.f);
    detail::write_attr(out, "screenWindowCenter", "v2f", center);
  }

  // screenWindowWidth
  {
    std::vector<uint8_t> sww;
    detail::append_f32(sww, 1.f);
    detail::write_attr(out, "screenWindowWidth", "float", sww);
  }

  // End of header
  detail::append_u8(out, 0u);

  // Reserve scanline offset table
  const size_t table_offset = out.size();
  for (uint32_t y = 0; y < input.height; ++y)
    detail::append_u64(out, 0u);

  // Write scanline chunks (channel-planar float32 in alphabetical channel order)
  for (uint32_t y = 0; y < input.height; ++y) {
    detail::patch_u64(out, table_offset + size_t(y) * 8u, static_cast<uint64_t>(out.size()));
    detail::append_i32(out, static_cast<int32_t>(y));
    detail::append_i32(out, row_bytes);
    const size_t row_start = size_t(y) * size_t(input.width);
    for (const Channel *ch : sorted) {
      for (uint32_t x = 0; x < input.width; ++x)
        detail::append_f32(out, ch->pixels[row_start + x]);
    }
  }

  return out;
}

// Decode an OpenEXR 2.0 uncompressed float32 scanline image.
inline Image decode_exr(const uint8_t *data, size_t size) {
  if (!data || size < 16 || size > kMaxFileBytes)
    throw std::runtime_error("invalid EXR buffer size");

  detail::Reader r{data, size, 0};
  const uint32_t magic = r.u32();
  if (magic != kMagic)
    throw std::runtime_error("invalid EXR magic number");

  const uint32_t version_field = r.u32();
  const uint32_t version = version_field & 0xFFu;
  const uint32_t flags = version_field & ~0xFFu;
  if (version != kVersion)
    throw std::runtime_error("unsupported EXR version");
  if ((flags & (kFlagTiled | kFlagNonImage | kFlagMultiPart)) != 0u)
    throw std::runtime_error("unsupported EXR format flags (tiled/deep/multipart)");
  const uint32_t max_name_len = (flags & kFlagLongNames) ? 255u : 31u;

  bool has_channels = false;
  bool has_compression = false;
  bool has_data_window = false;
  uint8_t compression = 255u;
  int32_t x0 = 0, y0 = 0, x1 = -1, y1 = -1;
  uint8_t line_order = kLineOrderIncreasingY;
  std::vector<detail::ChannelSpec> specs;
  std::unordered_set<std::string> seen_attrs;

  while (true) {
    r.require(1);
    if (r.data[r.pos] == 0) {
      ++r.pos;
      break;
    }
    const std::string attr_name = r.cstr(max_name_len);
    const std::string attr_type = r.cstr(max_name_len);
    const uint32_t attr_size = r.u32();
    r.require(attr_size);
    if (!seen_attrs.insert(attr_name).second)
      throw std::runtime_error("duplicate EXR header attribute: " + attr_name);

    const size_t val_start = r.pos;
    detail::Reader ar{r.data + val_start, attr_size, 0};

    if (attr_name == "channels") {
      if (attr_type != "chlist")
        throw std::runtime_error("EXR channels attribute must have type chlist");
      std::unordered_set<std::string> seen_ch;
      while (true) {
        ar.require(1);
        if (ar.data[ar.pos] == 0) {
          ++ar.pos;
          break;
        }
        std::string ch_name = ar.cstr(max_name_len);
        if (ch_name.empty())
          throw std::runtime_error("empty EXR channel name");
        if (!seen_ch.insert(ch_name).second)
          throw std::runtime_error("duplicate EXR channel: " + ch_name);
        uint32_t ptype = ar.u32();
        if (ptype != kPixelTypeFloat)
          throw std::runtime_error("unsupported EXR pixel type (only FLOAT32 supported)");
        bool is_linear = ar.u8() != 0;
        ar.u8();
        ar.u8();
        ar.u8();
        int32_t xs = ar.i32();
        int32_t ys = ar.i32();
        if (xs != 1 || ys != 1)
          throw std::runtime_error("unsupported EXR channel subsampling");
        specs.push_back(detail::ChannelSpec{std::move(ch_name), ptype, is_linear});
      }
      if (ar.pos != attr_size)
        throw std::runtime_error("trailing bytes in EXR chlist");
      has_channels = true;
    } else if (attr_name == "compression") {
      if (attr_size != 1)
        throw std::runtime_error("invalid EXR compression attribute size");
      compression = ar.u8();
      has_compression = true;
    } else if (attr_name == "dataWindow") {
      if (attr_type != "box2i" || attr_size != 16)
        throw std::runtime_error("invalid EXR dataWindow attribute");
      x0 = ar.i32();
      y0 = ar.i32();
      x1 = ar.i32();
      y1 = ar.i32();
      has_data_window = true;
    } else if (attr_name == "lineOrder") {
      if (attr_size != 1)
        throw std::runtime_error("invalid EXR lineOrder attribute size");
      line_order = ar.u8();
    }

    r.pos = val_start + attr_size;
  }

  if (!has_channels || specs.empty())
    throw std::runtime_error("EXR missing channels attribute");
  if (!has_compression || compression != kCompressionNone)
    throw std::runtime_error("EXR only supports uncompressed scanline files");
  if (!has_data_window)
    throw std::runtime_error("EXR missing dataWindow attribute");
  if (line_order != kLineOrderIncreasingY && line_order != kLineOrderDecreasingY)
    throw std::runtime_error("unsupported EXR lineOrder");
  if (x1 < x0 || y1 < y0)
    throw std::runtime_error("invalid EXR dataWindow bounds");

  const int64_t w64 = int64_t(x1) - int64_t(x0) + 1;
  const int64_t h64 = int64_t(y1) - int64_t(y0) + 1;
  if (w64 < 1 || h64 < 1 || w64 > int64_t(kMaxDimension) || h64 > int64_t(kMaxDimension))
    throw std::runtime_error("EXR dimensions outside supported range");

  const uint32_t width = static_cast<uint32_t>(w64);
  const uint32_t height = static_cast<uint32_t>(h64);
  const uint64_t expected_row_bytes64 =
      uint64_t(width) * uint64_t(specs.size()) * uint64_t(sizeof(float));
  if (expected_row_bytes64 > uint64_t(std::numeric_limits<int32_t>::max()))
    throw std::runtime_error("EXR scanline too large");
  const int32_t expected_row_bytes = static_cast<int32_t>(expected_row_bytes64);

  std::vector<uint64_t> offsets(height);
  for (uint32_t i = 0; i < height; ++i)
    offsets[i] = r.u64();

  Image img;
  img.width = width;
  img.height = height;
  img.channels.reserve(specs.size());
  const size_t n = img.pixel_count();
  for (const auto &spec : specs)
    img.channels.push_back(Channel{spec.name, std::vector<float>(n, 0.f), spec.linear});

  std::vector<uint8_t> seen_rows(height, 0);
  for (uint32_t i = 0; i < height; ++i) {
    const uint64_t off64 = offsets[i];
    if (off64 > size || size_t(off64) < r.pos)
      throw std::runtime_error("EXR scanline offset out of bounds");
    detail::Reader sr{data, size, static_cast<size_t>(off64)};
    const int32_t y = sr.i32();
    const int32_t byte_count = sr.i32();
    if (byte_count != expected_row_bytes)
      throw std::runtime_error("EXR scanline byte count mismatch");
    if (y < y0 || y > y1)
      throw std::runtime_error("EXR scanline y coordinate out of dataWindow");
    const uint32_t row = static_cast<uint32_t>(int64_t(y) - int64_t(y0));
    if (seen_rows[row])
      throw std::runtime_error("duplicate EXR scanline");
    seen_rows[row] = 1;

    sr.require(static_cast<size_t>(expected_row_bytes));
    const size_t row_start = size_t(row) * size_t(width);
    for (auto &ch : img.channels) {
      for (uint32_t x = 0; x < width; ++x)
        ch.pixels[row_start + x] = sr.f32();
    }
  }

  return img;
}

inline void write_exr(const std::string &path, const Image &image) {
  const std::vector<uint8_t> bytes = encode_exr(image);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out)
    throw std::runtime_error("cannot open EXR for writing: " + path);
  out.write(reinterpret_cast<const char *>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
  out.close();
  if (!out)
    throw std::runtime_error("failed writing EXR: " + path);
}

inline Image read_exr(const std::string &path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in)
    throw std::runtime_error("cannot open EXR for reading: " + path);
  const std::streampos end_pos = in.tellg();
  if (end_pos < 0 || static_cast<uint64_t>(end_pos) > kMaxFileBytes)
    throw std::runtime_error("invalid EXR file size: " + path);
  std::vector<uint8_t> bytes(static_cast<size_t>(end_pos));
  in.seekg(0, std::ios::beg);
  if (!bytes.empty())
    in.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  if (!in)
    throw std::runtime_error("failed reading EXR: " + path);
  return decode_exr(bytes.data(), bytes.size());
}

// Convert a prisma::aov::Film into a multi-channel linear float32 EXR image.
// Beauty (R, G, B) stays linear without tone-mapping or clamping.
inline Image pack_film(const aov::Film &film, aov::AovMask mask = aov::kAllAovMask,
                       bool apply_exposure = false) {
  const uint32_t w = film.width();
  const uint32_t h = film.height();
  const size_t n = film.pixel_count();
  const aov::AovMask active = film.config().aovs & mask;

  Image img;
  img.width = w;
  img.height = h;

  if (aov::hasAov(active, aov::Aov::Beauty)) {
    const auto beauty = film.resolve_beauty(apply_exposure);
    std::vector<float> r(n), g(n), b(n);
    for (size_t i = 0; i < n; ++i) {
      r[i] = beauty[i].x;
      g[i] = beauty[i].y;
      b[i] = beauty[i].z;
    }
    img.add_channel("B", std::move(b), true);
    img.add_channel("G", std::move(g), true);
    img.add_channel("R", std::move(r), true);
  }

  if (aov::hasAov(active, aov::Aov::Albedo)) {
    std::vector<float> r(n), g(n), b(n);
    for (size_t i = 0; i < n; ++i) {
      const V c = film.albedo(i);
      r[i] = c.x;
      g[i] = c.y;
      b[i] = c.z;
    }
    img.add_channel("albedo.B", std::move(b), true);
    img.add_channel("albedo.G", std::move(g), true);
    img.add_channel("albedo.R", std::move(r), true);
  }

  if (aov::hasAov(active, aov::Aov::ShadingNormal)) {
    std::vector<float> nx(n), ny(n), nz(n);
    for (size_t i = 0; i < n; ++i) {
      const V v = film.shading_normal(i);
      nx[i] = v.x;
      ny[i] = v.y;
      nz[i] = v.z;
    }
    img.add_channel("normal.X", std::move(nx), true);
    img.add_channel("normal.Y", std::move(ny), true);
    img.add_channel("normal.Z", std::move(nz), true);
  }

  if (aov::hasAov(active, aov::Aov::GeoNormal)) {
    std::vector<float> nx(n), ny(n), nz(n);
    for (size_t i = 0; i < n; ++i) {
      const V v = film.geo_normal(i);
      nx[i] = v.x;
      ny[i] = v.y;
      nz[i] = v.z;
    }
    img.add_channel("geo_normal.X", std::move(nx), true);
    img.add_channel("geo_normal.Y", std::move(ny), true);
    img.add_channel("geo_normal.Z", std::move(nz), true);
  }

  if (aov::hasAov(active, aov::Aov::Depth)) {
    std::vector<float> d(n);
    for (size_t i = 0; i < n; ++i)
      d[i] = film.depth(i);
    img.add_channel("depth.Z", std::move(d), true);
  }

  if (aov::hasAov(active, aov::Aov::MotionVector)) {
    std::vector<float> mx(n), my(n);
    for (size_t i = 0; i < n; ++i) {
      const auto mv = film.motion_vector(i);
      mx[i] = mv.x;
      my[i] = mv.y;
    }
    img.add_channel("motion.X", std::move(mx), true);
    img.add_channel("motion.Y", std::move(my), true);
  }

  if (aov::hasAov(active, aov::Aov::InstanceId)) {
    // Float32 represents integer IDs exactly up to 2^24 (16,777,216).
    std::vector<float> ids(n);
    for (size_t i = 0; i < n; ++i)
      ids[i] = static_cast<float>(film.instance_id(i));
    img.add_channel("instance_id.I", std::move(ids), true);
  }

  if (aov::hasAov(active, aov::Aov::SampleCount)) {
    std::vector<float> sc(n);
    for (size_t i = 0; i < n; ++i)
      sc[i] = static_cast<float>(film.sample_count(i));
    img.add_channel("samples.N", std::move(sc), true);
  }

  if (aov::hasAov(active, aov::Aov::Variance)) {
    std::vector<float> var(n);
    for (size_t i = 0; i < n; ++i)
      var[i] = film.variance(i);
    img.add_channel("variance.V", std::move(var), true);
  }

  img.sort_channels();
  return img;
}

inline void write_film_exr(const std::string &path, const aov::Film &film,
                           aov::AovMask mask = aov::kAllAovMask, bool apply_exposure = false) {
  write_exr(path, pack_film(film, mask, apply_exposure));
}

} // namespace prisma::exr
