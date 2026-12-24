#pragma once
#include "math.hpp"
#include <bit>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace prisma::photo {
inline float luma(V v) { return dot(v, {.2126f, .7152f, .0722f}); }

// Linear lat-long panorama. The CDF is over exact pixel solid angles, so
// neither pole attracts a disproportionate share of the shadow rays.
class Panorama {
  int width = 0, height = 0;
  std::vector<V> pixels;
  std::vector<double> cdf;
  static constexpr int buckets = 16384;
  std::vector<int> first;
  std::vector<double> boundaries;
  std::vector<float> density;
  float rotation = 0;
  static int byte(std::istream &in) {
    int b = in.get();
    if (b < 0)
      throw std::runtime_error("truncated HDR");
    return b;
  }
  static std::string line(std::istream &in) {
    char buf[1024];
    if (!in.getline(buf, sizeof(buf)))
      throw std::runtime_error("invalid HDR header");
    std::string s(buf);
    if (!s.empty() && s.back() == '\r')
      s.pop_back();
    return s;
  }
  double latitude(int y) const { return boundaries[y]; }

public:
  float mean = 0;
  Panorama() = default;
  explicit Panorama(std::istream &in, float angle = 0) : rotation(angle) {
    auto magic = line(in);
    if (magic != "#?RADIANCE" && magic != "#?RGBE")
      throw std::runtime_error("not a Radiance HDR");
    bool format = false;
    for (int i = 0; i < 128; i++) {
      auto s = line(in);
      if (s.empty())
        break;
      if (s == "FORMAT=32-bit_rle_rgbe")
        format = true;
    }
    std::istringstream shape(line(in));
    std::string a, b;
    if (!format || !(shape >> a >> height >> b >> width) || a != "-Y" || b != "+X" || width < 8 ||
        width > 32767 || height < 1 || height > 32767)
      throw std::runtime_error("expected -Y +X RGBE of 8 to 32767 pixels");
    std::vector<unsigned char> row(4 * width);
    pixels.reserve(size_t(width) * height);
    for (int y = 0; y < height; y++) {
      int head[4];
      for (int &b : head)
        b = byte(in);
      const bool packed =
          head[0] == 2 && head[1] == 2 && head[2] == width / 256 && head[3] == width % 256;
      for (int x = 0; !packed && x < width; ++x) // an uncompressed row
        for (int k = 0; k < 4; ++k)
          row[k * width + x] = static_cast<unsigned char>(x ? byte(in) : head[k]);
      for (int k = 0; packed && k < 4; k++) {
        int i = k * width, end = i + width;
        while (i < end) {
          int code = byte(in), count = code > 128 ? code - 128 : code;
          if (!count || count > end - i)
            throw std::runtime_error("bad HDR run");
          int value = code > 128 ? byte(in) : 0;
          for (int j = 0; j < count; j++)
            row[i++] = code > 128 ? value : byte(in);
        }
      }
      for (int x = 0; x < width; x++) {
        int exponent = row[3 * width + x];
        V rgb = row[3 * width + x] ? V(row[x], row[width + x], row[2 * width + x]) *
                                         std::ldexp(1.f, exponent - 136)
                                   : V();
        if (max(rgb.x, max(rgb.y, rgb.z)) > 1e10f)
          throw std::runtime_error("HDR value out of range");
        pixels.push_back(rgb);
      }
    }
    prepare();
  }
  // The same light from computed texels: rows from +Y down, linear RGB.
  Panorama(int w, int h, std::vector<V> texels, float angle)
      : width(w), height(h), pixels(std::move(texels)), rotation(angle) {
    if (w < 8 || h < 1 || pixels.size() != size_t(w) * h)
      throw std::invalid_argument("invalid panorama size");
    prepare();
  }

private:
  void prepare() {
    double total = 0;
    const size_t size = size_t(width) * height;
    cdf.reserve(size);
    density.reserve(size);
    for (int y = 0; y <= height; ++y)
      boundaries.push_back(std::cos(3.141592653589793 * y / height));
    for (int y = 0; y < height; y++) {
      double omega = (latitude(y) - latitude(y + 1)) * tau / width;
      for (int x = 0; x < width; x++) {
        density.push_back(luma(pixels[size_t(y) * width + x]));
        total += omega * density.back();
        cdf.push_back(total);
      }
    }
    if (!(total > 0))
      throw std::runtime_error("empty HDR illumination");
    // Bracket the inverse CDF, not an approximation to it. A power-of-two
    // bucket count gives exact boundaries for the normalized float sample.
    first.reserve(buckets + 1);
    auto it = cdf.begin();
    for (int j = 0; j <= buckets; ++j) {
      double upper = (double(j) / buckets) * total;
      while (it != cdf.end() && *it <= upper)
        ++it;
      first.push_back(int(it - cdf.begin()));
    }
    mean = float(total / (2 * tau));
    for (float &p : density)
      p = float(p / total);
  }

public:
  V sample(float u, float v, float w, float &pdf) const {
    if (cdf.empty())
      throw std::logic_error("no panorama");
    // Keep the upper endpoint in the final nonempty interval, even if
    // trailing texels are black. u01() already returns a half-open sample.
    float q = min(sat(u), 0x1.fffffep-1f);
    int k = min(int(q * buckets), buckets - 1);
    int i = int(std::upper_bound(cdf.begin() + first[k], cdf.begin() + first[k + 1],
                                 double(q) * cdf.back()) -
                cdf.begin());
    int y = i / width;
    float phi = ((i % width + v) / width - .5f) * tau + rotation;
    float c = float(mix(latitude(y), latitude(y + 1), w)), s = sqrtf(max(0.f, 1 - c * c));
    pdf = density[i];
    return {s * sinf(phi), c, s * cosf(phi)};
  }
  // Rows by one coordinate and columns by the other. A stratified pair stays
  // stratified over the sphere, unlike one coordinate over the flattened CDF.
  V sample(float u, float v, float &pdf) const {
    if (cdf.empty())
      throw std::logic_error("no panorama");
    const double q = double(min(sat(u), 0x1.fffffep-1f)) * cdf.back();
    int lo = 0, hi = height - 1;
    while (lo < hi) {
      int middle = (lo + hi) / 2;
      if (cdf[size_t(middle + 1) * width - 1] > q)
        hi = middle;
      else
        lo = middle + 1;
    }
    const auto begin = cdf.begin() + ptrdiff_t(lo) * width;
    const double before = lo ? *(begin - 1) : 0, row = *(begin + width - 1) - before;
    const double p = before + double(min(sat(v), 0x1.fffffep-1f)) * row;
    int x = min(int(std::upper_bound(begin, begin + width, p) - begin), width - 1);
    const double left = x ? *(begin + x - 1) : before, cell = *(begin + x) - left;
    float phi = ((x + (cell > 0 ? float((p - left) / cell) : .5f)) / width - .5f) * tau + rotation;
    float c = float(mix(latitude(lo), latitude(lo + 1), row > 0 ? float((q - before) / row) : .5f));
    float s = sqrtf(max(0.f, 1 - c * c));
    pdf = density[size_t(lo) * width + x];
    return {s * sinf(phi), c, s * cosf(phi)};
  }
  // Little-endian words for a GPU: size, rotation, row boundaries, the CDF and
  // RGB + density texels. Uniform samples are multiples of 2^-24, so a CDF
  // rounded up to that grid selects exactly the texel the double CDF does.
  template <class Put> void pack(Put put) const {
    auto real = [&](float f) { put(std::bit_cast<uint32_t>(f)); };
    put(uint32_t(width));
    put(uint32_t(height));
    real(rotation);
    put(0u);
    for (double b : boundaries)
      real(float(b));
    for (double c : cdf)
      put(uint32_t(std::ceil(c / cdf.back() * 0x1p24)));
    for (size_t i = 0; i < pixels.size(); ++i) {
      for (int k = 0; k < 3; ++k)
        real(pixels[i][k]);
      real(density[i]);
    }
  }
  V lookup(V d, float &pdf) const {
    if (!width) {
      pdf = 0;
      return {};
    }
    float x = fract((atan2f(d.x, d.z) - rotation) / tau + .5f) * width;
    float y = acosf(std::clamp(d.y, -1.f, 1.f)) * height / pi;
    pdf = density[min(int(y), height - 1) * width + min(int(x), width - 1)];
    x -= .5f;
    y -= .5f;
    int i = (int(floorf(x)) + width) % width, j = (i + 1) % width;
    auto at = [&](int row) {
      int k = std::clamp(row, 0, height - 1) * width;
      return mix(pixels[k + i], pixels[k + j], fract(x));
    };
    int r = int(floorf(y));
    return mix(at(r), at(r + 1), fract(y));
  }
};
} // namespace prisma::photo
