#pragma once
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace prisma {
using std::abs;
using std::max;
using std::min;
constexpr float pi = 3.14159265359f, tau = 2 * pi, eps = 0.00007f;
inline float rad(float degrees) { return degrees * (pi / 180); }
inline float sq(float x) { return x * x; }
inline float sat(float x) { return std::clamp(x, 0.f, 1.f); }
inline float fract(float x) { return x - floorf(x); }
inline float range(float a, float b, float x) { return sat((x - a) / (b - a)); }
inline float ease(float a, float b, float x) {
  float u = range(a, b, x);
  return u * u * (3 - 2 * u);
}
inline float smooth(float a, float b, float x) {
  float u = range(a, b, x);
  return u * u * u * (10 + u * (6 * u - 15));
}
inline float bell(float x) { return expf(-x * x); }
inline float p5(float x) { return sq(sq(x)) * x; }

struct V {
  float x, y, z;
  constexpr V(float a = 0) : x(a), y(a), z(a) {}
  constexpr V(float a, float b, float c) : x(a), y(b), z(c) {}
  float operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
  V operator-() const { return {-x, -y, -z}; }
  V &operator+=(V b) {
    x += b.x;
    y += b.y;
    z += b.z;
    return *this;
  }
  V &operator*=(float b) {
    x *= b;
    y *= b;
    z *= b;
    return *this;
  }
};
inline V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V operator*(V a, V b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
inline V operator*(V a, float b) { return {a.x * b, a.y * b, a.z * b}; }
inline V operator*(float b, V a) { return a * b; }
inline V operator/(V a, float b) { return a * (1 / b); }
inline V operator/(V a, V b) { return {a.x / b.x, a.y / b.y, a.z / b.z}; }
inline V vmin(V a, V b) { return {min(a.x, b.x), min(a.y, b.y), min(a.z, b.z)}; }
inline V vmax(V a, V b) { return {max(a.x, b.x), max(a.y, b.y), max(a.z, b.z)}; }
inline V vexp(V a) { return {expf(a.x), expf(a.y), expf(a.z)}; }
inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V cross(V a, V b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(V a) { return sqrtf(dot(a, a)); }
inline V unit(V a) { return a / max(length(a), 1.e-15f); }
inline V reflect(V d, V n) { return d - n * (2 * dot(n, d)); }
inline V refract(V d, V n, float eta) {
  float c = -dot(d, n), k = 1 - eta * eta * (1 - c * c);
  return k <= 0 ? V{} : d * eta + n * (eta * c - sqrtf(k));
}
template <class T> T mix(T a, T b, float t) { return a + (b - a) * t; }
inline V perp(V a) { return unit(abs(a.z) < .95f ? V{-a.y, a.x, 0} : V{0, -a.z, a.y}); }
inline V turn(V p, float a) {
  float c = cosf(a), s = sinf(a);
  return {c * p.x + s * p.z, p.y, c * p.z - s * p.x};
}
struct Basis {
  V x{1, 0, 0}, y{0, 1, 0}, z{0, 0, 1};
  V operator()(V p) const { return x * p.x + y * p.y + z * p.z; }
  static Basis euler(float ax, float ay, float az) {
    auto rot = [&](V p) {
      p = turn({p.x, p.y * cosf(ax) - p.z * sinf(ax), p.y * sinf(ax) + p.z * cosf(ax)}, ay);
      return V{p.x * cosf(az) - p.y * sinf(az), p.x * sinf(az) + p.y * cosf(az), p.z};
    };
    return {rot({1, 0, 0}), rot({0, 1, 0}), rot({0, 0, 1})};
  }
};
struct Ray {
  V o, d;
  V at(float t) const { return o + d * t; }
};

// Separate hash domains for procedural surfaces, lens sampling and scene assembly.
inline uint32_t hash32(uint32_t h) {
  h ^= h >> 16;
  h *= 0x7feb352du;
  h ^= h >> 15;
  h *= 0x846ca68bu;
  return h ^ (h >> 16);
}
inline float u01(uint32_t h) { return float(h >> 8) * (1.f / 16777216.f); }
struct Stream {
  uint32_t state;
  float next() { return u01(hash32(state += 0x9e3779b9u)); }
  float between(float a, float b) { return mix(a, b, next()); }
  V rnd() { return {next(), next(), next()}; }
};
inline uint32_t grid(int x, int y, int z) {
  return uint32_t(x) * 73856093u + uint32_t(y) * 19349663u + uint32_t(z) * 83492791u;
}
// Cubic lattice noise. Its analytic derivative supplies stable micro-normals
// without extra ray queries or frame-dependent random textures.
struct Field {
  float value;
  V grad;
};
inline Field field(V p) {
  int x = int(floorf(p.x)), y = int(floorf(p.y)), z = int(floorf(p.z));
  V d = p - V(x, y, z), t = d * d * (V(3) - d * 2), slope = d * (V(1) - d) * 6;
#if defined(__AVX2__)
  // Evaluate eight lattice hashes modulo 2^32 in parallel, not the interpolation.
  __m256i hashes = _mm256_add_epi32(
      _mm256_set1_epi32(int(grid(x, y, z))),
      _mm256_setr_epi32(0, 73856093, 19349663, 73856093 + 19349663, 83492791, 83492791 + 73856093,
                        83492791 + 19349663, 83492791 + 73856093 + 19349663));
  hashes = _mm256_xor_si256(hashes, _mm256_srli_epi32(hashes, 16));
  hashes = _mm256_mullo_epi32(hashes, _mm256_set1_epi32(0x7feb352d));
  hashes = _mm256_xor_si256(hashes, _mm256_srli_epi32(hashes, 15));
  hashes = _mm256_mullo_epi32(hashes, _mm256_set1_epi32(int(0x846ca68bu)));
  hashes = _mm256_xor_si256(hashes, _mm256_srli_epi32(hashes, 16));
  alignas(32) float corners[8];
  _mm256_store_ps(corners,
                  _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(hashes, 8)),
                                              _mm256_set1_ps(0x1p-23f)),
                                _mm256_set1_ps(1.f)));
  auto [a, b, c, e, f, g, h, l] = corners;
#else
  auto corner = [&](int i, int j, int k) { return u01(hash32(grid(x + i, y + j, z + k))) * 2 - 1; };
  float a = corner(0, 0, 0), b = corner(1, 0, 0), c = corner(0, 1, 0), e = corner(1, 1, 0);
  float f = corner(0, 0, 1), g = corner(1, 0, 1), h = corner(0, 1, 1), l = corner(1, 1, 1);
#endif
  float A = mix(a, b, t.x), B = mix(c, e, t.x), C = mix(f, g, t.x), D = mix(h, l, t.x);
  float base = mix(A, B, t.y), top = mix(C, D, t.y);
  return {mix(base, top, t.z), slope * V(mix(mix(b - a, e - c, t.y), mix(g - f, l - h, t.y), t.z),
                                         mix(B - A, D - C, t.z), top - base)};
}
inline float noise(V p) { return field(p).value; }

// Screen-space blue noise: one Owen-scrambled Sobol sequence walks the image in
// Morton order (Ahmed and Wonka 2020, with the hash-based scrambling of Laine
// and Karras 2011 in Vegdahl's 2021 form). Neighbouring pixels then receive
// complementary samples, so the remaining error is high frequency and a
// denoiser or the eye removes it more easily.
namespace blue {
inline uint32_t reverse(uint32_t x) {
  x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
  x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
  x = ((x >> 4) & 0x0f0f0f0fu) | ((x & 0x0f0f0f0fu) << 4);
  x = ((x >> 8) & 0x00ff00ffu) | ((x & 0x00ff00ffu) << 8);
  return (x >> 16) | (x << 16);
}
// Owen scrambling of a bit-reversed value.
inline uint32_t scramble(uint32_t x, uint32_t seed) {
  x ^= x * 0x3d20adeau;
  x += seed;
  x *= (seed >> 16) | 1;
  x ^= x * 0x05526c56u;
  x ^= x * 0x53a22864u;
  return x;
}
// Second Sobol dimension, bit reversed: the Pascal matrix modulo two.
inline uint32_t pascal(uint32_t x) {
  x ^= (x >> 1) & 0x55555555u;
  x ^= (x >> 2) & 0x33333333u;
  x ^= (x >> 4) & 0x0f0f0f0fu;
  x ^= (x >> 8) & 0x00ff00ffu;
  x ^= (x >> 16) & 0x0000ffffu;
  return x;
}
inline uint32_t spread(uint32_t x) {
  x = (x | (x << 8)) & 0x00ff00ffu;
  x = (x | (x << 4)) & 0x0f0f0f0fu;
  x = (x | (x << 2)) & 0x33333333u;
  return (x | (x << 1)) & 0x55555555u;
}
// Coordinate `axis` (0 or 1) of independent two-dimensional pattern `pair`.
inline float sample(uint32_t order, uint32_t pair, int axis, uint32_t seed = 0) {
  const uint32_t key = hash32(0x9e3779b9u * (pair + 1) + seed);
  const uint32_t i = reverse(scramble(reverse(order), key));
  return u01(reverse(axis ? scramble(pascal(i), hash32(key ^ 0x5bd1e995u))
                          : scramble(i, hash32(key ^ 0x1b873593u))));
}
} // namespace blue

// Scrambled shifts preserve the integration pattern across the timeline.
struct Samples {
  uint32_t pixel;
  int step;
  bool blue = false; // use the image-wide sequence at position `order`
  uint32_t order = 0, seed = 0;
  // Up to 4096 x 4096 pixels of 256 samples fit the 32-bit sequence index.
  Samples ordered(int x, int y, int spp, uint32_t key = 0) const {
    int bits = 0;
    while ((1 << bits) < spp)
      ++bits;
    uint32_t cell = prisma::blue::spread(uint32_t(x)) | (prisma::blue::spread(uint32_t(y)) << 1);
    return {pixel, step, true, (cell << bits) | uint32_t(step), key};
  }
  float at(int i) const {
    if (blue)
      return prisma::blue::sample(order, uint32_t(i / 2), i % 2, seed);
    constexpr float stride[] = {.754877666f, .569840296f, .414213562f, .732050808f,
                                .618033989f, .324717957f, .141592654f, .718281828f,
                                .236067978f, .645751311f, .302775638f, .795831523f,
                                .385164807f, .51763809f,  .669201609f, .271828182f};
    return fract(u01(hash32(pixel + 0x9e3779b9u * i)) + (step + .5f) * stride[i % 16]);
  }
};
} // namespace prisma
