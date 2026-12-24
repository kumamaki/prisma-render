#pragma once
#include "math.hpp"
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__AVX2__) || defined(__SSE2__) || defined(__aarch64__)
#define PRISMA_WIDE 1
// Eight-wide bounding volume hierarchy, collapsed from the binary tree in
// mesh.hpp. One node tests eight boxes and one pack tests eight triangles
// with the same operations, in the same order, as the scalar code: every
// distance and barycentric coordinate keeps its exact bits.
namespace prisma::wide {
// Eight floats: one AVX register, or a pair of SSE2 or NEON registers.
#if defined(__AVX2__)
struct F {
  __m256 v;
  F(__m256 v) : v(v) {}
  F(float f) : v(_mm256_set1_ps(f)) {}
  explicit F(const float *p) : v(_mm256_load_ps(p)) {}
  void store(float *p) const { _mm256_store_ps(p, v); }
};
inline F operator+(F a, F b) { return _mm256_add_ps(a.v, b.v); }
inline F operator-(F a, F b) { return _mm256_sub_ps(a.v, b.v); }
inline F operator*(F a, F b) { return _mm256_mul_ps(a.v, b.v); }
inline F operator/(F a, F b) { return _mm256_div_ps(a.v, b.v); }
inline F operator&(F a, F b) { return _mm256_and_ps(a.v, b.v); }
inline F lower(F a, F b) { return _mm256_min_ps(a.v, b.v); }
inline F upper(F a, F b) { return _mm256_max_ps(a.v, b.v); }
inline F operator<(F a, F b) { return _mm256_cmp_ps(a.v, b.v, _CMP_LT_OQ); }
inline F operator<=(F a, F b) { return _mm256_cmp_ps(a.v, b.v, _CMP_LE_OQ); }
inline F magnitude(F a) { return _mm256_andnot_ps(_mm256_set1_ps(-0.f), a.v); }
inline F selected(const uint32_t *mask, uint32_t want) {
  auto m = _mm256_and_si256(_mm256_load_si256(reinterpret_cast<const __m256i *>(mask)),
                            _mm256_set1_epi32(int(want)));
  // Kind masks use the low bits only, so a signed comparison is enough.
  return _mm256_castsi256_ps(_mm256_cmpgt_epi32(m, _mm256_setzero_si256()));
}
inline unsigned bits(F a) { return unsigned(_mm256_movemask_ps(a.v)); }
#else
#if defined(__SSE2__)
using Half = __m128;
inline Half all(float f) { return _mm_set1_ps(f); }
inline Half load(const float *p) { return _mm_load_ps(p); }
inline void save(float *p, Half a) { _mm_store_ps(p, a); }
inline Half both(Half a, Half b) { return _mm_and_ps(a, b); }
inline Half least(Half a, Half b) { return _mm_min_ps(a, b); }
inline Half most(Half a, Half b) { return _mm_max_ps(a, b); }
inline Half less(Half a, Half b) { return _mm_cmplt_ps(a, b); }
inline Half atMost(Half a, Half b) { return _mm_cmple_ps(a, b); }
inline Half absolute(Half a) { return _mm_andnot_ps(_mm_set1_ps(-0.f), a); }
inline Half any(const uint32_t *mask, uint32_t want) {
  auto m = _mm_and_si128(_mm_load_si128(reinterpret_cast<const __m128i *>(mask)),
                         _mm_set1_epi32(int(want)));
  return _mm_castsi128_ps(_mm_cmpgt_epi32(m, _mm_setzero_si128()));
}
inline unsigned signs(Half a) { return unsigned(_mm_movemask_ps(a)); }
inline Half add(Half a, Half b) { return _mm_add_ps(a, b); }
inline Half sub(Half a, Half b) { return _mm_sub_ps(a, b); }
inline Half mul(Half a, Half b) { return _mm_mul_ps(a, b); }
inline Half div(Half a, Half b) { return _mm_div_ps(a, b); }
#else
using Half = float32x4_t;
inline Half all(float f) { return vdupq_n_f32(f); }
inline Half load(const float *p) { return vld1q_f32(p); }
inline void save(float *p, Half a) { vst1q_f32(p, a); }
inline Half both(Half a, Half b) {
  return vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b)));
}
// Compare and select: FMIN and FMAX treat NaN unlike the scalar and x86 code.
inline Half least(Half a, Half b) { return vbslq_f32(vcltq_f32(a, b), a, b); }
inline Half most(Half a, Half b) { return vbslq_f32(vcgtq_f32(a, b), a, b); }
inline Half less(Half a, Half b) { return vreinterpretq_f32_u32(vcltq_f32(a, b)); }
inline Half atMost(Half a, Half b) { return vreinterpretq_f32_u32(vcleq_f32(a, b)); }
inline Half absolute(Half a) { return vabsq_f32(a); }
inline Half any(const uint32_t *mask, uint32_t want) {
  return vreinterpretq_f32_u32(vtstq_u32(vld1q_u32(mask), vdupq_n_u32(want)));
}
inline unsigned signs(Half a) {
  alignas(16) static constexpr uint32_t place[4] = {1, 2, 4, 8};
  return vaddvq_u32(vandq_u32(vreinterpretq_u32_f32(a), vld1q_u32(place)));
}
inline Half add(Half a, Half b) { return vaddq_f32(a, b); }
inline Half sub(Half a, Half b) { return vsubq_f32(a, b); }
inline Half mul(Half a, Half b) { return vmulq_f32(a, b); }
inline Half div(Half a, Half b) { return vdivq_f32(a, b); }
#endif
struct F {
  Half a, b;
  F(Half a, Half b) : a(a), b(b) {}
  F(float f) : a(all(f)), b(a) {}
  explicit F(const float *p) : a(load(p)), b(load(p + 4)) {}
  void store(float *p) const {
    save(p, a);
    save(p + 4, b);
  }
};
inline F operator+(F x, F y) { return {add(x.a, y.a), add(x.b, y.b)}; }
inline F operator-(F x, F y) { return {sub(x.a, y.a), sub(x.b, y.b)}; }
inline F operator*(F x, F y) { return {mul(x.a, y.a), mul(x.b, y.b)}; }
inline F operator/(F x, F y) { return {div(x.a, y.a), div(x.b, y.b)}; }
inline F operator&(F x, F y) { return {both(x.a, y.a), both(x.b, y.b)}; }
inline F lower(F x, F y) { return {least(x.a, y.a), least(x.b, y.b)}; }
inline F upper(F x, F y) { return {most(x.a, y.a), most(x.b, y.b)}; }
inline F operator<(F x, F y) { return {less(x.a, y.a), less(x.b, y.b)}; }
inline F operator<=(F x, F y) { return {atMost(x.a, y.a), atMost(x.b, y.b)}; }
inline F magnitude(F x) { return {absolute(x.a), absolute(x.b)}; }
inline F selected(const uint32_t *mask, uint32_t want) {
  return {any(mask, want), any(mask + 4, want)};
}
inline unsigned bits(F x) { return signs(x.a) | signs(x.b) << 4; }
#endif

struct alignas(32) Node {
  float lo[3][8], hi[3][8];
  int child[8]; // node index, or ~first pack
  uint32_t mask[8];
};
struct alignas(32) Pack {
  float a[3][8], ab[3][8], ac[3][8];
  uint32_t mask[8];
  int first = 0, more = 0; // packs that continue this leaf
};

struct Tree {
  std::vector<Node> nodes;
  std::vector<Pack> packs;
  // Closest hit, or any hit before `best`. Returns true when rounding could make
  // the binary tree answer otherwise: another surface or the end of the ray is
  // about as far as the hit, or the hit grazes the edge of its triangle.
  template <bool Any>
  bool trace(const Ray &ray, const V &inv, uint32_t select, float &best, float &hu, float &hv,
             int &id) const {
    const F ox = ray.o.x, oy = ray.o.y, oz = ray.o.z, ix = inv.x, iy = inv.y, iz = inv.z;
    const F dx = ray.d.x, dy = ray.d.y, dz = ray.d.z, zero = 0.f, one = 1.f;
    const bool nx = inv.x < 0, ny = inv.y < 0, nz = inv.z < 0;
    // Relative error of the distance, plus that of coordinates near the origin.
    const float slack = 1e-6f * (abs(ray.o.x) + abs(ray.o.y) + abs(ray.o.z)) + 1e-4f;
    auto beyond = [&](float t) { return t * 1.0001f + slack; };
    float rival = best;
    auto doubtful = [&] {
      constexpr float rim = 1e-3f;
      return beyond(best) >= rival || min(hu, hv) < rim || hu + hv > 1 - rim;
    };
    float reach = Any ? best : beyond(best);
    F limit = reach;
    // The binary tree is at most 49 levels deep; each level leaves <= 7 siblings.
    int stack[352];
    float near[352];
    int top = 0, index = 0;
    for (;;) {
      if (index >= 0) {
        const Node &n = nodes[index];
        auto plane = [](const float *p, F o, F i) { return (F(p) - o) * i; };
        const F lo = upper(
            upper(plane(nx ? n.hi[0] : n.lo[0], ox, ix), plane(ny ? n.hi[1] : n.lo[1], oy, iy)),
            upper(plane(nz ? n.hi[2] : n.lo[2], oz, iz), zero));
        const F hi = lower(
            lower(plane(nx ? n.lo[0] : n.hi[0], ox, ix), plane(ny ? n.lo[1] : n.hi[1], oy, iy)),
            lower(plane(nz ? n.lo[2] : n.hi[2], oz, iz), limit));
        unsigned hits = bits(selected(n.mask, select) & (lo <= hi));
        if (hits) {
          int j = __builtin_ctz(hits);
          hits &= hits - 1;
          if (!hits) {
            index = n.child[j];
            continue;
          }
          alignas(32) float d[8];
          lo.store(d);
          int node = n.child[j];
          float t = d[j];
          const int base = top;
          do {
            j = __builtin_ctz(hits);
            hits &= hits - 1;
            int other = n.child[j];
            float s = d[j];
            if (s < t) {
              std::swap(s, t);
              std::swap(other, node);
            }
            // Keep the stack sorted so the nearest sibling is popped first.
            int k = top++;
            if constexpr (!Any)
              for (; k > base && near[k - 1] < s; --k) {
                near[k] = near[k - 1];
                stack[k] = stack[k - 1];
              }
            near[k] = s;
            stack[k] = other;
          } while (hits);
          index = node;
          continue;
        }
      } else {
        for (const Pack *p = &packs[~index];; ++p) {
          auto dot3 = [](F ax, F ay, F az, F bx, F by, F bz) {
            return ax * bx + ay * by + az * bz;
          };
          const F bx(p->ab[0]), by(p->ab[1]), bz(p->ab[2]);
          const F cx(p->ac[0]), cy(p->ac[1]), cz(p->ac[2]);
          const F px = dy * cz - dz * cy, py = dz * cx - dx * cz, pz = dx * cy - dy * cx;
          const F det = dot3(bx, by, bz, px, py, pz), f = one / det;
          const F sx = ox - F(p->a[0]), sy = oy - F(p->a[1]), sz = oz - F(p->a[2]);
          const F u = dot3(sx, sy, sz, px, py, pz) * f;
          const F qx = sy * bz - sz * by, qy = sz * bx - sx * bz, qz = sx * by - sy * bx;
          const F v = dot3(dx, dy, dz, qx, qy, qz) * f, t = dot3(cx, cy, cz, qx, qy, qz) * f;
          const F ok = selected(p->mask, select) & (F(1.e-16f) <= magnitude(det)) & (zero <= u) &
                       (zero <= v) & (u <= one) & (u + v <= one) & (F(eps) < t);
          unsigned hits = bits(ok & (t <= limit));
          if (hits) {
            alignas(32) float T[8], U[8], W[8];
            t.store(T);
            u.store(U);
            v.store(W);
            for (; hits; hits &= hits - 1) {
              int j = __builtin_ctz(hits);
              if (!(T[j] < best)) {
                rival = min(rival, T[j]);
                continue;
              }
              rival = best;
              best = T[j];
              hu = U[j];
              hv = W[j];
              id = p->first + j;
              if constexpr (Any)
                return doubtful();
            }
            reach = min(reach, beyond(best));
            limit = reach;
          }
          if (!p->more)
            break;
        }
      }
      do {
        if (!top)
          return id >= 0 && doubtful();
        --top;
      } while (near[top] > reach);
      index = stack[top];
    }
  }
};
} // namespace prisma::wide
#endif
