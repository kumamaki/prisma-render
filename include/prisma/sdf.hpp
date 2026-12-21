#pragma once
#include "mesh.hpp"

namespace prisma::sdf {

// --- 3D procedural fields for organic clouds, mineral cavities, and domain warp ---

inline float fbm(V p, int octaves = 4, float lacunarity = 2.04f, float gain = .5f) {
  float sum = 0, amp = .5f, norm = 0;
  for (int i = 0; i < octaves; ++i) {
    sum += amp * noise(p);
    norm += amp;
    p = p * lacunarity + V(13.7f, -7.3f, 5.1f);
    amp *= gain;
  }
  return norm > 0 ? sum / norm : 0;
}

struct Cells {
  float f1, f2;
};

// 3D Worley cellular distances (F1 nearest, F2 second-nearest). Inverted F1
// produces stacked billowing cloud lobes rather than uniform spheres.
inline Cells worley(V p) {
  int ix = int(floorf(p.x)), iy = int(floorf(p.y)), iz = int(floorf(p.z));
  float f1 = 1e9f, f2 = 1e9f;
  for (int dz = -1; dz <= 1; ++dz) {
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
        int cx = ix + dx, cy = iy + dy, cz = iz + dz;
        uint32_t h = hash32(grid(cx, cy, cz));
        V jitter{u01(h), u01(hash32(h + 1u)), u01(hash32(h + 2u))};
        V q = V(float(cx), float(cy), float(cz)) + jitter * .82f + V(.09f);
        V diff = q - p;
        float d2 = dot(diff, diff);
        if (d2 < f1) {
          f2 = f1;
          f1 = d2;
        } else if (d2 < f2) {
          f2 = d2;
        }
      }
    }
  }
  return {sqrtf(f1), sqrtf(f2)};
}

// Multi-octave cauliflower billow field in [0, 1].
inline float billow(V p, int octaves = 3) {
  float sum = 0, amp = .62f, norm = 0;
  for (int i = 0; i < octaves; ++i) {
    float c = sat(1.f - worley(p).f1);
    sum += amp * (c * c);
    norm += amp;
    p = p * 2.08f + V(4.1f, -2.9f, 7.3f);
    amp *= .48f;
  }
  return norm > 0 ? sum / norm : 0;
}

// 3D domain warp for wind shear, anvil curl, and organic asymmetry.
inline V warp(V p, float scale, float amp) {
  V q = p * scale;
  return p + V(noise(q + V(3.1f, 0.f, 0.f)), noise(q + V(0.f, 7.4f, 2.3f)),
               noise(q + V(-5.2f, 1.9f, 9.7f))) *
                 amp;
}

// --- Analytic signed distance primitives & smooth CSG ---

inline float sphere(V p, V c, float r) { return length(p - c) - r; }

inline float ellipsoid(V p, V c, V r) {
  V q = p - c;
  float k0 = length(q / r);
  float k1 = length(q / (r * r));
  return k1 > 1e-12f ? k0 * (k0 - 1.f) / k1 : -min(r.x, min(r.y, r.z));
}

inline float roundBox(V p, V c, V halfExtents, float radius) {
  V q = V(abs(p.x - c.x), abs(p.y - c.y), abs(p.z - c.z)) - (halfExtents - V(radius));
  V outside = vmax(q, V(0));
  return length(outside) + min(max(q.x, max(q.y, q.z)), 0.f) - radius;
}

inline float capsule(V p, V a, V b, float r) {
  V pa = p - a, ba = b - a;
  float denom = max(dot(ba, ba), 1e-12f);
  float h = sat(dot(pa, ba) / denom);
  return length(pa - ba * h) - r;
}

inline float cylinderY(V p, V c, float r, float halfH, float bevel = 0) {
  V q = p - c;
  float dx = sqrtf(sq(q.x) + sq(q.z)) - (r - bevel);
  float dy = abs(q.y) - (halfH - bevel);
  float out = sqrtf(sq(max(dx, 0.f)) + sq(max(dy, 0.f)));
  return out + min(max(dx, dy), 0.f) - bevel;
}

inline float torusY(V p, V c, float majorR, float minorR) {
  V q = p - c;
  float rx = sqrtf(sq(q.x) + sq(q.z)) - majorR;
  return sqrtf(sq(rx) + sq(q.y)) - minorR;
}

// Cubic polynomial smooth minimum (C2-continuous gradients for clean normals).
inline float smin(float a, float b, float k) {
  if (k <= 0)
    return min(a, b);
  float h = max(k - abs(a - b), 0.f) / k;
  return min(a, b) - h * h * h * k * (1.f / 6.f);
}

inline float smax(float a, float b, float k) { return -smin(-a, -b, k); }

inline float sSub(float body, float cut, float k) { return smax(body, -cut, k); }

// 45-degree chamfered boolean subtraction for crisp architectural reliefs.
inline float chamferSub(float body, float cut, float r) {
  float a = body, b = -cut;
  return max(max(a, b), (a + b + r) * .70710678f);
}

// --- Watertight Dual Surface Nets with Newton iso-surface projection ---

template <class Fn> inline V gradient(Fn &&fn, V p, float h) {
  // Tetrahedral 4-tap central gradient (faster than 6-tap, equally accurate).
  const V k0{1, -1, -1}, k1{-1, -1, 1}, k2{-1, 1, -1}, k3{1, 1, 1};
  return unit(k0 * fn(p + k0 * h) + k1 * fn(p + k1 * h) + k2 * fn(p + k2 * h) +
              k3 * fn(p + k3 * h));
}

template <class Fn>
inline Mesh mesh(Fn &&fn, V bmin, V bmax, int nx, int ny, int nz, Kind kind = Solid,
                 V attr = {}) {
  if (nx < 2 || ny < 2 || nz < 2 || nx > 384 || ny > 384 || nz > 384)
    throw std::invalid_argument("invalid SDF grid resolution");
  V span = bmax - bmin;
  if (!(span.x > 0 && span.y > 0 && span.z > 0))
    throw std::invalid_argument("invalid SDF bounds");

  const int sx = nx + 1, sy = ny + 1, sz = nz + 1;
  const V step{span.x / nx, span.y / ny, span.z / nz};
  const float minStep = min(step.x, min(step.y, step.z));

  auto gidx = [&](int x, int y, int z) { return (z * sy + y) * sx + x; };
  std::vector<float> vals(size_t(sx) * sy * sz);
  for (int z = 0; z <= nz; ++z) {
    float pz = bmin.z + z * step.z;
    for (int y = 0; y <= ny; ++y) {
      float py = bmin.y + y * step.y;
      for (int x = 0; x <= nx; ++x)
        vals[gidx(x, y, z)] = fn(V{bmin.x + x * step.x, py, pz});
    }
  }

  auto cidx = [&](int x, int y, int z) { return (z * ny + y) * nx + x; };
  std::vector<int> cellVert(size_t(nx) * ny * nz, -1);
  Mesh m;

  constexpr int edges[12][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3},
                                {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};

  for (int z = 0; z < nz; ++z) {
    for (int y = 0; y < ny; ++y) {
      for (int x = 0; x < nx; ++x) {
        float c[8];
        int neg = 0;
        for (int k = 0; k < 8; ++k) {
          c[k] = vals[gidx(x + (k & 1), y + ((k >> 1) & 1), z + ((k >> 2) & 1))];
          if (c[k] < 0)
            ++neg;
        }
        if (neg == 0 || neg == 8)
          continue;

        V sum{};
        int count = 0;
        for (auto &e : edges) {
          float va = c[e[0]], vb = c[e[1]];
          if ((va < 0) == (vb < 0))
            continue;
          float t = va / (va - vb);
          V pa{float(e[0] & 1), float((e[0] >> 1) & 1), float((e[0] >> 2) & 1)};
          V pb{float(e[1] & 1), float((e[1] >> 1) & 1), float((e[1] >> 2) & 1)};
          sum += mix(pa, pb, t);
          ++count;
        }
        V cellLo{bmin.x + x * step.x, bmin.y + y * step.y, bmin.z + z * step.z};
        V cellHi = cellLo + step;
        V p = cellLo + (sum / float(max(count, 1))) * step;

        // Newton projection snaps the dual vertex tightly onto f(p) = 0.
        const float gh = .22f * minStep;
        for (int iter = 0; iter < 3; ++iter) {
          float d = fn(p);
          if (abs(d) < 1e-5f * minStep)
            break;
          V g = gradient(fn, p, gh);
          p = vmax(cellLo - step * .15f, vmin(cellHi + step * .15f, p - g * d));
        }

        V n = gradient(fn, p, .28f * minStep);
        cellVert[cidx(x, y, z)] = m.put(Vertex(p, n, p, attr));
      }
    }
  }

  auto emitQuad = [&](int v0, int v1, int v2, int v3, bool flip) {
    if (v0 < 0 || v1 < 0 || v2 < 0 || v3 < 0)
      return;
    if (flip)
      m.quad(v0, v3, v2, v1, kind);
    else
      m.quad(v0, v1, v2, v3, kind);
  };

  for (int z = 1; z < nz; ++z) {
    for (int y = 1; y < ny; ++y) {
      for (int x = 1; x < nx; ++x) {
        float v000 = vals[gidx(x, y, z)];
        // Edge along +X: dual quad spans cells (y-1..y, z-1..z) at x.
        if (x < nx) {
          float v100 = vals[gidx(x + 1, y, z)];
          if ((v000 < 0) != (v100 < 0))
            emitQuad(cellVert[cidx(x, y - 1, z - 1)], cellVert[cidx(x, y, z - 1)],
                     cellVert[cidx(x, y, z)], cellVert[cidx(x, y - 1, z)], v000 >= 0);
        }
        // Edge along +Y: dual quad spans cells (x-1..x, z-1..z) at y.
        if (y < ny) {
          float v010 = vals[gidx(x, y + 1, z)];
          if ((v000 < 0) != (v010 < 0))
            emitQuad(cellVert[cidx(x - 1, y, z - 1)], cellVert[cidx(x - 1, y, z)],
                     cellVert[cidx(x, y, z)], cellVert[cidx(x, y, z - 1)], v000 >= 0);
        }
        // Edge along +Z: dual quad spans cells (x-1..x, y-1..y) at z.
        if (z < nz) {
          float v001 = vals[gidx(x, y, z + 1)];
          if ((v000 < 0) != (v001 < 0))
            emitQuad(cellVert[cidx(x - 1, y - 1, z)], cellVert[cidx(x, y - 1, z)],
                     cellVert[cidx(x, y, z)], cellVert[cidx(x - 1, y, z)], v000 >= 0);
        }
      }
    }
  }
  return m;
}

// Cubic-voxel convenience overload: longest axis uses maxRes voxels.
template <class Fn>
inline Mesh mesh(Fn &&fn, V bmin, V bmax, int maxRes, Kind kind = Solid, V attr = {}) {
  V span = bmax - bmin;
  float longest = max(span.x, max(span.y, span.z));
  if (!(longest > 0) || maxRes < 4)
    throw std::invalid_argument("invalid SDF resolution or bounds");
  auto dim = [&](float s) { return max(4, int(roundf(maxRes * s / longest))); };
  return mesh(std::forward<Fn>(fn), bmin, bmax, dim(span.x), dim(span.y), dim(span.z), kind, attr);
}

} // namespace prisma::sdf
