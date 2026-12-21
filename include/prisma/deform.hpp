#pragma once
#include "accel.hpp"
#include "math.hpp"
#include "mesh.hpp"
#include "scene_ir.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

// Header-only C++20 animation evaluation, skeletal LBS + morph-target deformation
// with in-place BLAS refit, TRS/SLERP transform motion blur TLAS, and adaptive
// Catmull-Clark subdivision. Zero external dependencies.
namespace prisma::deform {

// ---------- TRS Decomposition & Interpolation ----------

inline scene::Quat quat_from_mat3(const float r[3][3]) {
  const float trace = r[0][0] + r[1][1] + r[2][2];
  scene::Quat q;
  if (trace > 0.f) {
    const float s = std::sqrt(trace + 1.f) * 2.f;
    q.w = 0.25f * s;
    q.x = (r[2][1] - r[1][2]) / s;
    q.y = (r[0][2] - r[2][0]) / s;
    q.z = (r[1][0] - r[0][1]) / s;
  } else if (r[0][0] > r[1][1] && r[0][0] > r[2][2]) {
    const float s = std::sqrt(max(1e-12f, 1.f + r[0][0] - r[1][1] - r[2][2])) * 2.f;
    q.w = (r[2][1] - r[1][2]) / s;
    q.x = 0.25f * s;
    q.y = (r[0][1] + r[1][0]) / s;
    q.z = (r[0][2] + r[2][0]) / s;
  } else if (r[1][1] > r[2][2]) {
    const float s = std::sqrt(max(1e-12f, 1.f + r[1][1] - r[0][0] - r[2][2])) * 2.f;
    q.w = (r[0][2] - r[2][0]) / s;
    q.x = (r[0][1] + r[1][0]) / s;
    q.y = 0.25f * s;
    q.z = (r[1][2] + r[2][1]) / s;
  } else {
    const float s = std::sqrt(max(1e-12f, 1.f + r[2][2] - r[0][0] - r[1][1])) * 2.f;
    q.w = (r[1][0] - r[0][1]) / s;
    q.x = (r[0][2] + r[2][0]) / s;
    q.y = (r[1][2] + r[2][1]) / s;
    q.z = 0.25f * s;
  }
  return scene::normalize(q);
}

struct Trs {
  V translation{0.f, 0.f, 0.f};
  scene::Quat rotation{0.f, 0.f, 0.f, 1.f};
  V scale{1.f, 1.f, 1.f};

  scene::Mat4 to_mat4() const { return scene::Mat4::from_trs(translation, rotation, scale); }
};

inline Trs decompose_trs(const scene::Mat4 &m) {
  Trs out;
  out.translation = {m.at(0, 3), m.at(1, 3), m.at(2, 3)};

  V c0{m.at(0, 0), m.at(1, 0), m.at(2, 0)};
  V c1{m.at(0, 1), m.at(1, 1), m.at(2, 1)};
  V c2{m.at(0, 2), m.at(1, 2), m.at(2, 2)};

  float sx = length(c0);
  float sy = length(c1);
  float sz = length(c2);
  if (sx < 1e-12f)
    sx = 1.f;
  if (sy < 1e-12f)
    sy = 1.f;
  if (sz < 1e-12f)
    sz = 1.f;

  V u0 = c0 / sx;
  V u1 = c1 / sy;
  V u2 = c2 / sz;
  // Handle negative-determinant (reflected) matrices by flipping scale.x so rotation stays in SO(3).
  if (dot(cross(u0, u1), u2) < 0.f) {
    sx = -sx;
    u0 = -u0;
  }

  float r[3][3] = {
      {u0.x, u1.x, u2.x},
      {u0.y, u1.y, u2.y},
      {u0.z, u1.z, u2.z},
  };
  out.rotation = quat_from_mat3(r);
  out.scale = {sx, sy, sz};
  return out;
}

inline Trs lerp_trs(const Trs &a, const Trs &b, float t) {
  return {mix(a.translation, b.translation, t), scene::slerp(a.rotation, b.rotation, t),
          mix(a.scale, b.scale, t)};
}

inline scene::Mat4 interpolate_transform(const scene::Mat4 &prev_m, const scene::Mat4 &curr_m,
                                         float t) {
  return lerp_trs(decompose_trs(prev_m), decompose_trs(curr_m), std::clamp(t, 0.f, 1.f)).to_mat4();
}

// ---------- AnimationClip Evaluation ----------

inline float wrap_clip_time(const scene::AnimationClip &clip, float t) {
  if (clip.duration <= 0.f)
    return 0.f;
  if (clip.loop) {
    float r = std::fmod(t, clip.duration);
    if (r < 0.f)
      r += clip.duration;
    return r;
  }
  return std::clamp(t, 0.f, clip.duration);
}

struct ClipEvalResult {
  std::vector<scene::Mat4> joint_local;
  std::vector<scene::Mat4> joint_global;
  std::vector<scene::Mat4> skin_palette;
  std::vector<float> morph_weights;
  scene::Mat4 instance_transform = scene::Mat4::identity();
  bool has_instance_transform = false;
};

namespace detail {

inline void compute_joint_global_dfs(uint32_t j, const scene::Skeleton &skel,
                                     const std::vector<scene::Mat4> &local,
                                     std::vector<scene::Mat4> &global,
                                     std::vector<uint8_t> &state) {
  if (state[j] == 2)
    return;
  if (state[j] == 1)
    throw std::runtime_error("deform: cycle detected in skeleton hierarchy");
  state[j] = 1;
  const int32_t parent = skel.joints[j].parent;
  if (parent >= 0 && static_cast<size_t>(parent) < skel.joints.size()) {
    compute_joint_global_dfs(static_cast<uint32_t>(parent), skel, local, global, state);
    global[j] = global[static_cast<uint32_t>(parent)] * local[j];
  } else {
    global[j] = local[j];
  }
  state[j] = 2;
}

} // namespace detail

// Evaluates AnimationClip at time t for an optional Skeleton and instance morph target count.
// Writes directly into `out`, reusing existing vector capacity across frames (zero per-frame allocs).
inline void evaluate_clip(const scene::AnimationClip &clip, float time_sec,
                          scene::InstanceId target_instance, const scene::Skeleton *skeleton,
                          size_t morph_target_count, const std::vector<float> *base_morph_weights,
                          ClipEvalResult &out,
                          const scene::Mat4 *base_instance_transform = nullptr) {
  const float t = wrap_clip_time(clip, time_sec);

  // Initialize instance TRS if requested.
  out.has_instance_transform = false;
  Trs inst_trs =
      base_instance_transform ? decompose_trs(*base_instance_transform) : Trs{};
  if (base_instance_transform)
    out.instance_transform = *base_instance_transform;

  // Initialize joint locals from skeleton bind pose.
  const size_t jcount = skeleton ? skeleton->joints.size() : 0u;
  if (skeleton) {
    out.joint_local.resize(jcount);
    out.joint_global.resize(jcount);
    out.skin_palette.resize(jcount);
    for (size_t j = 0; j < jcount; ++j)
      out.joint_local[j] = skeleton->joints[j].local_bind;
  } else {
    out.joint_local.clear();
    out.joint_global.clear();
    out.skin_palette.clear();
  }

  // Initialize morph weights.
  out.morph_weights.assign(morph_target_count, 0.f);
  if (base_morph_weights) {
    const size_t copy_n = min(morph_target_count, base_morph_weights->size());
    for (size_t i = 0; i < copy_n; ++i)
      out.morph_weights[i] = (*base_morph_weights)[i];
  }

  // Apply transform tracks respecting Step, Linear, and CubicSpline.
  for (const auto &tr : clip.transform_tracks) {
    if (target_instance != scene::kInvalidId && tr.target_instance != scene::kInvalidId &&
        tr.target_instance != target_instance)
      continue;

    if (tr.target_joint == scene::kInvalidJoint) {
      if (!tr.translations.empty())
        inst_trs.translation = tr.sample_translation(t, inst_trs.translation);
      if (!tr.rotations.empty())
        inst_trs.rotation = tr.sample_rotation(t, inst_trs.rotation);
      if (!tr.scales.empty())
        inst_trs.scale = tr.sample_scale(t, inst_trs.scale);
      out.instance_transform = inst_trs.to_mat4();
      out.has_instance_transform = true;
    } else if (skeleton && tr.target_joint < jcount) {
      Trs jtrs = decompose_trs(out.joint_local[tr.target_joint]);
      if (!tr.translations.empty())
        jtrs.translation = tr.sample_translation(t, jtrs.translation);
      if (!tr.rotations.empty())
        jtrs.rotation = tr.sample_rotation(t, jtrs.rotation);
      if (!tr.scales.empty())
        jtrs.scale = tr.sample_scale(t, jtrs.scale);
      out.joint_local[tr.target_joint] = jtrs.to_mat4();
    }
  }

  // Apply morph tracks.
  for (const auto &mt : clip.morph_tracks) {
    if (target_instance != scene::kInvalidId && mt.target_instance != scene::kInvalidId &&
        mt.target_instance != target_instance)
      continue;
    if (mt.target_index < morph_target_count)
      out.morph_weights[mt.target_index] = mt.sample(t, out.morph_weights[mt.target_index]);
  }

  // Compute global joint matrices in topological order and build skinning palette.
  if (skeleton && jcount > 0) {
    std::vector<uint8_t> state(jcount, 0);
    for (uint32_t j = 0; j < static_cast<uint32_t>(jcount); ++j) {
      if (state[j] == 0)
        detail::compute_joint_global_dfs(j, *skeleton, out.joint_local, out.joint_global, state);
    }
    for (size_t j = 0; j < jcount; ++j)
      out.skin_palette[j] = out.joint_global[j] * skeleton->joints[j].inverse_bind;
  }
}

// ---------- Morph Targets + LBS Skinning with In-Place BLAS Refit ----------

class DeformWorkspace {
  std::vector<Vertex> base_points_;
  std::vector<scene::SkinWeight> skin_weights_;
  std::vector<scene::MorphTarget> morph_targets_;
  std::vector<V> normal_accum_;
  std::shared_ptr<Mesh> mesh_;
  accel::Blas blas_;
  size_t build_count_ = 0;
  size_t refit_count_ = 0;
  bool initialized_ = false;

  void recompute_vertex_normals() {
    const size_t n_pts = mesh_->points.size();
    normal_accum_.assign(n_pts, V(0.f));
    for (const auto &f : mesh_->faces) {
      const V p0 = mesh_->points[f.a].p;
      const V p1 = mesh_->points[f.b].p;
      const V p2 = mesh_->points[f.c].p;
      const V fn = cross(p1 - p0, p2 - p0);
      normal_accum_[f.a] += fn;
      normal_accum_[f.b] += fn;
      normal_accum_[f.c] += fn;
    }
    for (size_t i = 0; i < n_pts; ++i) {
      const V acc = normal_accum_[i];
      mesh_->points[i].n = dot(acc, acc) > 1e-20f ? unit(acc) : base_points_[i].n;
    }
  }

public:
  DeformWorkspace() = default;

  // Initializes immutable rest pose and builds the BLAS once.
  void init(const scene::Geometry &geo) {
    if (!geo.mesh || geo.mesh->faces.empty())
      throw std::invalid_argument("DeformWorkspace requires non-empty triangle mesh");

    base_points_ = geo.mesh->points;
    skin_weights_ = geo.skin_weights;
    morph_targets_ = geo.morph_targets;

    mesh_ = std::make_shared<Mesh>();
    mesh_->points = geo.mesh->points;
    mesh_->faces = geo.mesh->faces;
    normal_accum_.assign(base_points_.size(), V(0.f));

    blas_.attach(mesh_, geo.id, geo.version);
    blas_.build();
    ++build_count_;
    initialized_ = true;
  }

  // Applies morph target deltas + LBS skinning from immutable base pose into the reused mesh
  // buffer and calls Blas::refit() without rebuilding BVH topology or reallocating vectors.
  void update(const std::vector<float> &morph_weights,
              const std::vector<scene::Mat4> &skin_palette, bool recompute_normals = true) {
    if (!initialized_)
      throw std::logic_error("DeformWorkspace::update called before init()");

    const size_t n_pts = base_points_.size();
    const size_t n_morph = min(morph_weights.size(), morph_targets_.size());
    const bool apply_skin = !skin_palette.empty() && skin_weights_.size() == n_pts;

    for (size_t i = 0; i < n_pts; ++i) {
      V pos = base_points_[i].p;
      V nrm = base_points_[i].n;

      for (size_t m = 0; m < n_morph; ++m) {
        const float w = morph_weights[m];
        if (w == 0.f)
          continue;
        const auto &mt = morph_targets_[m];
        if (i < mt.position_deltas.size())
          pos += mt.position_deltas[i] * w;
        if (i < mt.normal_deltas.size())
          nrm += mt.normal_deltas[i] * w;
      }

      if (apply_skin) {
        const auto &sw = skin_weights_[i];
        float wsum = 0.f;
        for (int k = 0; k < 4; ++k) {
          if (sw.weights[k] > 0.f && sw.joints[k] < skin_palette.size())
            wsum += sw.weights[k];
        }
        if (wsum > 1e-8f) {
          const float inv_w = 1.f / wsum;
          V skinned_p(0.f);
          V skinned_n(0.f);
          for (int k = 0; k < 4; ++k) {
            const float wk = sw.weights[k];
            if (wk <= 0.f || sw.joints[k] >= skin_palette.size())
              continue;
            const float wn = wk * inv_w;
            const auto &jm = skin_palette[sw.joints[k]];
            skinned_p += jm.transform_point(pos) * wn;
            skinned_n += jm.transform_vector(nrm) * wn;
          }
          pos = skinned_p;
          nrm = dot(skinned_n, skinned_n) > 1e-20f ? unit(skinned_n) : nrm;
        }
      } else {
        nrm = dot(nrm, nrm) > 1e-20f ? unit(nrm) : base_points_[i].n;
      }

      mesh_->points[i].p = pos;
      mesh_->points[i].n = nrm;
    }

    if (recompute_normals)
      recompute_vertex_normals();

    blas_.refit();
    ++refit_count_;
  }

  // Convenience overload evaluating an AnimationClip at time_sec and updating in place.
  void update_from_clip(const scene::AnimationClip &clip, float time_sec,
                        scene::InstanceId target_instance, const scene::Skeleton *skeleton,
                        ClipEvalResult &scratch, bool recompute_normals = true,
                        const std::vector<float> *base_morph_weights = nullptr) {
    evaluate_clip(clip, time_sec, target_instance, skeleton, morph_targets_.size(),
                  base_morph_weights, scratch);
    update(scratch.morph_weights, scratch.skin_palette, recompute_normals);
  }

  bool is_initialized() const { return initialized_; }
  const std::shared_ptr<Mesh> &mesh() const { return mesh_; }
  const std::vector<Vertex> &base_points() const { return base_points_; }
  const accel::Blas &blas() const { return blas_; }
  size_t build_count() const { return build_count_; }
  size_t refit_count() const { return refit_count_; }
  const Vertex *points_data_ptr() const { return mesh_ ? mesh_->points.data() : nullptr; }

  // Brute-force ray intersection over current deformed mesh (for exact BVH parity verification).
  Hit trace_brute_force(const Ray &ray, uint32_t kind_select = visible,
                        float tmax = accel::kHitMiss) const {
    Hit best{tmax};
    if (!mesh_)
      return best;
    for (int i = 0; i < static_cast<int>(mesh_->faces.size()); ++i) {
      const auto &f = mesh_->faces[i];
      if (!((1u << f.kind) & kind_select))
        continue;
      const V a = mesh_->points[f.a].p;
      const V ab = mesh_->points[f.b].p - a;
      const V ac = mesh_->points[f.c].p - a;
      const V p = cross(ray.d, ac);
      const float det = dot(ab, p);
      if (abs(det) < 1e-16f)
        continue;
      const float inv_det = 1.f / det;
      const V s = ray.o - a;
      const float u = dot(s, p) * inv_det;
      if (u < 0.f || u > 1.f)
        continue;
      const V q = cross(s, ab);
      const float v = dot(ray.d, q) * inv_det;
      if (v < 0.f || u + v > 1.f)
        continue;
      const float t = dot(ac, q) * inv_det;
      if (t <= eps || t >= best.t)
        continue;
      best = {t, u, v, i};
    }
    return best;
  }
};

// ---------- Motion Blur Transform TLAS (MotionTlas) ----------

class MotionTlas {
  struct Entry {
    scene::InstanceId instance_id = scene::kInvalidId;
    scene::GeometryId geometry_id = scene::kInvalidId;
    scene::MaterialId material_id = scene::kInvalidId;
    uint32_t blas_index = 0;
    uint32_t ray_mask = 0xFFFFFFFFu;
    bool visible = true;
    bool moving = false;
    Trs trs0{};
    Trs trs1{};
    scene::Mat4 inv_static = scene::Mat4::identity();
    scene::Mat4 nm_static = scene::Mat4::identity();
    bool mirrored_static = false;
    Box swept_box{};
    V center{};
  };

  struct alignas(64) Branch {
    float slab[3][4]{};
    int32_t child[2]{}; // >= 0 branch, < 0 ~leaf
    uint32_t mask[2]{};
  };

  struct Leaf {
    Box box{};
    int32_t first = 0;
    int32_t count = 0;
    uint32_t mask = 0;
  };

  struct BuildNode {
    Box box{};
    int32_t first = 0;
    int32_t count = 0;
    uint32_t mask = 0;
  };

  std::vector<accel::Blas> blases_;
  std::unordered_map<scene::GeometryId, uint32_t> geo_to_blas_;
  std::vector<Entry> entries_;
  std::vector<Branch> branches_;
  std::vector<Leaf> leaves_;
  BuildNode root_{};
  int32_t root_link_ = 0;
  bool built_ = false;

  static Box compute_swept_bounds(const Box &local, const Trs &t0, const Trs &t1, bool moving,
                                  int samples = 16) {
    if (!moving)
      return accel::transform_box(local, t1.to_mat4());

    Box swept;
    for (int s = 0; s <= samples; ++s) {
      const float u = static_cast<float>(s) / static_cast<float>(samples);
      const scene::Mat4 m = lerp_trs(t0, t1, u).to_mat4();
      swept.add(accel::transform_box(local, m));
    }

    // Add conservative angular-sagitta padding for curved rotation arcs between samples.
    const float d = std::clamp(abs(scene::dot(t0.rotation, t1.rotation)), 0.f, 1.f);
    const float angle = 2.f * std::acos(d);
    if (angle > 1e-4f && samples > 0) {
      const float max_s = max(max(abs(t0.scale.x), max(abs(t0.scale.y), abs(t0.scale.z))),
                              max(abs(t1.scale.x), max(abs(t1.scale.y), abs(t1.scale.z))));
      float max_r = 0.f;
      for (int i = 0; i < 8; ++i) {
        V c{(i & 1) ? local.hi.x : local.lo.x, (i & 2) ? local.hi.y : local.lo.y,
            (i & 4) ? local.hi.z : local.lo.z};
        max_r = max(max_r, length(c));
      }
      const float sagitta = max_r * max_s * (1.f - std::cos(angle / (2.f * float(samples)))) + 1e-4f;
      swept.lo = swept.lo - V(sagitta);
      swept.hi = swept.hi + V(sagitta);
    }
    return swept;
  }

  static bool matrices_equal(const scene::Mat4 &a, const scene::Mat4 &b) {
    for (int i = 0; i < 16; ++i) {
      if (abs(a.m[i] - b.m[i]) > 1e-7f)
        return false;
    }
    return true;
  }

  static void set_children(Branch &br, const BuildNode &a, const BuildNode &b) {
    for (int k = 0; k < 3; ++k) {
      br.slab[k][0] = a.box.lo[k];
      br.slab[k][1] = b.box.lo[k];
      br.slab[k][2] = a.box.hi[k];
      br.slab[k][3] = b.box.hi[k];
    }
    br.child[0] = a.count ? ~a.first : a.first;
    br.child[1] = b.count ? ~b.first : b.first;
    br.mask[0] = a.mask;
    br.mask[1] = b.mask;
  }

  BuildNode split(std::vector<uint32_t> &order, int32_t from, int32_t to, int32_t depth) {
    Box bounds, centers;
    uint32_t mask = 0;
    for (int32_t i = from; i < to; ++i) {
      bounds.add(entries_[order[i]].swept_box);
      centers.add(entries_[order[i]].center);
      if (entries_[order[i]].visible)
        mask |= entries_[order[i]].ray_mask;
    }
    auto make_leaf = [&]() -> BuildNode {
      const int32_t leaf_idx = static_cast<int32_t>(leaves_.size());
      leaves_.push_back({bounds, from, to - from, mask});
      return {bounds, leaf_idx, to - from, mask};
    };
    const int32_t count = to - from;
    if (count <= 1 || depth >= accel::kMaxBvhDepth)
      return make_leaf();

    float best_cost = std::numeric_limits<float>::max();
    int axis = -1, pivot = 0;
    float scale = 0.f;
    for (int k = 0; k < 3; ++k) {
      const float size = centers.hi[k] - centers.lo[k];
      if (size < 1e-7f)
        continue;
      const float s = static_cast<float>(accel::kSahBuckets) / size;
      Box boxes[accel::kSahBuckets], left;
      int counts[accel::kSahBuckets] = {};
      float prefix[accel::kSahBuckets];
      for (int32_t i = from; i < to; ++i) {
        int j = min(accel::kSahBuckets - 1,
                    max(0, int((entries_[order[i]].center[k] - centers.lo[k]) * s)));
        boxes[j].add(entries_[order[i]].swept_box);
        counts[j]++;
      }
      int n = 0;
      for (int j = 0; j < accel::kSahBuckets; ++j) {
        left.add(boxes[j]);
        n += counts[j];
        prefix[j] = static_cast<float>(n) * left.area();
      }
      Box right;
      n = 0;
      for (int j = accel::kSahBuckets - 1; j > 0; --j) {
        right.add(boxes[j]);
        n += counts[j];
        const float trial = prefix[j - 1] + static_cast<float>(n) * right.area();
        if (trial < best_cost) {
          best_cost = trial;
          axis = k;
          pivot = j;
          scale = s;
        }
      }
    }

    int32_t mid = from;
    if (axis >= 0) {
      mid = static_cast<int32_t>(
          std::partition(order.begin() + from, order.begin() + to,
                         [&](uint32_t idx) {
                           return (entries_[idx].center[axis] - centers.lo[axis]) * scale < pivot;
                         }) -
          order.begin());
    }
    if (mid == from || mid == to)
      mid = from + count / 2;

    const int32_t branch_idx = static_cast<int32_t>(branches_.size());
    branches_.emplace_back();
    const BuildNode a = split(order, from, mid, depth + 1);
    const BuildNode b = split(order, mid, to, depth + 1);
    set_children(branches_[branch_idx], a, b);
    return {bounds, branch_idx, 0, a.mask | b.mask};
  }

public:
  MotionTlas() = default;

  void build(const scene::Scene &scene, int motion_samples = 16) {
    blases_.clear();
    geo_to_blas_.clear();
    entries_.clear();
    branches_.clear();
    leaves_.clear();

    for (const auto &geo : scene.geometries()) {
      if (geo.type != scene::GeometryType::TriangleMesh || !geo.mesh || geo.mesh->faces.empty())
        continue;
      const uint32_t idx = static_cast<uint32_t>(blases_.size());
      accel::Blas blas(geo.mesh, geo.id, geo.version);
      if (!blas.is_built())
        blas.build();
      geo_to_blas_[geo.id] = idx;
      blases_.push_back(std::move(blas));
    }

    for (const auto &inst : scene.instances()) {
      auto it = geo_to_blas_.find(inst.geometry_id);
      if (it == geo_to_blas_.end())
        continue;
      Entry e;
      e.instance_id = inst.id;
      e.geometry_id = inst.geometry_id;
      e.material_id = inst.material_id;
      e.blas_index = it->second;
      e.ray_mask = inst.ray_mask;
      e.visible = inst.visible;
      e.moving = !matrices_equal(inst.prev_transform, inst.transform);
      e.trs0 = decompose_trs(inst.prev_transform);
      e.trs1 = decompose_trs(inst.transform);
      e.inv_static = inst.inverse_transform;
      e.nm_static = inst.normal_matrix;
      e.mirrored_static = accel::upper3x3_det(inst.transform) < 0.f;
      e.swept_box =
          compute_swept_bounds(blases_[e.blas_index].local_bounds(), e.trs0, e.trs1, e.moving,
                               motion_samples);
      e.center = (e.swept_box.lo + e.swept_box.hi) * 0.5f;
      entries_.push_back(e);
    }

    if (entries_.empty()) {
      root_ = {};
      root_link_ = 0;
      built_ = true;
      return;
    }

    std::vector<uint32_t> order(entries_.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(entries_.size()); ++i)
      order[i] = i;
    branches_.reserve(entries_.size());
    leaves_.reserve(entries_.size());
    root_ = split(order, 0, static_cast<int32_t>(order.size()), 0);
    std::vector<Entry> reordered;
    reordered.reserve(entries_.size());
    for (uint32_t idx : order)
      reordered.push_back(entries_[idx]);
    entries_ = std::move(reordered);
    root_link_ = root_.count ? ~root_.first : root_.first;
    built_ = true;
  }

  bool is_built() const { return built_; }
  const Box &bounds() const { return root_.box; }
  size_t instance_count() const { return entries_.size(); }

  Box instance_swept_bounds(scene::InstanceId id) const {
    for (const auto &e : entries_) {
      if (e.instance_id == id)
        return e.swept_box;
    }
    return {};
  }

  // Deterministic, thread-safe motion-blurred ray query at normalized ray_time in [0, 1].
  accel::InstanceHit trace(const Ray &world_ray, float ray_time, uint32_t ray_mask = 0xFFFFFFFFu,
                           uint32_t kind_select = visible, float tmax = accel::kHitMiss) const {
    accel::InstanceHit result;
    result.t = tmax;
    if (!built_ || entries_.empty() || !(root_.mask & ray_mask))
      return result;

    const float rt = std::clamp(ray_time, 0.f, 1.f);
    const V inv_d{accel::safe_rcp(world_ray.d.x), accel::safe_rcp(world_ray.d.y),
                  accel::safe_rcp(world_ray.d.z)};
    if (root_.box.near(world_ray.o, inv_d, tmax) >= tmax)
      return result;

    struct StackEntry {
      int32_t node;
      float near;
    };
    StackEntry stack[accel::kMaxStackSize];
    int top = 0;
    stack[top++] = {root_link_, 0.f};

    float best_t = tmax;
    uint32_t best_idx = 0;
    Hit best_local;
    scene::Mat4 best_nm = scene::Mat4::identity();
    bool best_mirrored = false;

    while (top > 0) {
      const auto se = stack[--top];
      if (se.near >= best_t)
        continue;
      int32_t index = se.node;
      while (index >= 0) {
        const auto &br = branches_[index];
        std::array<float, 2> d{};
        for (int j = 0; j < 2; ++j) {
          float lo = 0.f, hi = accel::kInfinity;
          for (int k = 0; k < 3; ++k) {
            float a = (br.slab[k][j] - world_ray.o[k]) * inv_d[k];
            float c = (br.slab[k][j + 2] - world_ray.o[k]) * inv_d[k];
            lo = max(lo, min(a, c));
            hi = min(hi, max(a, c));
          }
          d[j] = lo <= hi ? lo : accel::kInfinity;
        }
        const bool a = d[0] < best_t && (br.mask[0] & ray_mask);
        const bool b = d[1] < best_t && (br.mask[1] & ray_mask);
        if (!a && !b)
          break;
        if (a && b) {
          const int first = d[1] < d[0];
          stack[top++] = {br.child[1 - first], d[1 - first]};
          index = br.child[first];
        } else {
          index = br.child[b];
        }
      }
      if (index >= 0)
        continue;
      const auto &leaf = leaves_[~index];
      if (!(leaf.mask & ray_mask))
        continue;
      for (int32_t j = leaf.first; j < leaf.first + leaf.count; ++j) {
        const auto &e = entries_[j];
        if (!e.visible || !(e.ray_mask & ray_mask))
          continue;
        scene::Mat4 inv_m = e.inv_static;
        scene::Mat4 nm = e.nm_static;
        bool mirrored = e.mirrored_static;
        if (e.moving) {
          const scene::Mat4 mt = lerp_trs(e.trs0, e.trs1, rt).to_mat4();
          const float det = accel::upper3x3_det(mt);
          if (abs(det) < 1e-18f || !std::isfinite(det))
            continue;
          inv_m = mt.inverse();
          nm = inv_m.transpose();
          nm.at(0, 3) = nm.at(1, 3) = nm.at(2, 3) = 0.f;
          nm.at(3, 0) = nm.at(3, 1) = nm.at(3, 2) = 0.f;
          nm.at(3, 3) = 1.f;
          mirrored = det < 0.f;
        }
        const Ray local_ray{inv_m.transform_point(world_ray.o),
                            inv_m.transform_vector(world_ray.d)};
        const Hit h = blases_[e.blas_index].trace<false>(local_ray, kind_select, best_t);
        if (h.id >= 0 && h.t < best_t) {
          best_t = h.t;
          best_idx = static_cast<uint32_t>(j);
          best_local = h;
          best_nm = nm;
          best_mirrored = mirrored;
        }
      }
    }

    if (best_local.id >= 0) {
      const auto &e = entries_[best_idx];
      const auto &blas = blases_[e.blas_index];
      result.t = best_local.t;
      result.u = best_local.u;
      result.v = best_local.v;
      result.face_id = best_local.id;
      result.instance_id = e.instance_id;
      result.geometry_id = e.geometry_id;
      result.material_id = e.material_id;
      result.instance_index = best_idx;
      result.world_pos = world_ray.at(best_local.t);
      result.geo_normal = unit(best_nm.transform_vector(blas.geometric_normal(best_local)));
      result.world_normal = unit(best_nm.transform_vector(blas.normal(best_local)));
      result.mirrored = best_mirrored;
    }
    return result;
  }

  // Maps sample_u in [0, 1] onto camera [shutter_open, shutter_close] and traces.
  accel::InstanceHit trace_shutter(const Ray &world_ray, float shutter_open, float shutter_close,
                                   float sample_u, uint32_t ray_mask = 0xFFFFFFFFu,
                                   uint32_t kind_select = visible,
                                   float tmax = accel::kHitMiss) const {
    const float t = mix(shutter_open, shutter_close, std::clamp(sample_u, 0.f, 1.f));
    return trace(world_ray, t, ray_mask, kind_select, tmax);
  }
};

// ---------- Adaptive Catmull-Clark Subdivision ----------

struct PolyMesh {
  std::vector<V> positions;
  std::vector<scene::Vec2> uvs; // Empty or same length as positions
  std::vector<std::vector<uint32_t>> faces;
  std::vector<Kind> face_kinds; // Empty (defaults to Solid) or same length as faces

  bool has_uvs() const { return !uvs.empty() && uvs.size() == positions.size(); }

  static PolyMesh from_prisma_mesh(const Mesh &m) {
    PolyMesh out;
    out.positions.reserve(m.points.size());
    for (const auto &v : m.points)
      out.positions.push_back(v.p);
    out.faces.reserve(m.faces.size());
    out.face_kinds.reserve(m.faces.size());
    for (const auto &f : m.faces) {
      out.faces.push_back({static_cast<uint32_t>(f.a), static_cast<uint32_t>(f.b),
                           static_cast<uint32_t>(f.c)});
      out.face_kinds.push_back(f.kind);
    }
    return out;
  }

  // Converts PolyMesh into a triangulated prisma::Mesh preserving outward winding and normals.
  std::shared_ptr<Mesh> to_prisma_mesh(bool smooth_normals = true) const {
    auto out = std::make_shared<Mesh>();
    out->points.reserve(positions.size());
    for (const auto &p : positions)
      out->put(Vertex(p, V(0.f)));

    std::vector<V> n_accum(positions.size(), V(0.f));
    for (size_t fi = 0; fi < faces.size(); ++fi) {
      const auto &face = faces[fi];
      if (face.size() < 3)
        continue;
      const Kind kind = fi < face_kinds.size() ? face_kinds[fi] : Solid;
      const int a = static_cast<int>(face[0]);
      for (size_t k = 1; k + 1 < face.size(); ++k) {
        const int b = static_cast<int>(face[k]);
        const int c = static_cast<int>(face[k + 1]);
        const V fn = cross(positions[b] - positions[a], positions[c] - positions[a]);
        if (dot(fn, fn) > 1e-22f) {
          out->faces.push_back({a, b, c, kind});
          n_accum[a] += fn;
          n_accum[b] += fn;
          n_accum[c] += fn;
        }
      }
    }
    if (smooth_normals) {
      for (size_t i = 0; i < out->points.size(); ++i)
        out->points[i].n = dot(n_accum[i], n_accum[i]) > 1e-20f ? unit(n_accum[i]) : V(0.f, 1.f, 0.f);
    }
    return out;
  }

  // Signed volume (positive for closed meshes with outward CCW winding).
  double signed_volume() const {
    double vol = 0.0;
    for (const auto &face : faces) {
      if (face.size() < 3)
        continue;
      const V a = positions[face[0]];
      for (size_t k = 1; k + 1 < face.size(); ++k) {
        const V b = positions[face[k]];
        const V c = positions[face[k + 1]];
        vol += static_cast<double>(dot(a, cross(b, c))) / 6.0;
      }
    }
    return vol;
  }

  double surface_area() const {
    double area = 0.0;
    for (const auto &face : faces) {
      if (face.size() < 3)
        continue;
      const V a = positions[face[0]];
      for (size_t k = 1; k + 1 < face.size(); ++k) {
        const V b = positions[face[k]];
        const V c = positions[face[k + 1]];
        area += 0.5 * static_cast<double>(length(cross(b - a, c - a)));
      }
    }
    return area;
  }
};

namespace detail {

inline uint64_t edge_key(uint32_t a, uint32_t b) {
  if (a > b)
    std::swap(a, b);
  return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
}

struct EdgeInfo {
  uint32_t a = 0;
  uint32_t b = 0;
  uint32_t adj_faces[2]{0, 0};
  uint32_t adj_count = 0;
  uint32_t edge_vert = 0;
  V cc_point{};
  scene::Vec2 cc_uv{};
};

inline scene::Vec2 add_uv(scene::Vec2 a, scene::Vec2 b) { return {a.x + b.x, a.y + b.y}; }
inline scene::Vec2 scale_uv(scene::Vec2 a, float s) { return {a.x * s, a.y * s}; }

} // namespace detail

struct SubdivStats {
  int levels_run = 0;
  size_t input_faces = 0;
  size_t output_faces = 0;
  size_t refined_faces_last_pass = 0;
  float max_error = 0.f;
};

// One exact Catmull-Clark subdivision pass preserving boundary edges/creases and UVs.
inline PolyMesh catmull_clark_step(const PolyMesh &in, float *out_max_displacement = nullptr) {
  const size_t n_v = in.positions.size();
  const size_t n_f = in.faces.size();
  const bool use_uv = in.has_uvs();

  if (n_v == 0 || n_f == 0)
    return in;

  // 1. Face points.
  std::vector<V> face_pts(n_f, V(0.f));
  std::vector<scene::Vec2> face_uvs(use_uv ? n_f : 0u, {0.f, 0.f});
  for (size_t fi = 0; fi < n_f; ++fi) {
    const auto &face = in.faces[fi];
    const float inv_k = 1.f / static_cast<float>(face.size());
    V fp(0.f);
    scene::Vec2 fuv{0.f, 0.f};
    for (uint32_t vi : face) {
      fp += in.positions[vi];
      if (use_uv)
        fuv = detail::add_uv(fuv, in.uvs[vi]);
    }
    face_pts[fi] = fp * inv_k;
    if (use_uv)
      face_uvs[fi] = detail::scale_uv(fuv, inv_k);
  }

  // 2. Build undirected edge topology.
  std::unordered_map<uint64_t, detail::EdgeInfo> edges;
  edges.reserve(n_f * 2u);
  for (size_t fi = 0; fi < n_f; ++fi) {
    const auto &face = in.faces[fi];
    const size_t k = face.size();
    for (size_t i = 0; i < k; ++i) {
      const uint32_t a = face[i];
      const uint32_t b = face[(i + 1) % k];
      const uint64_t key = detail::edge_key(a, b);
      auto &ei = edges[key];
      if (ei.adj_count == 0) {
        ei.a = min(a, b);
        ei.b = max(a, b);
      }
      if (ei.adj_count < 2)
        ei.adj_faces[ei.adj_count] = static_cast<uint32_t>(fi);
      ++ei.adj_count;
    }
  }

  // 3. Edge points & boundary classification.
  std::vector<V> f_sum(n_v, V(0.f));
  std::vector<scene::Vec2> f_uv_sum(use_uv ? n_v : 0u, {0.f, 0.f});
  std::vector<uint32_t> f_cnt(n_v, 0);

  for (size_t fi = 0; fi < n_f; ++fi) {
    for (uint32_t vi : in.faces[fi]) {
      f_sum[vi] += face_pts[fi];
      if (use_uv)
        f_uv_sum[vi] = detail::add_uv(f_uv_sum[vi], face_uvs[fi]);
      ++f_cnt[vi];
    }
  }

  std::vector<V> r_sum(n_v, V(0.f));
  std::vector<scene::Vec2> r_uv_sum(use_uv ? n_v : 0u, {0.f, 0.f});
  std::vector<uint32_t> r_cnt(n_v, 0);
  std::vector<V> b_sum(n_v, V(0.f));
  std::vector<scene::Vec2> b_uv_sum(use_uv ? n_v : 0u, {0.f, 0.f});
  std::vector<uint32_t> b_cnt(n_v, 0);

  float max_disp = 0.f;
  PolyMesh out;
  out.positions.resize(n_v);
  if (use_uv)
    out.uvs.resize(n_v);

  // Append face points starting at index n_v.
  const uint32_t face_base = static_cast<uint32_t>(n_v);
  out.positions.reserve(n_v + n_f + edges.size());
  for (size_t fi = 0; fi < n_f; ++fi) {
    out.positions.push_back(face_pts[fi]);
    if (use_uv)
      out.uvs.push_back(face_uvs[fi]);
  }

  // Append edge points.
  for (auto &[key, ei] : edges) {
    const V pa = in.positions[ei.a];
    const V pb = in.positions[ei.b];
    const V mid = (pa + pb) * 0.5f;
    r_sum[ei.a] += mid;
    r_sum[ei.b] += mid;
    ++r_cnt[ei.a];
    ++r_cnt[ei.b];
    if (use_uv) {
      const scene::Vec2 uvm = detail::scale_uv(detail::add_uv(in.uvs[ei.a], in.uvs[ei.b]), 0.5f);
      r_uv_sum[ei.a] = detail::add_uv(r_uv_sum[ei.a], uvm);
      r_uv_sum[ei.b] = detail::add_uv(r_uv_sum[ei.b], uvm);
    }

    if (ei.adj_count == 2) {
      ei.cc_point = (pa + pb + face_pts[ei.adj_faces[0]] + face_pts[ei.adj_faces[1]]) * 0.25f;
      if (use_uv) {
        ei.cc_uv = detail::scale_uv(
            detail::add_uv(detail::add_uv(in.uvs[ei.a], in.uvs[ei.b]),
                           detail::add_uv(face_uvs[ei.adj_faces[0]], face_uvs[ei.adj_faces[1]])),
            0.25f);
      }
      max_disp = max(max_disp, length(ei.cc_point - mid));
    } else {
      ei.cc_point = mid;
      if (use_uv)
        ei.cc_uv = detail::scale_uv(detail::add_uv(in.uvs[ei.a], in.uvs[ei.b]), 0.5f);
      b_sum[ei.a] += pb;
      b_sum[ei.b] += pa;
      ++b_cnt[ei.a];
      ++b_cnt[ei.b];
      if (use_uv) {
        b_uv_sum[ei.a] = detail::add_uv(b_uv_sum[ei.a], in.uvs[ei.b]);
        b_uv_sum[ei.b] = detail::add_uv(b_uv_sum[ei.b], in.uvs[ei.a]);
      }
    }
    ei.edge_vert = static_cast<uint32_t>(out.positions.size());
    out.positions.push_back(ei.cc_point);
    if (use_uv)
      out.uvs.push_back(ei.cc_uv);
  }

  // 4. Updated vertex points.
  for (size_t vi = 0; vi < n_v; ++vi) {
    const V p = in.positions[vi];
    V np = p;
    scene::Vec2 nuv = use_uv ? in.uvs[vi] : scene::Vec2{};
    if (b_cnt[vi] == 2) {
      // Smooth boundary crease rule: (6P + v0 + v1) / 8.
      np = (p * 6.f + b_sum[vi]) * 0.125f;
      if (use_uv)
        nuv = detail::scale_uv(detail::add_uv(detail::scale_uv(in.uvs[vi], 6.f), b_uv_sum[vi]),
                               0.125f);
    } else if (b_cnt[vi] > 0) {
      // Corner vertex with 1 or >2 boundary edges stays pinned.
      np = p;
    } else if (f_cnt[vi] > 0 && r_cnt[vi] > 0) {
      const float nf = static_cast<float>(f_cnt[vi]);
      const V f_avg = f_sum[vi] / nf;
      const V r_avg = r_sum[vi] / static_cast<float>(r_cnt[vi]);
      np = (f_avg + r_avg * 2.f + p * (nf - 3.f)) / nf;
      if (use_uv) {
        const scene::Vec2 fu = detail::scale_uv(f_uv_sum[vi], 1.f / nf);
        const scene::Vec2 ru = detail::scale_uv(r_uv_sum[vi], 1.f / static_cast<float>(r_cnt[vi]));
        nuv = detail::scale_uv(
            detail::add_uv(detail::add_uv(fu, detail::scale_uv(ru, 2.f)),
                           detail::scale_uv(in.uvs[vi], nf - 3.f)),
            1.f / nf);
      }
    }
    max_disp = max(max_disp, length(np - p));
    out.positions[vi] = np;
    if (use_uv)
      out.uvs[vi] = nuv;
  }

  // 5. Split every k-gon face into k quads preserving winding.
  for (size_t fi = 0; fi < n_f; ++fi) {
    const auto &face = in.faces[fi];
    const size_t k = face.size();
    const uint32_t fv = face_base + static_cast<uint32_t>(fi);
    const Kind kind = fi < in.face_kinds.size() ? in.face_kinds[fi] : Solid;
    for (size_t i = 0; i < k; ++i) {
      const uint32_t curr = face[i];
      const uint32_t next = face[(i + 1) % k];
      const uint32_t prev = face[(i + k - 1) % k];
      const uint32_t e_next = edges.at(detail::edge_key(curr, next)).edge_vert;
      const uint32_t e_prev = edges.at(detail::edge_key(prev, curr)).edge_vert;
      out.faces.push_back({curr, e_next, fv, e_prev});
      out.face_kinds.push_back(kind);
    }
  }

  if (out_max_displacement)
    *out_max_displacement = max_disp;
  return out;
}

inline PolyMesh subdivide_catmull_clark(const PolyMesh &in, int levels) {
  PolyMesh cur = in;
  for (int l = 0; l < levels; ++l)
    cur = catmull_clark_step(cur, nullptr);
  return cur;
}

// Adaptive crack-free Catmull-Clark subdivision:
// Computes exact Catmull-Clark stencil positions each pass, only splits faces whose
// curvature/flatness error exceeds `flatness_eps` (up to `max_level`), and stitches any
// adjacent unrefined neighbor faces along shared split edges to guarantee zero T-junctions.
inline PolyMesh adaptive_subdivide(const PolyMesh &in, float flatness_eps, int max_level,
                                   SubdivStats *stats_out = nullptr) {
  SubdivStats stats;
  stats.input_faces = in.faces.size();
  PolyMesh cur = in;

  for (int lvl = 0; lvl < max_level; ++lvl) {
    const size_t n_v = cur.positions.size();
    const size_t n_f = cur.faces.size();
    const bool use_uv = cur.has_uvs();
    if (n_v == 0 || n_f == 0)
      break;

    // Face points & face normals for curvature estimate.
    std::vector<V> face_pts(n_f, V(0.f));
    std::vector<V> face_nrms(n_f, V(0.f));
    std::vector<scene::Vec2> face_uvs(use_uv ? n_f : 0u, {0.f, 0.f});
    for (size_t fi = 0; fi < n_f; ++fi) {
      const auto &face = cur.faces[fi];
      const float inv_k = 1.f / static_cast<float>(face.size());
      V fp(0.f);
      scene::Vec2 fuv{0.f, 0.f};
      for (uint32_t vi : face) {
        fp += cur.positions[vi];
        if (use_uv)
          fuv = detail::add_uv(fuv, cur.uvs[vi]);
      }
      face_pts[fi] = fp * inv_k;
      if (use_uv)
        face_uvs[fi] = detail::scale_uv(fuv, inv_k);
      if (face.size() >= 3) {
        const V n = cross(cur.positions[face[1]] - cur.positions[face[0]],
                          cur.positions[face[2]] - cur.positions[face[0]]);
        face_nrms[fi] = dot(n, n) > 1e-20f ? unit(n) : V(0.f, 1.f, 0.f);
      }
    }

    std::unordered_map<uint64_t, detail::EdgeInfo> edges;
    edges.reserve(n_f * 2u);
    for (size_t fi = 0; fi < n_f; ++fi) {
      const auto &face = cur.faces[fi];
      const size_t k = face.size();
      for (size_t i = 0; i < k; ++i) {
        const uint32_t a = face[i];
        const uint32_t b = face[(i + 1) % k];
        auto &ei = edges[detail::edge_key(a, b)];
        if (ei.adj_count == 0) {
          ei.a = min(a, b);
          ei.b = max(a, b);
        }
        if (ei.adj_count < 2)
          ei.adj_faces[ei.adj_count] = static_cast<uint32_t>(fi);
        ++ei.adj_count;
      }
    }

    // Accumulate vertex stencils.
    std::vector<V> f_sum(n_v, V(0.f)), r_sum(n_v, V(0.f)), b_sum(n_v, V(0.f));
    std::vector<scene::Vec2> f_uv_sum(use_uv ? n_v : 0u, {0.f, 0.f});
    std::vector<scene::Vec2> r_uv_sum(use_uv ? n_v : 0u, {0.f, 0.f});
    std::vector<scene::Vec2> b_uv_sum(use_uv ? n_v : 0u, {0.f, 0.f});
    std::vector<uint32_t> f_cnt(n_v, 0), r_cnt(n_v, 0), b_cnt(n_v, 0);

    for (size_t fi = 0; fi < n_f; ++fi) {
      for (uint32_t vi : cur.faces[fi]) {
        f_sum[vi] += face_pts[fi];
        if (use_uv)
          f_uv_sum[vi] = detail::add_uv(f_uv_sum[vi], face_uvs[fi]);
        ++f_cnt[vi];
      }
    }

    for (auto &[key, ei] : edges) {
      const V pa = cur.positions[ei.a];
      const V pb = cur.positions[ei.b];
      const V mid = (pa + pb) * 0.5f;
      r_sum[ei.a] += mid;
      r_sum[ei.b] += mid;
      ++r_cnt[ei.a];
      ++r_cnt[ei.b];
      if (use_uv) {
        const scene::Vec2 uvm = detail::scale_uv(detail::add_uv(cur.uvs[ei.a], cur.uvs[ei.b]), 0.5f);
        r_uv_sum[ei.a] = detail::add_uv(r_uv_sum[ei.a], uvm);
        r_uv_sum[ei.b] = detail::add_uv(r_uv_sum[ei.b], uvm);
      }
      if (ei.adj_count == 2) {
        ei.cc_point = (pa + pb + face_pts[ei.adj_faces[0]] + face_pts[ei.adj_faces[1]]) * 0.25f;
        if (use_uv) {
          ei.cc_uv = detail::scale_uv(
              detail::add_uv(detail::add_uv(cur.uvs[ei.a], cur.uvs[ei.b]),
                             detail::add_uv(face_uvs[ei.adj_faces[0]], face_uvs[ei.adj_faces[1]])),
              0.25f);
        }
      } else {
        ei.cc_point = mid;
        if (use_uv)
          ei.cc_uv = detail::scale_uv(detail::add_uv(cur.uvs[ei.a], cur.uvs[ei.b]), 0.5f);
        b_sum[ei.a] += pb;
        b_sum[ei.b] += pa;
        ++b_cnt[ei.a];
        ++b_cnt[ei.b];
        if (use_uv) {
          b_uv_sum[ei.a] = detail::add_uv(b_uv_sum[ei.a], cur.uvs[ei.b]);
          b_uv_sum[ei.b] = detail::add_uv(b_uv_sum[ei.b], cur.uvs[ei.a]);
        }
      }
    }

    std::vector<V> new_v(n_v);
    std::vector<scene::Vec2> new_uv(use_uv ? n_v : 0u);
    std::vector<float> v_err(n_v, 0.f);
    for (size_t vi = 0; vi < n_v; ++vi) {
      const V p = cur.positions[vi];
      V np = p;
      scene::Vec2 nuv = use_uv ? cur.uvs[vi] : scene::Vec2{};
      if (b_cnt[vi] == 2) {
        np = (p * 6.f + b_sum[vi]) * 0.125f;
        if (use_uv)
          nuv = detail::scale_uv(detail::add_uv(detail::scale_uv(cur.uvs[vi], 6.f), b_uv_sum[vi]),
                                 0.125f);
      } else if (b_cnt[vi] == 0 && f_cnt[vi] > 0 && r_cnt[vi] > 0) {
        const float nf = static_cast<float>(f_cnt[vi]);
        const V f_avg = f_sum[vi] / nf;
        const V r_avg = r_sum[vi] / static_cast<float>(r_cnt[vi]);
        np = (f_avg + r_avg * 2.f + p * (nf - 3.f)) / nf;
        if (use_uv) {
          const scene::Vec2 fu = detail::scale_uv(f_uv_sum[vi], 1.f / nf);
          const scene::Vec2 ru =
              detail::scale_uv(r_uv_sum[vi], 1.f / static_cast<float>(r_cnt[vi]));
          nuv = detail::scale_uv(
              detail::add_uv(detail::add_uv(fu, detail::scale_uv(ru, 2.f)),
                             detail::scale_uv(cur.uvs[vi], nf - 3.f)),
              1.f / nf);
        }
      }
      new_v[vi] = np;
      if (use_uv)
        new_uv[vi] = nuv;
      v_err[vi] = length(np - p);
    }

    // Decide which faces need refinement based on flatness/curvature displacement.
    std::vector<uint8_t> refine_face(n_f, 0);
    size_t refined_count = 0;
    float max_err = 0.f;
    for (size_t fi = 0; fi < n_f; ++fi) {
      const auto &face = cur.faces[fi];
      const size_t k = face.size();
      float face_err = 0.f;
      for (size_t i = 0; i < k; ++i) {
        const uint32_t a = face[i];
        const uint32_t b = face[(i + 1) % k];
        face_err = max(face_err, v_err[a]);
        const auto &ei = edges.at(detail::edge_key(a, b));
        const V mid = (cur.positions[a] + cur.positions[b]) * 0.5f;
        face_err = max(face_err, length(ei.cc_point - mid));
        // Also measure normal bend across interior edges for high-curvature creases.
        if (ei.adj_count == 2) {
          const float edge_len = length(cur.positions[b] - cur.positions[a]);
          const float bend =
              1.f - std::clamp(dot(face_nrms[ei.adj_faces[0]], face_nrms[ei.adj_faces[1]]), -1.f, 1.f);
          face_err = max(face_err, edge_len * bend * 0.5f);
        }
      }
      max_err = max(max_err, face_err);
      if (face_err > flatness_eps) {
        refine_face[fi] = 1;
        ++refined_count;
      }
    }

    stats.max_error = max_err;
    if (refined_count == 0)
      break;

    // Emit updated mesh: vertices adjacent to any refined face move to Catmull-Clark positions
    // (unrefined flat vertices stay pinned to avoid warping flat neighbors).
    std::vector<uint8_t> vert_in_refined(n_v, 0);
    std::unordered_map<uint64_t, uint32_t> split_edge_vert;
    for (size_t fi = 0; fi < n_f; ++fi) {
      if (!refine_face[fi])
        continue;
      for (uint32_t vi : cur.faces[fi])
        vert_in_refined[vi] = 1;
    }

    PolyMesh next;
    next.positions = cur.positions;
    if (use_uv)
      next.uvs = cur.uvs;
    for (size_t vi = 0; vi < n_v; ++vi) {
      if (vert_in_refined[vi]) {
        next.positions[vi] = new_v[vi];
        if (use_uv)
          next.uvs[vi] = new_uv[vi];
      }
    }

    // Create edge vertices for every edge belonging to a refined face.
    for (auto &[key, ei] : edges) {
      bool touches_refined = false;
      for (uint32_t c = 0; c < ei.adj_count; ++c) {
        if (refine_face[ei.adj_faces[c]])
          touches_refined = true;
      }
      if (!touches_refined)
        continue;
      const uint32_t ev = static_cast<uint32_t>(next.positions.size());
      next.positions.push_back(ei.cc_point);
      if (use_uv)
        next.uvs.push_back(ei.cc_uv);
      split_edge_vert[key] = ev;
    }

    for (size_t fi = 0; fi < n_f; ++fi) {
      const auto &face = cur.faces[fi];
      const size_t k = face.size();
      const Kind kind = fi < cur.face_kinds.size() ? cur.face_kinds[fi] : Solid;
      if (refine_face[fi]) {
        const uint32_t fv = static_cast<uint32_t>(next.positions.size());
        next.positions.push_back(face_pts[fi]);
        if (use_uv)
          next.uvs.push_back(face_uvs[fi]);
        for (size_t i = 0; i < k; ++i) {
          const uint32_t curr = face[i];
          const uint32_t next_v = face[(i + 1) % k];
          const uint32_t prev_v = face[(i + k - 1) % k];
          const uint32_t e_next = split_edge_vert.at(detail::edge_key(curr, next_v));
          const uint32_t e_prev = split_edge_vert.at(detail::edge_key(prev_v, curr));
          next.faces.push_back({curr, e_next, fv, e_prev});
          next.face_kinds.push_back(kind);
        }
      } else {
        // Stitch any split neighbor edges directly into the unrefined polygon (zero T-junctions).
        std::vector<uint32_t> stitched;
        stitched.reserve(k * 2);
        for (size_t i = 0; i < k; ++i) {
          const uint32_t curr = face[i];
          const uint32_t next_v = face[(i + 1) % k];
          stitched.push_back(curr);
          if (auto it = split_edge_vert.find(detail::edge_key(curr, next_v));
              it != split_edge_vert.end()) {
            stitched.push_back(it->second);
          }
        }
        next.faces.push_back(std::move(stitched));
        next.face_kinds.push_back(kind);
      }
    }

    cur = std::move(next);
    stats.levels_run = lvl + 1;
    stats.refined_faces_last_pass = refined_count;
  }

  stats.output_faces = cur.faces.size();
  if (stats_out)
    *stats_out = stats;
  return cur;
}

} // namespace prisma::deform
