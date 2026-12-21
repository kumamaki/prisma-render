#pragma once
#include "gpu_abi.hpp"
#include "math.hpp"
#include "mesh.hpp"
#include "scene_ir.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>
#if defined(__SSE2__)
#include <emmintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace prisma::accel {

inline constexpr float kInfinity = 1.e20f;
inline constexpr float kHitMiss = 1.e15f;
inline constexpr int kSahBuckets = 12;
inline constexpr int kMaxBvhDepth = 48;
inline constexpr int kMaxStackSize = 64;
inline constexpr float kDefaultSahRebuildThreshold = 1.35f;
inline constexpr float kSahTraversalCost = 1.0f;
inline constexpr float kSahIntersectCost = 1.0f;

inline float upper3x3_det(const scene::Mat4 &m) {
  const float a00 = m.at(0, 0), a01 = m.at(0, 1), a02 = m.at(0, 2);
  const float a10 = m.at(1, 0), a11 = m.at(1, 1), a12 = m.at(1, 2);
  const float a20 = m.at(2, 0), a21 = m.at(2, 1), a22 = m.at(2, 2);
  return a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) +
         a02 * (a10 * a21 - a11 * a20);
}

inline bool boxes_equal(const Box &a, const Box &b) {
  return a.lo.x == b.lo.x && a.lo.y == b.lo.y && a.lo.z == b.lo.z && a.hi.x == b.hi.x &&
         a.hi.y == b.hi.y && a.hi.z == b.hi.z;
}

inline Box transform_box(const Box &local, const scene::Mat4 &transform) {
  Box out;
  for (int i = 0; i < 8; ++i) {
    V corner{(i & 1) ? local.hi.x : local.lo.x, (i & 2) ? local.hi.y : local.lo.y,
             (i & 4) ? local.hi.z : local.lo.z};
    out.add(transform.transform_point(corner));
  }
  return out;
}

inline float safe_rcp(float x) {
  return std::abs(x) > 1e-18f ? (1.f / x) : std::copysign(1e18f, x);
}

// ---------- BLAS (wraps prisma::Mesh without copying triangles) ----------

class Blas {
  std::shared_ptr<const Mesh> mesh_;
  std::shared_ptr<Mesh> mutable_mesh_;
  scene::GeometryId geometry_id_ = scene::kInvalidId;
  scene::Version version_ = 1;
  Box local_bounds_{};
  size_t unique_triangles_ = 0;
  bool built_ = false;

  void cache_bounds_from_mesh() {
    if (!mesh_) {
      local_bounds_ = {};
      unique_triangles_ = 0;
      built_ = false;
      return;
    }
    unique_triangles_ = mesh_->faces.size();
    if (unique_triangles_ == 0) {
      local_bounds_ = {};
      built_ = false;
      return;
    }
    local_bounds_ = mesh_->bounds();
    built_ = true;
  }

public:
  Blas() = default;

  explicit Blas(std::shared_ptr<const Mesh> mesh, scene::GeometryId id = scene::kInvalidId,
                scene::Version version = 1)
      : mesh_(std::move(mesh)), geometry_id_(id), version_(version) {
    if (mesh_ && !mesh_->faces.empty()) {
      unique_triangles_ = mesh_->faces.size();
      try {
        local_bounds_ = mesh_->bounds();
        built_ = true;
      } catch (const std::logic_error &) {
        built_ = false;
      }
    }
  }

  explicit Blas(std::shared_ptr<Mesh> mesh, scene::GeometryId id = scene::kInvalidId,
                scene::Version version = 1)
      : mesh_(mesh), mutable_mesh_(std::move(mesh)), geometry_id_(id), version_(version) {
    if (mesh_ && !mesh_->faces.empty()) {
      unique_triangles_ = mesh_->faces.size();
      try {
        local_bounds_ = mesh_->bounds();
        built_ = true;
      } catch (const std::logic_error &) {
        built_ = false;
      }
    }
  }

  void attach(std::shared_ptr<const Mesh> mesh, scene::GeometryId id = scene::kInvalidId,
              scene::Version version = 1) {
    mesh_ = std::move(mesh);
    mutable_mesh_.reset();
    geometry_id_ = id;
    version_ = version;
    built_ = false;
    unique_triangles_ = mesh_ ? mesh_->faces.size() : 0;
    if (mesh_ && !mesh_->faces.empty()) {
      try {
        local_bounds_ = mesh_->bounds();
        built_ = true;
      } catch (const std::logic_error &) {
        built_ = false;
      }
    } else {
      local_bounds_ = {};
    }
  }

  void attach(std::shared_ptr<Mesh> mesh, scene::GeometryId id = scene::kInvalidId,
              scene::Version version = 1) {
    mesh_ = mesh;
    mutable_mesh_ = std::move(mesh);
    geometry_id_ = id;
    version_ = version;
    built_ = false;
    unique_triangles_ = mesh_ ? mesh_->faces.size() : 0;
    if (mesh_ && !mesh_->faces.empty()) {
      try {
        local_bounds_ = mesh_->bounds();
        built_ = true;
      } catch (const std::logic_error &) {
        built_ = false;
      }
    } else {
      local_bounds_ = {};
    }
  }

  // Builds the underlying BVH in-place when mutable, or validates and caches bounds when const.
  void build() {
    if (!mesh_)
      throw std::logic_error("cannot build Blas with null mesh");
    if (mutable_mesh_) {
      if (!mutable_mesh_->faces.empty())
        mutable_mesh_->build();
    } else if (!mesh_->faces.empty()) {
      // Throws std::logic_error if the const mesh was not built beforehand.
      (void)mesh_->bounds();
    }
    cache_bounds_from_mesh();
  }

  // Refits the underlying BVH in-place without copying triangles when mutable,
  // or refreshes cached bounds if the caller already refit the const mesh externally.
  void refit() {
    if (!mesh_)
      throw std::logic_error("cannot refit Blas with null mesh");
    if (mutable_mesh_) {
      if (!mutable_mesh_->faces.empty())
        mutable_mesh_->refit();
    }
    cache_bounds_from_mesh();
  }

  bool is_built() const { return built_; }
  bool empty() const { return !mesh_ || unique_triangles_ == 0; }
  const std::shared_ptr<const Mesh> &mesh() const { return mesh_; }
  scene::GeometryId geometry_id() const { return geometry_id_; }
  scene::Version version() const { return version_; }
  void set_version(scene::Version version) { version_ = version; }
  const Box &local_bounds() const { return local_bounds_; }
  size_t unique_triangles() const { return unique_triangles_; }
  bool has(Kind kind) const { return built_ && mesh_ && mesh_->has(kind); }

  template <bool any = false>
  Hit trace(const Ray &local_ray, uint32_t kind_select = visible, float tmax = kHitMiss) const {
    if (!built_ || !mesh_)
      return Hit{tmax};
    return mesh_->trace<any>(local_ray, kind_select, tmax);
  }

  V geometric_normal(Hit h) const { return mesh_->geometricNormal(h); }
  V normal(Hit h) const { return mesh_->normal(h); }

  std::vector<Node> linear_nodes() const {
    if (!built_ || !mesh_)
      return {};
    return mesh_->linearNodes();
  }

  abi::GpuBvhHeader pack_header(uint32_t node_offset = 0, uint32_t node_count = 0,
                                uint32_t prim_offset = 0) const {
    return abi::pack_bvh_header(local_bounds_, /*level=*/0u, geometry_id_, node_offset, node_count,
                                prim_offset, static_cast<uint32_t>(unique_triangles_), version_);
  }
};

// ---------- TLAS Sync / Hit / Options ----------

enum class SyncMode : uint8_t { Reuse = 0, Refit = 1, Rebuild = 2 };

inline const char *sync_mode_name(SyncMode mode) {
  switch (mode) {
  case SyncMode::Reuse:
    return "Reuse";
  case SyncMode::Refit:
    return "Refit";
  case SyncMode::Rebuild:
    return "Rebuild";
  }
  return "Unknown";
}

struct SyncOptions {
  float sah_rebuild_threshold = kDefaultSahRebuildThreshold;
  bool force_rebuild = false;
};

struct SyncStats {
  SyncMode mode = SyncMode::Reuse;
  size_t updated_instances = 0;
  size_t refitted_nodes = 0;
  float sah_cost = 0.f;
  float baseline_sah_cost = 0.f;
  float sah_ratio = 1.f;
  float pre_rebuild_sah_ratio = 1.f;
  size_t unique_triangles = 0;
  size_t instanced_triangles = 0;
};

struct InstanceHit {
  float t = kHitMiss;
  float u = 0.f;
  float v = 0.f;
  int face_id = -1;
  scene::InstanceId instance_id = scene::kInvalidId;
  scene::GeometryId geometry_id = scene::kInvalidId;
  scene::MaterialId material_id = scene::kInvalidId;
  uint32_t instance_index = 0;
  V world_pos{};
  V world_normal{};
  V geo_normal{};
  bool mirrored = false;

  explicit operator bool() const { return instance_id != scene::kInvalidId && face_id >= 0; }
};

// ---------- TLAS (12-bucket SAH BVH over transformed instance AABBs) ----------

class Tlas {
  struct Link {
    int32_t index = 0; // >= 0: branch index, < 0: ~leaf index
    uint32_t mask = 0; // bitwise OR of visible instance ray_masks in subtree
  };

  struct alignas(64) Branch {
    // Per axis: {child0.lo, child1.lo, child0.hi, child1.hi}.
    float slab[3][4]{};
    Link child[2]{};
  };

  struct Leaf {
    Box box{};
    int32_t first = 0;
    int32_t count = 0;
    uint32_t mask = 0;
    int32_t visible_count = 0;
  };

  struct BuildNode {
    Box box{};
    int32_t first = 0;
    int32_t count = 0;
    uint32_t mask = 0;
  };

  struct InstanceEntry {
    scene::InstanceId instance_id = scene::kInvalidId;
    scene::GeometryId geometry_id = scene::kInvalidId;
    scene::MaterialId material_id = scene::kInvalidId;
    uint32_t blas_index = 0;
    uint32_t ray_mask = 0xFFFFFFFFu;
    bool visible = true;
    bool mirrored = false;
    scene::Version version = 0;
    scene::Mat4 transform = scene::Mat4::identity();
    scene::Mat4 inverse_transform = scene::Mat4::identity();
    scene::Mat4 normal_matrix = scene::Mat4::identity();
    scene::Mat4 prev_transform = scene::Mat4::identity();
    scene::SkeletonId skeleton_id = scene::kInvalidId;
    Box world_bounds{};
    V center{};
  };

  struct Slabs {
    V origin, inv;
    std::array<float, 2> near(const Branch &b) const {
#if defined(__SSE2__)
      auto axis = [&](int k) {
        __m128 v = _mm_load_ps(b.slab[k]);
        if (inv[k] < 0.f)
          v = _mm_shuffle_ps(v, v, _MM_SHUFFLE(1, 0, 3, 2));
        return _mm_mul_ps(_mm_sub_ps(v, _mm_set1_ps(origin[k])),
                          _mm_set_ps(-inv[k], -inv[k], inv[k], inv[k]));
      };
      auto d = _mm_max_ps(_mm_max_ps(axis(0), axis(1)), axis(2));
      auto lo = _mm_max_ps(d, _mm_setzero_ps());
      auto hi = _mm_sub_ps(_mm_setzero_ps(), _mm_movehl_ps(d, d));
      auto hit = _mm_cmple_ps(lo, hi);
      auto dist = _mm_or_ps(_mm_and_ps(hit, lo), _mm_andnot_ps(hit, _mm_set1_ps(kInfinity)));
      return {_mm_cvtss_f32(dist), _mm_cvtss_f32(_mm_shuffle_ps(dist, dist, 0x55))};
#elif defined(__ARM_NEON)
      auto axis = [&](int k) {
        return vmulq_n_f32(vsubq_f32(vld1q_f32(b.slab[k]), vdupq_n_f32(origin[k])), inv[k]);
      };
      auto lower = [](float32x4_t x) { return vmin_f32(vget_low_f32(x), vget_high_f32(x)); };
      auto upper = [](float32x4_t x) { return vmax_f32(vget_low_f32(x), vget_high_f32(x)); };
      auto x = axis(0), y = axis(1), z = axis(2);
      auto lo = vmax_f32(vdup_n_f32(0.f), vmax_f32(lower(x), vmax_f32(lower(y), lower(z))));
      auto hi = vmin_f32(upper(x), vmin_f32(upper(y), upper(z)));
      auto d = vbsl_f32(vcle_f32(lo, hi), lo, vdup_n_f32(kInfinity));
      return {vget_lane_f32(d, 0), vget_lane_f32(d, 1)};
#else
      std::array<float, 2> distance{};
      for (int j = 0; j < 2; ++j) {
        float lo = 0.f, hi = kInfinity;
        for (int k = 0; k < 3; ++k) {
          float a = (b.slab[k][j] - origin[k]) * inv[k];
          float c = (b.slab[k][j + 2] - origin[k]) * inv[k];
          lo = max(lo, min(a, c));
          hi = min(hi, max(a, c));
        }
        distance[j] = lo <= hi ? lo : kInfinity;
      }
      return distance;
#endif
    }
  };

  struct GeoCache {
    uint32_t blas_index = 0;
    const Mesh *mesh_ptr = nullptr;
    scene::Version version = 0;
    Box local_bounds{};
  };

  std::vector<Blas> blases_;
  std::unordered_map<scene::GeometryId, GeoCache> geo_cache_;
  std::vector<InstanceEntry> instances_;
  std::unordered_map<scene::InstanceId, uint32_t> inst_slot_;

  std::vector<Branch> branches_;
  std::vector<Box> branch_bounds_;
  std::vector<int32_t> branch_parent_;
  std::vector<uint8_t> branch_slot_;
  std::vector<uint32_t> branch_mask_;

  std::vector<Leaf> leaves_;
  std::vector<int32_t> leaf_parent_;
  std::vector<uint8_t> leaf_slot_;
  std::vector<uint32_t> inst_to_leaf_;

  BuildNode root_{};
  Link root_link_{};
  bool built_ = false;
  scene::Version version_ = 0;
  scene::Version last_scene_version_ = 0;

  double sah_branch_area_sum_ = 0.0;
  double sah_leaf_weighted_area_sum_ = 0.0;
  float baseline_sah_cost_ = 0.f;
  float sah_rebuild_threshold_ = kDefaultSahRebuildThreshold;

  size_t unique_triangles_ = 0;
  size_t instanced_triangles_ = 0;

  static void set_children(Branch &branch, const BuildNode &a, const BuildNode &b) {
    for (int k = 0; k < 3; ++k) {
      branch.slab[k][0] = a.box.lo[k];
      branch.slab[k][1] = b.box.lo[k];
      branch.slab[k][2] = a.box.hi[k];
      branch.slab[k][3] = b.box.hi[k];
    }
    branch.child[0] = {a.count ? ~a.first : a.first, a.mask};
    branch.child[1] = {b.count ? ~b.first : b.first, b.mask};
  }

  static void update_branch_child(Branch &branch, uint8_t side, const Box &box, uint32_t mask) {
    for (int k = 0; k < 3; ++k) {
      branch.slab[k][side] = box.lo[k];
      branch.slab[k][side + 2] = box.hi[k];
    }
    branch.child[side].mask = mask;
  }

  void recompute_triangle_totals() {
    size_t unique = 0;
    for (const auto &b : blases_)
      unique += b.unique_triangles();
    size_t instanced = 0;
    for (const auto &inst : instances_) {
      if (!inst.visible)
        continue;
      instanced += blases_[inst.blas_index].unique_triangles();
    }
    unique_triangles_ = unique;
    instanced_triangles_ = instanced;
  }

  void recompute_sah_sums() {
    double branch_sum = 0.0;
    for (const auto &b : branch_bounds_)
      branch_sum += static_cast<double>(b.area());
    double leaf_sum = 0.0;
    for (const auto &l : leaves_)
      leaf_sum += static_cast<double>(l.visible_count) * static_cast<double>(l.box.area());
    sah_branch_area_sum_ = branch_sum;
    sah_leaf_weighted_area_sum_ = leaf_sum;
  }

  double compute_sah_cost_raw() const {
    if (!built_ || instances_.empty())
      return 0.0;
    const double root_area = static_cast<double>(root_.box.area());
    if (root_area <= 1e-12)
      return 0.0;
    return (kSahTraversalCost * sah_branch_area_sum_ +
            kSahIntersectCost * sah_leaf_weighted_area_sum_) /
           root_area;
  }

  BuildNode split(std::vector<uint32_t> &order, int32_t from, int32_t to, int32_t depth,
                  int32_t parent, uint8_t side) {
    Box bounds, centers;
    uint32_t mask = 0;
    int32_t visible_count = 0;
    for (int32_t i = from; i < to; ++i) {
      const auto &inst = instances_[order[i]];
      bounds.add(inst.world_bounds);
      centers.add(inst.center);
      if (inst.visible) {
        mask |= inst.ray_mask;
        ++visible_count;
      }
    }

    auto make_leaf = [&]() -> BuildNode {
      int32_t leaf_idx = static_cast<int32_t>(leaves_.size());
      leaves_.push_back({bounds, from, to - from, mask, visible_count});
      leaf_parent_.push_back(parent);
      leaf_slot_.push_back(side);
      for (int32_t i = from; i < to; ++i)
        inst_to_leaf_[order[i]] = static_cast<uint32_t>(leaf_idx);
      return {bounds, leaf_idx, to - from, mask};
    };

    const int32_t count = to - from;
    if (count <= 1 || depth >= kMaxBvhDepth)
      return make_leaf();

    float best_cost = std::numeric_limits<float>::max();
    int axis = -1;
    int pivot = 0;
    float scale = 0.f;

    for (int k = 0; k < 3; ++k) {
      float size = centers.hi[k] - centers.lo[k];
      if (size < 1.e-7f)
        continue;
      float s = static_cast<float>(kSahBuckets) / size;
      Box boxes[kSahBuckets], left;
      int counts[kSahBuckets] = {};
      float prefix[kSahBuckets];
      for (int32_t i = from; i < to; ++i) {
        const auto &inst = instances_[order[i]];
        int j = min(kSahBuckets - 1, max(0, int((inst.center[k] - centers.lo[k]) * s)));
        boxes[j].add(inst.world_bounds);
        counts[j]++;
      }
      int n = 0;
      for (int j = 0; j < kSahBuckets; ++j) {
        left.add(boxes[j]);
        n += counts[j];
        prefix[j] = static_cast<float>(n) * left.area();
      }
      Box right;
      n = 0;
      for (int j = kSahBuckets - 1; j > 0; --j) {
        right.add(boxes[j]);
        n += counts[j];
        float trial = prefix[j - 1] + static_cast<float>(n) * right.area();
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
                           return (instances_[idx].center[axis] - centers.lo[axis]) * scale <
                                  pivot;
                         }) -
          order.begin());
    }
    if (mid == from || mid == to) {
      // Fallback median split guarantees crisp 1-instance leaves even for coincident centers.
      mid = from + count / 2;
      int split_axis = 0;
      V ext = bounds.hi - bounds.lo;
      if (ext.y > ext.x && ext.y >= ext.z)
        split_axis = 1;
      else if (ext.z > ext.x && ext.z > ext.y)
        split_axis = 2;
      std::nth_element(order.begin() + from, order.begin() + mid, order.begin() + to,
                       [&](uint32_t a, uint32_t b) {
                         return instances_[a].center[split_axis] <
                                instances_[b].center[split_axis];
                       });
    }

    int32_t branch_idx = static_cast<int32_t>(branches_.size());
    branches_.emplace_back();
    branch_bounds_.emplace_back();
    branch_parent_.push_back(parent);
    branch_slot_.push_back(side);
    branch_mask_.push_back(mask);

    BuildNode a = split(order, from, mid, depth + 1, branch_idx, 0);
    BuildNode b = split(order, mid, to, depth + 1, branch_idx, 1);
    set_children(branches_[branch_idx], a, b);
    branch_bounds_[branch_idx] = bounds;
    branch_mask_[branch_idx] = a.mask | b.mask;
    return {bounds, branch_idx, 0, a.mask | b.mask};
  }

  void rebuild_bvh() {
    branches_.clear();
    branch_bounds_.clear();
    branch_parent_.clear();
    branch_slot_.clear();
    branch_mask_.clear();
    leaves_.clear();
    leaf_parent_.clear();
    leaf_slot_.clear();
    inst_to_leaf_.assign(instances_.size(), 0u);

    if (instances_.empty()) {
      root_ = {};
      root_link_ = {};
      sah_branch_area_sum_ = 0.0;
      sah_leaf_weighted_area_sum_ = 0.0;
      baseline_sah_cost_ = 0.f;
      recompute_triangle_totals();
      built_ = true;
      ++version_;
      return;
    }

    branches_.reserve(instances_.size());
    branch_bounds_.reserve(instances_.size());
    branch_parent_.reserve(instances_.size());
    branch_slot_.reserve(instances_.size());
    branch_mask_.reserve(instances_.size());
    leaves_.reserve(instances_.size());
    leaf_parent_.reserve(instances_.size());
    leaf_slot_.reserve(instances_.size());

    std::vector<uint32_t> order(instances_.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(instances_.size()); ++i)
      order[i] = i;

    root_ = split(order, 0, static_cast<int32_t>(order.size()), 0, -1, 0);

    // Reorder instances to match leaf index spans so leaf.first..first+count is contiguous.
    std::vector<InstanceEntry> reordered;
    reordered.reserve(instances_.size());
    inst_slot_.clear();
    inst_slot_.reserve(instances_.size());
    for (uint32_t new_i = 0; new_i < static_cast<uint32_t>(order.size()); ++new_i) {
      reordered.push_back(std::move(instances_[order[new_i]]));
      inst_slot_[reordered.back().instance_id] = new_i;
    }
    instances_ = std::move(reordered);

    // Refresh inst_to_leaf_ in the new contiguous instance layout.
    for (uint32_t l = 0; l < static_cast<uint32_t>(leaves_.size()); ++l) {
      const auto &leaf = leaves_[l];
      for (int32_t j = leaf.first; j < leaf.first + leaf.count; ++j)
        inst_to_leaf_[j] = l;
    }

    root_link_ = {root_.count ? ~root_.first : root_.first, root_.mask};
    built_ = true;
    recompute_triangle_totals();
    recompute_sah_sums();
    baseline_sah_cost_ = static_cast<float>(compute_sah_cost_raw());
    ++version_;
  }

  size_t refit_leaf_and_ancestors(uint32_t leaf_idx) {
    auto &leaf = leaves_[leaf_idx];
    const Box old_box = leaf.box;
    const uint32_t old_mask = leaf.mask;
    const int32_t old_vis = leaf.visible_count;

    Box new_box;
    uint32_t new_mask = 0;
    int32_t new_vis = 0;
    for (int32_t j = leaf.first; j < leaf.first + leaf.count; ++j) {
      const auto &inst = instances_[j];
      new_box.add(inst.world_bounds);
      if (inst.visible) {
        new_mask |= inst.ray_mask;
        ++new_vis;
      }
    }

    sah_leaf_weighted_area_sum_ +=
        static_cast<double>(new_vis) * static_cast<double>(new_box.area()) -
        static_cast<double>(old_vis) * static_cast<double>(old_box.area());
    leaf.box = new_box;
    leaf.mask = new_mask;
    leaf.visible_count = new_vis;

    if (boxes_equal(new_box, old_box) && new_mask == old_mask && new_vis == old_vis)
      return 0;

    size_t touched = 1;
    int32_t parent = leaf_parent_[leaf_idx];
    uint8_t side = leaf_slot_[leaf_idx];
    Box child_box = new_box;
    uint32_t child_mask = new_mask;

    while (parent >= 0) {
      auto &br = branches_[parent];
      const Box prev_branch_box = branch_bounds_[parent];
      const uint32_t prev_branch_mask = branch_mask_[parent];

      update_branch_child(br, side, child_box, child_mask);

      Box merged;
      merged.lo.x = min(br.slab[0][0], br.slab[0][1]);
      merged.lo.y = min(br.slab[1][0], br.slab[1][1]);
      merged.lo.z = min(br.slab[2][0], br.slab[2][1]);
      merged.hi.x = max(br.slab[0][2], br.slab[0][3]);
      merged.hi.y = max(br.slab[1][2], br.slab[1][3]);
      merged.hi.z = max(br.slab[2][2], br.slab[2][3]);
      const uint32_t merged_mask = br.child[0].mask | br.child[1].mask;

      if (boxes_equal(merged, prev_branch_box) && merged_mask == prev_branch_mask)
        break;

      sah_branch_area_sum_ +=
          static_cast<double>(merged.area()) - static_cast<double>(prev_branch_box.area());
      branch_bounds_[parent] = merged;
      branch_mask_[parent] = merged_mask;
      ++touched;

      side = branch_slot_[parent];
      parent = branch_parent_[parent];
      child_box = merged;
      child_mask = merged_mask;
    }

    if (parent < 0) {
      root_.box = child_box;
      root_.mask = child_mask;
      root_link_.mask = child_mask;
    }
    return touched;
  }

  void refresh_blases(const scene::Scene &scene,
                      std::vector<bool> &geometry_bounds_changed) {
    blases_.clear();
    geo_cache_.clear();
    geometry_bounds_changed.clear();
    blases_.reserve(scene.geometries().size());
    geo_cache_.reserve(scene.geometries().size());
    for (const auto &geo : scene.geometries()) {
      if (geo.type != scene::GeometryType::TriangleMesh || !geo.mesh)
        continue;
      uint32_t idx = static_cast<uint32_t>(blases_.size());
      Blas blas(geo.mesh, geo.id, geo.version);
      if (!blas.is_built() && !geo.mesh->faces.empty()) {
        blas.build();
      }
      Box local = blas.local_bounds();
      geo_cache_.emplace(geo.id, GeoCache{idx, geo.mesh.get(), geo.version, local});
      blases_.push_back(std::move(blas));
    }
    geometry_bounds_changed.assign(blases_.size(), false);
  }

  bool can_keep_topology(const scene::Scene &scene, std::vector<bool> &blas_changed,
                         bool &geo_topology_changed) {
    geo_topology_changed = false;
    blas_changed.assign(blases_.size(), false);

    // Check geometry additions, removals, or mesh pointer swaps.
    size_t valid_geo_count = 0;
    for (const auto &geo : scene.geometries()) {
      if (geo.type != scene::GeometryType::TriangleMesh || !geo.mesh)
        continue;
      ++valid_geo_count;
      auto it = geo_cache_.find(geo.id);
      if (it == geo_cache_.end() || it->second.mesh_ptr != geo.mesh.get()) {
        geo_topology_changed = true;
        return false;
      }
      auto &cache = it->second;
      if (cache.version != geo.version) {
        Blas &blas = blases_[cache.blas_index];
        if (!geo.mesh->faces.empty()) {
          if (!blas.is_built()) {
            blas.build();
          } else {
            blas.refit();
          }
        }
        cache.version = geo.version;
        blas.set_version(geo.version);
        if (!boxes_equal(cache.local_bounds, blas.local_bounds())) {
          cache.local_bounds = blas.local_bounds();
          blas_changed[cache.blas_index] = true;
        }
      }
    }
    if (valid_geo_count != geo_cache_.size()) {
      geo_topology_changed = true;
      return false;
    }

    // Check instance count and id/geometry topology.
    if (scene.instances().size() != instances_.size())
      return false;
    for (const auto &inst : scene.instances()) {
      auto it = inst_slot_.find(inst.id);
      if (it == inst_slot_.end())
        return false;
      if (instances_[it->second].geometry_id != inst.geometry_id)
        return false;
    }
    return true;
  }

  void full_build_from_scene(const scene::Scene &scene) {
    std::vector<bool> unused;
    refresh_blases(scene, unused);

    instances_.clear();
    instances_.reserve(scene.instances().size());
    inst_slot_.clear();
    inst_slot_.reserve(scene.instances().size());

    for (const auto &inst : scene.instances()) {
      auto git = geo_cache_.find(inst.geometry_id);
      if (git == geo_cache_.end())
        continue;
      const auto &cache = git->second;
      const Box world = transform_box(cache.local_bounds, inst.transform);
      InstanceEntry entry;
      entry.instance_id = inst.id;
      entry.geometry_id = inst.geometry_id;
      entry.material_id = inst.material_id;
      entry.blas_index = cache.blas_index;
      entry.ray_mask = inst.ray_mask;
      entry.visible = inst.visible;
      entry.mirrored = upper3x3_det(inst.transform) < 0.f;
      entry.version = inst.version;
      entry.transform = inst.transform;
      entry.inverse_transform = inst.inverse_transform;
      entry.normal_matrix = inst.normal_matrix;
      entry.prev_transform = inst.prev_transform;
      entry.skeleton_id = inst.skeleton_id;
      entry.world_bounds = world;
      entry.center = (world.lo + world.hi) * 0.5f;
      instances_.push_back(entry);
    }

    rebuild_bvh();
    last_scene_version_ = scene.version();
  }

  void finalize_hit(const Ray &world_ray, uint32_t inst_index, const Hit &local_hit,
                    InstanceHit &out) const {
    const auto &inst = instances_[inst_index];
    const auto &blas = blases_[inst.blas_index];
    const V local_geo_n = blas.geometric_normal(local_hit);
    const V local_shd_n = blas.normal(local_hit);
    out.t = local_hit.t;
    out.u = local_hit.u;
    out.v = local_hit.v;
    out.face_id = local_hit.id;
    out.instance_id = inst.instance_id;
    out.geometry_id = inst.geometry_id;
    out.material_id = inst.material_id;
    out.instance_index = inst_index;
    out.world_pos = world_ray.at(local_hit.t);
    out.geo_normal = unit(inst.normal_matrix.transform_vector(local_geo_n));
    out.world_normal = unit(inst.normal_matrix.transform_vector(local_shd_n));
    out.mirrored = inst.mirrored;
  }

public:
  Tlas() = default;

  void set_sah_rebuild_threshold(float threshold) { sah_rebuild_threshold_ = threshold; }
  float sah_rebuild_threshold() const { return sah_rebuild_threshold_; }

  bool is_built() const { return built_; }
  scene::Version version() const { return version_; }
  size_t blas_count() const { return blases_.size(); }
  size_t instance_count() const { return instances_.size(); }
  size_t branch_count() const { return branches_.size(); }
  size_t leaf_count() const { return leaves_.size(); }
  size_t node_count() const { return branches_.size() + leaves_.size(); }
  size_t unique_triangles() const { return unique_triangles_; }
  size_t instanced_triangles() const { return instanced_triangles_; }
  const Box &bounds() const { return root_.box; }

  float sah_cost() const { return static_cast<float>(compute_sah_cost_raw()); }
  float baseline_sah_cost() const { return baseline_sah_cost_; }
  float sah_ratio() const {
    if (baseline_sah_cost_ <= 1e-12f)
      return 1.f;
    return sah_cost() / baseline_sah_cost_;
  }

  const Blas *find_blas(scene::GeometryId id) const {
    auto it = geo_cache_.find(id);
    return it == geo_cache_.end() ? nullptr : &blases_[it->second.blas_index];
  }

  // Synchronizes TLAS with scene: chooses Reuse, selective Refit, or Rebuild.
  SyncStats sync(const scene::Scene &scene, const SyncOptions &options = {}) {
    const float threshold = options.sah_rebuild_threshold;
    SyncStats stats;

    if (!built_ || options.force_rebuild) {
      full_build_from_scene(scene);
      stats.mode = SyncMode::Rebuild;
      stats.updated_instances = instances_.size();
      stats.sah_cost = sah_cost();
      stats.baseline_sah_cost = baseline_sah_cost_;
      stats.sah_ratio = 1.f;
      stats.pre_rebuild_sah_ratio = 1.f;
      stats.unique_triangles = unique_triangles_;
      stats.instanced_triangles = instanced_triangles_;
      return stats;
    }

    // Fast Reuse path when scene version and geometry/transform dirty bits are unchanged.
    if (scene.version() == last_scene_version_ &&
        !scene::hasDirty(scene.dirty_mask(), scene::DirtyFlag::Transform) &&
        !scene::hasDirty(scene.dirty_mask(), scene::DirtyFlag::Geometry)) {
      stats.mode = SyncMode::Reuse;
      stats.sah_cost = sah_cost();
      stats.baseline_sah_cost = baseline_sah_cost_;
      stats.sah_ratio = sah_ratio();
      stats.unique_triangles = unique_triangles_;
      stats.instanced_triangles = instanced_triangles_;
      return stats;
    }

    std::vector<bool> blas_bounds_changed;
    bool geo_topology_changed = false;
    if (!can_keep_topology(scene, blas_bounds_changed, geo_topology_changed)) {
      full_build_from_scene(scene);
      stats.mode = SyncMode::Rebuild;
      stats.updated_instances = instances_.size();
      stats.sah_cost = sah_cost();
      stats.baseline_sah_cost = baseline_sah_cost_;
      stats.sah_ratio = 1.f;
      stats.pre_rebuild_sah_ratio = 1.f;
      stats.unique_triangles = unique_triangles_;
      stats.instanced_triangles = instanced_triangles_;
      return stats;
    }

    // Selective refit: collect only instances whose version, state, or geometry bounds changed.
    std::vector<uint32_t> dirty_instances;
    bool material_only_change = false;
    for (const auto &inst : scene.instances()) {
      const uint32_t slot = inst_slot_.at(inst.id);
      auto &entry = instances_[slot];
      const bool geo_changed = blas_bounds_changed[entry.blas_index];
      const bool inst_changed = (inst.version != entry.version) ||
                                (inst.visible != entry.visible) ||
                                (inst.ray_mask != entry.ray_mask);
      if (inst.material_id != entry.material_id) {
        entry.material_id = inst.material_id;
        material_only_change = true;
      }
      if (!geo_changed && !inst_changed)
        continue;

      const Box &local = blases_[entry.blas_index].local_bounds();
      entry.visible = inst.visible;
      entry.ray_mask = inst.ray_mask;
      entry.version = inst.version;
      entry.transform = inst.transform;
      entry.inverse_transform = inst.inverse_transform;
      entry.normal_matrix = inst.normal_matrix;
      entry.prev_transform = inst.prev_transform;
      entry.skeleton_id = inst.skeleton_id;
      entry.mirrored = upper3x3_det(inst.transform) < 0.f;
      entry.world_bounds = transform_box(local, inst.transform);
      entry.center = (entry.world_bounds.lo + entry.world_bounds.hi) * 0.5f;
      dirty_instances.push_back(slot);
    }

    last_scene_version_ = scene.version();

    if (dirty_instances.empty()) {
      stats.mode = SyncMode::Reuse;
      stats.updated_instances = material_only_change ? 1u : 0u;
      stats.sah_cost = sah_cost();
      stats.baseline_sah_cost = baseline_sah_cost_;
      stats.sah_ratio = sah_ratio();
      stats.unique_triangles = unique_triangles_;
      stats.instanced_triangles = instanced_triangles_;
      return stats;
    }

    size_t refitted_nodes = 0;
    for (uint32_t slot : dirty_instances)
      refitted_nodes += refit_leaf_and_ancestors(inst_to_leaf_[slot]);

    recompute_triangle_totals();
    ++version_;

    const float current_ratio = sah_ratio();
    if (threshold > 0.f && baseline_sah_cost_ > 1e-12f && current_ratio > threshold) {
      // SAH degraded beyond threshold: rebuild cleanly to restore traversal efficiency.
      rebuild_bvh();
      stats.mode = SyncMode::Rebuild;
      stats.updated_instances = dirty_instances.size();
      stats.refitted_nodes = refitted_nodes;
      stats.pre_rebuild_sah_ratio = current_ratio;
      stats.sah_cost = sah_cost();
      stats.baseline_sah_cost = baseline_sah_cost_;
      stats.sah_ratio = sah_ratio();
      stats.unique_triangles = unique_triangles_;
      stats.instanced_triangles = instanced_triangles_;
      return stats;
    }

    stats.mode = SyncMode::Refit;
    stats.updated_instances = dirty_instances.size();
    stats.refitted_nodes = refitted_nodes;
    stats.sah_cost = sah_cost();
    stats.baseline_sah_cost = baseline_sah_cost_;
    stats.sah_ratio = current_ratio;
    stats.pre_rebuild_sah_ratio = current_ratio;
    stats.unique_triangles = unique_triangles_;
    stats.instanced_triangles = instanced_triangles_;
    return stats;
  }

  void build(const scene::Scene &scene) {
    SyncOptions opts;
    opts.force_rebuild = true;
    (void)sync(scene, opts);
  }

  // Full non-selective refit across all leaves and branches.
  void refit_all() {
    if (!built_ || instances_.empty())
      return;
    for (uint32_t l = 0; l < static_cast<uint32_t>(leaves_.size()); ++l)
      (void)refit_leaf_and_ancestors(l);
    recompute_sah_sums();
    recompute_triangle_totals();
    ++version_;
  }

  // Closest-hit trace in world space. Transforms ray into object space without normalizing d.
  InstanceHit trace(const Ray &world_ray, uint32_t ray_mask = 0xFFFFFFFFu,
                    uint32_t kind_select = visible, float tmax = kHitMiss) const {
    InstanceHit result;
    result.t = tmax;
    if (!built_ || instances_.empty() || !(root_.mask & ray_mask))
      return result;

    const V inv{safe_inv(world_ray.d.x), safe_inv(world_ray.d.y), safe_inv(world_ray.d.z)};
    if (root_.box.near(world_ray.o, inv, tmax) >= tmax)
      return result;

    struct Entry {
      int32_t node;
      float near;
    };
    Entry stack[kMaxStackSize];
    int top = 0;
    Slabs slabs{world_ray.o, inv};
    stack[top++] = {root_link_.index, 0.f};

    float best_t = tmax;
    uint32_t best_inst = 0;
    Hit best_local;

    while (top) {
      const auto entry = stack[--top];
      if (entry.near >= best_t)
        continue;
      int32_t index = entry.node;
      while (index >= 0) {
        const auto &branch = branches_[index];
        const auto d = slabs.near(branch);
        const bool a = d[0] < best_t && (branch.child[0].mask & ray_mask);
        const bool b = d[1] < best_t && (branch.child[1].mask & ray_mask);
        if (!a && !b)
          break;
        if (a && b) {
          const int first = d[1] < d[0];
          stack[top++] = {branch.child[1 - first].index, d[1 - first]};
          index = branch.child[first].index;
        } else {
          index = branch.child[b].index;
        }
      }
      if (index >= 0)
        continue;
      const auto &leaf = leaves_[~index];
      if (!(leaf.mask & ray_mask))
        continue;
      for (int32_t j = leaf.first; j < leaf.first + leaf.count; ++j) {
        const auto &inst = instances_[j];
        if (!inst.visible || !(inst.ray_mask & ray_mask))
          continue;
        // Keep ray.d unnormalized so hit.t remains in world-space units.
        const Ray local_ray{inst.inverse_transform.transform_point(world_ray.o),
                            inst.inverse_transform.transform_vector(world_ray.d)};
        const Hit h = blases_[inst.blas_index].trace<false>(local_ray, kind_select, best_t);
        if (h.id >= 0 && h.t < best_t) {
          best_t = h.t;
          best_inst = static_cast<uint32_t>(j);
          best_local = h;
        }
      }
    }

    if (best_local.id >= 0)
      finalize_hit(world_ray, best_inst, best_local, result);
    return result;
  }

  // Shadow/occlusion ray query with early-out on the first valid hit.
  bool trace_any(const Ray &world_ray, uint32_t ray_mask = 0xFFFFFFFFu,
                 uint32_t kind_select = visible, float tmax = kHitMiss) const {
    if (!built_ || instances_.empty() || !(root_.mask & ray_mask))
      return false;

    const V inv{safe_inv(world_ray.d.x), safe_inv(world_ray.d.y), safe_inv(world_ray.d.z)};
    if (root_.box.near(world_ray.o, inv, tmax) >= tmax)
      return false;

    struct Entry {
      int32_t node;
      float near;
    };
    Entry stack[kMaxStackSize];
    int top = 0;
    Slabs slabs{world_ray.o, inv};
    stack[top++] = {root_link_.index, 0.f};

    while (top) {
      const auto entry = stack[--top];
      if (entry.near >= tmax)
        continue;
      int32_t index = entry.node;
      while (index >= 0) {
        const auto &branch = branches_[index];
        const auto d = slabs.near(branch);
        const bool a = d[0] < tmax && (branch.child[0].mask & ray_mask);
        const bool b = d[1] < tmax && (branch.child[1].mask & ray_mask);
        if (!a && !b)
          break;
        if (a && b) {
          const int first = d[1] < d[0];
          stack[top++] = {branch.child[1 - first].index, d[1 - first]};
          index = branch.child[first].index;
        } else {
          index = branch.child[b].index;
        }
      }
      if (index >= 0)
        continue;
      const auto &leaf = leaves_[~index];
      if (!(leaf.mask & ray_mask))
        continue;
      for (int32_t j = leaf.first; j < leaf.first + leaf.count; ++j) {
        const auto &inst = instances_[j];
        if (!inst.visible || !(inst.ray_mask & ray_mask))
          continue;
        const Ray local_ray{inst.inverse_transform.transform_point(world_ray.o),
                            inst.inverse_transform.transform_vector(world_ray.d)};
        if (blases_[inst.blas_index].trace<true>(local_ray, kind_select, tmax).id >= 0)
          return true;
      }
    }
    return false;
  }

  // ---------- GPU ABI Packing ----------

  // Exports stackless depth-first TLAS nodes compatible with examples/compute/common.wgsl.
  // Internal node: count == 0, first == skip index. Leaf node: count > 0, first == instance offset.
  std::vector<abi::GpuBvhNode> pack_tlas_nodes() const {
    std::vector<abi::GpuBvhNode> out;
    if (!built_ || instances_.empty())
      return out;
    out.reserve(branches_.size() + leaves_.size());
    auto emit = [&](auto &self, const Box &box, int32_t index) -> void {
      if (index < 0) {
        const auto &leaf = leaves_[~index];
        abi::GpuBvhNode node{};
        node.lo[0] = box.lo.x;
        node.lo[1] = box.lo.y;
        node.lo[2] = box.lo.z;
        node.first = static_cast<uint32_t>(leaf.first);
        node.hi[0] = box.hi.x;
        node.hi[1] = box.hi.y;
        node.hi[2] = box.hi.z;
        node.count = static_cast<uint32_t>(leaf.count);
        out.push_back(node);
        return;
      }
      const size_t pos = out.size();
      abi::GpuBvhNode node{};
      node.lo[0] = box.lo.x;
      node.lo[1] = box.lo.y;
      node.lo[2] = box.lo.z;
      node.first = 0u;
      node.hi[0] = box.hi.x;
      node.hi[1] = box.hi.y;
      node.hi[2] = box.hi.z;
      node.count = 0u;
      out.push_back(node);
      const auto &branch = branches_[index];
      for (int i = 0; i < 2; ++i) {
        Box child_box{V{branch.slab[0][i], branch.slab[1][i], branch.slab[2][i]},
                      V{branch.slab[0][i + 2], branch.slab[1][i + 2], branch.slab[2][i + 2]}};
        self(self, child_box, branch.child[i].index);
      }
      out[pos].first = static_cast<uint32_t>(out.size());
    };
    emit(emit, root_.box, root_link_.index);
    return out;
  }

  // Packs TLAS header with meta[0] == 1 (TLAS level).
  abi::GpuBvhHeader pack_tlas_header(uint32_t node_offset = 0, uint32_t prim_offset = 0,
                                     uint32_t scene_id = 0) const {
    const uint32_t n_nodes =
        (!built_ || instances_.empty()) ? 0u : static_cast<uint32_t>(branches_.size() + leaves_.size());
    return abi::pack_bvh_header(root_.box, /*level=*/1u, scene_id, node_offset, n_nodes,
                                prim_offset, static_cast<uint32_t>(instances_.size()), version_);
  }

  // Packs instances in exact TLAS leaf order so GpuBvhNode::first/count index straight into it.
  std::vector<abi::GpuInstance> pack_instances() const {
    std::vector<abi::GpuInstance> out;
    out.reserve(instances_.size());
    for (const auto &entry : instances_) {
      scene::Instance tmp;
      tmp.id = entry.instance_id;
      tmp.geometry_id = entry.geometry_id;
      tmp.material_id = entry.material_id;
      tmp.transform = entry.transform;
      tmp.inverse_transform = entry.inverse_transform;
      tmp.normal_matrix = entry.normal_matrix;
      tmp.prev_transform = entry.prev_transform;
      tmp.ray_mask = entry.ray_mask;
      tmp.visible = entry.visible;
      tmp.skeleton_id = entry.skeleton_id;
      out.push_back(abi::pack_instance(tmp, entry.blas_index));
    }
    return out;
  }

private:
  static float safe_inv(float x) { return safe_rcp(x); }
};

} // namespace prisma::accel
