// L0 + L1 C++/ATen Core for volta-bf16:
//   - TORCH_LIBRARY(volta_bf16, ...) custom ops + Meta fake impls (torch.compile safe)
//   - TORCH_LIBRARY_IMPL(aten, CUDA, ...) overriding mm, mm.out, addmm, addmm.out,
//     bmm, bmm.out, baddbmm, baddbmm.out with direct at::cuda::<op> passthrough
//   - Direct cublasGemmEx / cublasGemmStridedBatchedEx (16F x 16F -> 32F, CUBLAS_COMPUTE_32F)
//   - N-chunked (and M-chunked) FP32 workspace capping peak scratch memory
//   - Static admission weight cache (weak StorageImpl + version_counter invalidation)
//   - Contraction-axis exponent folding (zero re-quantization of cached W in backward dX)
//   - Small-M (2..32) BF16 x BF16 FP32-FMA skinny GEMM & narrow-dim FP32 SGEMM
//   - Optional Turing sm_75 fused GEMM reuse
#include "volta_bf16_kernels.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/addmm_cuda_dispatch.h>
#include <ATen/ops/baddbmm_cuda_dispatch.h>
#include <ATen/ops/bmm_cuda_dispatch.h>
#include <ATen/ops/mm_cuda_dispatch.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <tuple>
#include <unordered_map>

namespace volta_bf16 {
namespace {

constexpr int64_t kTargetExp = 15;

// ============================================================================
// Runtime configuration & lock-free statistics
// ============================================================================

std::atomic<bool> g_enabled{false};
std::atomic<bool> g_force_all_gpus{false};
// cache_mb: -1 = auto, 0 = disabled, >0 = explicit MiB budget
std::atomic<int64_t> g_cache_mb{-1};
std::atomic<int64_t> g_chunk_mb{128};
std::atomic<int64_t> g_min_m{2};
std::atomic<int64_t> g_skinny_max_m{8};
std::atomic<int64_t> g_narrow_dim{64};
// gemm_mode: 0 = auto, 1 = cublas, 2 = sm75_fused
std::atomic<int64_t> g_gemm_mode{0};

struct Stats {
  std::atomic<int64_t> gemm_tc_calls{0};
  std::atomic<int64_t> gemm_sm75_fused_calls{0};
  std::atomic<int64_t> gemm_skinny_fma_calls{0};
  std::atomic<int64_t> gemm_fp32_narrow_calls{0};
  std::atomic<int64_t> gemm_native_passthrough_calls{0};
  std::atomic<int64_t> bmm_tc_calls{0};
  std::atomic<int64_t> cache_hits{0};
  std::atomic<int64_t> cache_misses{0};
  std::atomic<int64_t> cache_invalidations{0};
  std::atomic<int64_t> cache_folded_hits{0};
  std::atomic<int64_t> ephemeral_hits{0};
  std::atomic<int64_t> n_chunked_calls{0};

  void reset() {
    gemm_tc_calls = 0;
    gemm_sm75_fused_calls = 0;
    gemm_skinny_fma_calls = 0;
    gemm_fp32_narrow_calls = 0;
    gemm_native_passthrough_calls = 0;
    bmm_tc_calls = 0;
    cache_hits = 0;
    cache_misses = 0;
    cache_invalidations = 0;
    cache_folded_hits = 0;
    ephemeral_hits = 0;
    n_chunked_calls = 0;
  }
};

Stats g_stats;

inline bool is_stream_capturing() {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  cudaError_t err = cudaStreamIsCapturing(c10::cuda::getCurrentCUDAStream().stream(), &status);
  return err == cudaSuccess && status != cudaStreamCaptureStatusNone;
}

inline bool device_eligible() {
  if (g_force_all_gpus.load(std::memory_order_relaxed)) return true;
  auto* prop = at::cuda::getCurrentDeviceProperties();
  return prop->major == 7;
}

inline bool get_tensor_version(const at::Tensor& t, uint32_t& ver_out) {
  auto* impl = t.unsafeGetTensorImpl();
  if (!impl) return false;
  const auto& vc = impl->version_counter();
  if (!vc.enabled()) return false;
  ver_out = vc.current_version();
  return true;
}

inline c10::weak_intrusive_ptr<c10::StorageImpl> make_weak_storage(const at::Tensor& t) {
  auto* s = t.storage().unsafeGetStorageImpl();
  auto strong = c10::intrusive_ptr<c10::StorageImpl>::reclaim_copy(s);
  return c10::weak_intrusive_ptr<c10::StorageImpl>(strong);
}

// ============================================================================
// Static Admission Weight Cache + Ephemeral Row Cache
// ============================================================================

struct CacheKey {
  int8_t device;
  uintptr_t storage_impl_ptr;
  int64_t storage_offset;
  int64_t rows;
  int64_t cols;
  int64_t row_stride;

  bool operator==(const CacheKey& o) const {
    return device == o.device && storage_impl_ptr == o.storage_impl_ptr &&
           storage_offset == o.storage_offset && rows == o.rows &&
           cols == o.cols && row_stride == o.row_stride;
  }
};

struct CacheKeyHash {
  size_t operator()(const CacheKey& k) const noexcept {
    size_t h = std::hash<uintptr_t>{}(k.storage_impl_ptr);
    h ^= std::hash<int64_t>{}(k.storage_offset) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(k.rows) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(k.cols) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(k.row_stride) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= static_cast<size_t>(k.device) << 1;
    return h;
  }
};

struct WeightCacheEntry {
  c10::weak_intrusive_ptr<c10::StorageImpl> storage_weak;
  uint32_t version{0};
  at::Tensor w16;  // (rows, cols) fp16 contiguous
  at::Tensor ew;   // (rows,) int16 contiguous
  size_t bytes{0};
};

struct EphemeralEntry {
  CacheKey key;
  c10::weak_intrusive_ptr<c10::StorageImpl> storage_weak;
  uint32_t version{0};
  at::Tensor q16;
  at::Tensor e_inv;
  size_t bytes{0};
};

class WeightAndRowCache {
 public:
  // Resolve canonical physical layout for a 2D tensor whose storage is contiguous along one axis.
  // Returns true if canonicalized; `is_transposed` is true iff the input tensor is col-major
  // (so its physical layout is t.t(), i.e., rows=t.size(1), cols=t.size(0)).
  static bool canonical_2d(const at::Tensor& t, CacheKey& key, at::Tensor& phys_view, bool& is_transposed) {
    if (t.dim() != 2 || !t.is_cuda() || t.scalar_type() != at::kBFloat16 || !t.has_storage()) {
      return false;
    }
    const int64_t r = t.size(0), c = t.size(1);
    const int64_t s0 = t.stride(0), s1 = t.stride(1);
    if (s1 == 1 && s0 >= c) {
      is_transposed = false;
      phys_view = t;
      key = {static_cast<int8_t>(t.get_device()),
             reinterpret_cast<uintptr_t>(t.storage().unsafeGetStorageImpl()),
             t.storage_offset(), r, c, s0};
      return true;
    }
    if (s0 == 1 && s1 >= r) {
      is_transposed = true;
      phys_view = t.t();
      key = {static_cast<int8_t>(t.get_device()),
             reinterpret_cast<uintptr_t>(t.storage().unsafeGetStorageImpl()),
             t.storage_offset(), c, r, s1};
      return true;
    }
    return false;
  }

  // Lookup existing weight cache entry (does NOT quantize on miss, only checks validity/invalidation).
  // Returns:
  //   status = 1: HIT (valid entry returned)
  //   status = 0: MISS (not cached)
  //   status = -1: INVALIDATED (was cached, version changed; slot kept for immediate refresh)
  int lookup_weight(const CacheKey& key, uint32_t cur_ver, at::Tensor& w16_out, at::Tensor& ew_out) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = weight_map_.find(key);
    if (it == weight_map_.end()) {
      return 0;
    }
    if (it->second.storage_weak.expired()) {
      used_bytes_[key.device] -= std::min(used_bytes_[key.device], it->second.bytes);
      weight_map_.erase(it);
      return 0;
    }
    if (it->second.version != cur_ver) {
      g_stats.cache_invalidations.fetch_add(1, std::memory_order_relaxed);
      return -1;
    }
    w16_out = it->second.w16;
    ew_out = it->second.ew;
    return 1;
  }

  // Try to admit or refresh a weight into the static admission cache.
  // Never evicts live entries (no LRU thrashing!); reclaims expired weak refs first.
  void maybe_store_weight(
      const CacheKey& key,
      const at::Tensor& phys_view,
      uint32_t cur_ver,
      const at::Tensor& w16,
      const at::Tensor& ew,
      bool was_invalidated,
      bool capturing) {
    if (capturing) return;
    const int64_t cfg_mb = g_cache_mb.load(std::memory_order_relaxed);
    if (cfg_mb == 0) return;

    const size_t entry_bytes = w16.nbytes() + ew.nbytes();
    std::lock_guard<std::mutex> lock(mu_);

    if (was_invalidated) {
      auto it = weight_map_.find(key);
      if (it != weight_map_.end()) {
        size_t old_b = it->second.bytes;
        it->second.storage_weak = make_weak_storage(phys_view);
        it->second.version = cur_ver;
        it->second.w16 = w16;
        it->second.ew = ew;
        it->second.bytes = entry_bytes;
        if (entry_bytes >= old_b) {
          used_bytes_[key.device] += (entry_bytes - old_b);
        } else {
          used_bytes_[key.device] -= std::min(used_bytes_[key.device], old_b - entry_bytes);
        }
        return;
      }
    }

    // Reclaim any expired entries first so freed tensors release budget cleanly.
    prune_expired_locked(key.device);

    size_t budget = get_budget_bytes_locked(key.device, cfg_mb);
    if (used_bytes_[key.device] + entry_bytes > budget) {
      return;  // Static admission: once budget is full, keep admitted hot weights without thrashing.
    }

    weight_map_.insert_or_assign(
        key, WeightCacheEntry{make_weak_storage(phys_view), cur_ver, w16, ew, entry_bytes});
    used_bytes_[key.device] += entry_bytes;
  }

  // Ephemeral row cache for sibling layers (Q/K/V, gate/up) sharing the exact same input X.
  bool lookup_ephemeral(const CacheKey& key, uint32_t cur_ver, at::Tensor& q16_out, at::Tensor& e_out) {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto it = ephemeral_.begin(); it != ephemeral_.end();) {
      if (it->storage_weak.expired()) {
        ephemeral_bytes_ -= std::min(ephemeral_bytes_, it->bytes);
        it = ephemeral_.erase(it);
        continue;
      }
      if (it->key == key && it->version == cur_ver) {
        q16_out = it->q16;
        e_out = it->e_inv;
        g_stats.ephemeral_hits.fetch_add(1, std::memory_order_relaxed);
        return true;
      }
      ++it;
    }
    return false;
  }

  void store_ephemeral(
      const CacheKey& key,
      const at::Tensor& phys_view,
      uint32_t cur_ver,
      const at::Tensor& q16,
      const at::Tensor& e_inv,
      bool capturing) {
    if (capturing) return;
    constexpr size_t kMaxEphemeralBytes = 64ULL * 1024ULL * 1024ULL;
    constexpr size_t kMaxEphemeralItems = 8;
    const size_t b = q16.nbytes() + e_inv.nbytes();
    if (b > kMaxEphemeralBytes) return;

    std::lock_guard<std::mutex> lock(mu_);
    // Evict expired first
    for (auto it = ephemeral_.begin(); it != ephemeral_.end();) {
      if (it->storage_weak.expired() || it->key == key) {
        ephemeral_bytes_ -= std::min(ephemeral_bytes_, it->bytes);
        it = ephemeral_.erase(it);
      } else {
        ++it;
      }
    }
    while ((ephemeral_.size() >= kMaxEphemeralItems || ephemeral_bytes_ + b > kMaxEphemeralBytes) &&
           !ephemeral_.empty()) {
      ephemeral_bytes_ -= std::min(ephemeral_bytes_, ephemeral_.front().bytes);
      ephemeral_.pop_front();
    }
    ephemeral_.push_back({key, make_weak_storage(phys_view), cur_ver, q16, e_inv, b});
    ephemeral_bytes_ += b;
  }

  bool will_fit(int8_t device, size_t entry_bytes) {
    const int64_t cfg_mb = g_cache_mb.load(std::memory_order_relaxed);
    if (cfg_mb == 0) return false;
    std::lock_guard<std::mutex> lock(mu_);
    prune_expired_locked(device);
    size_t budget = get_budget_bytes_locked(device, cfg_mb);
    return used_bytes_[device] + entry_bytes <= budget;
  }

  void clear() {
    std::lock_guard<std::mutex> lock(mu_);
    weight_map_.clear();
    used_bytes_.clear();
    auto_budget_bytes_.clear();
    ephemeral_.clear();
    ephemeral_bytes_ = 0;
  }

  void reset_budgets() {
    std::lock_guard<std::mutex> lock(mu_);
    auto_budget_bytes_.clear();
  }

  std::tuple<int64_t, int64_t, int64_t, int64_t> info(int8_t device) {
    std::lock_guard<std::mutex> lock(mu_);
    prune_expired_locked(device);
    int64_t entries = 0;
    for (const auto& kv : weight_map_) {
      if (kv.first.device == device) ++entries;
    }
    int64_t used = static_cast<int64_t>(used_bytes_[device]);
    int64_t cfg_mb = g_cache_mb.load(std::memory_order_relaxed);
    int64_t budget = (cfg_mb == 0) ? 0 : static_cast<int64_t>(get_budget_bytes_locked(device, cfg_mb));
    return {entries, used, budget, static_cast<int64_t>(ephemeral_bytes_)};
  }

 private:
  void prune_expired_locked(int8_t device) {
    for (auto it = weight_map_.begin(); it != weight_map_.end();) {
      if (it->second.storage_weak.expired()) {
        int8_t d = it->first.device;
        used_bytes_[d] -= std::min(used_bytes_[d], it->second.bytes);
        it = weight_map_.erase(it);
      } else {
        ++it;
      }
    }
    (void)device;
  }

  size_t get_budget_bytes_locked(int8_t device, int64_t cfg_mb) {
    if (cfg_mb > 0) {
      return static_cast<size_t>(cfg_mb) * 1024ULL * 1024ULL;
    }
    auto it = auto_budget_bytes_.find(device);
    if (it != auto_budget_bytes_.end()) return it->second;

    // Auto budget: use up to 25% of total VRAM, bounded by (free_vram - 2 GiB safety headroom).
    c10::cuda::CUDAGuard g(device);
    size_t free_b = 0, total_b = 0;
    size_t budget = 512ULL * 1024ULL * 1024ULL;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
      const size_t reserve = 2ULL * 1024ULL * 1024ULL * 1024ULL;
      size_t safe_free = (free_b > reserve) ? (free_b - reserve) : (free_b / 4);
      budget = std::min(total_b / 4, safe_free);
    }
    auto_budget_bytes_[device] = budget;
    return budget;
  }

  std::mutex mu_;
  std::unordered_map<CacheKey, WeightCacheEntry, CacheKeyHash> weight_map_;
  std::unordered_map<int8_t, size_t> used_bytes_;
  std::unordered_map<int8_t, size_t> auto_budget_bytes_;
  std::deque<EphemeralEntry> ephemeral_;
  size_t ephemeral_bytes_{0};
};

WeightAndRowCache g_cache;

// ============================================================================
// Direct cuBLAS FP16 x FP16 -> FP32 GEMM helpers (with N-chunking & M-chunking)
// ============================================================================

void cublas_gemm_16f_to_32f(
    cublasHandle_t handle,
    bool b_is_row_major,
    bool a_is_row_major,
    int64_t M,
    int64_t N,
    int64_t K,
    const __half* b_ptr,
    int64_t ldb,
    const __half* a_ptr,
    int64_t lda,
    float* c_ptr,
    int64_t ldc) {
  const float one = 1.0f;
  const float zero = 0.0f;
  // Row-major C(M,N) = A(M,K) @ B(K,N)  <=>  Col-major C^T(N,M) = B^T(N,K) @ A^T(K,M)
  cublasOperation_t opA = b_is_row_major ? CUBLAS_OP_N : CUBLAS_OP_T;
  cublasOperation_t opB = a_is_row_major ? CUBLAS_OP_N : CUBLAS_OP_T;
  cublasStatus_t st = cublasGemmEx(
      handle,
      opA,
      opB,
      static_cast<int>(N),
      static_cast<int>(M),
      static_cast<int>(K),
      &one,
      b_ptr,
      CUDA_R_16F,
      static_cast<int>(ldb),
      a_ptr,
      CUDA_R_16F,
      static_cast<int>(lda),
      &zero,
      c_ptr,
      CUDA_R_32F,
      static_cast<int>(ldc),
      CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "volta_bf16: cublasGemmEx failed with status ", static_cast<int>(st));
}

void run_chunked_2d_gemm_and_epilogue(
    const at::Tensor& a16,
    bool a_is_row_major,
    const at::Tensor& ea,
    const at::Tensor& b16,
    bool b_is_row_major,
    const std::optional<at::Tensor>& eb,
    const std::optional<at::Tensor>& bias,
    at::Tensor& out,
    int64_t M,
    int64_t N,
    int64_t K,
    float alpha,
    float beta) {
  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  const int64_t chunk_bytes = std::max<int64_t>(16, g_chunk_mb.load(std::memory_order_relaxed)) * 1024LL * 1024LL;
  const int64_t total_fp32_bytes = M * N * static_cast<int64_t>(sizeof(float));

  int64_t n_chunk = N;
  int64_t m_chunk = M;
  if (total_fp32_bytes > chunk_bytes) {
    g_stats.n_chunked_calls.fetch_add(1, std::memory_order_relaxed);
    int64_t max_elems = chunk_bytes / static_cast<int64_t>(sizeof(float));
    int64_t nc = max_elems / std::max<int64_t>(1, M);
    if (nc >= 128) {
      n_chunk = std::min<int64_t>(N, (nc / 128) * 128);
    } else {
      n_chunk = std::min<int64_t>(N, 128);
      int64_t mc = max_elems / std::max<int64_t>(1, n_chunk);
      m_chunk = std::max<int64_t>(1, std::min<int64_t>(M, (mc / 64) * 64));
      if (m_chunk == 0) m_chunk = std::min<int64_t>(M, std::max<int64_t>(1, mc));
    }
  }

  auto scratch = at::empty({m_chunk, n_chunk}, out.options().dtype(at::kFloat));
  const __half* a_base = reinterpret_cast<const __half*>(a16.data_ptr());
  const __half* b_base = reinterpret_cast<const __half*>(b16.data_ptr());
  const int64_t lda = a16.stride(0);
  const int64_t ldb = b16.stride(0);

  for (int64_t m0 = 0; m0 < M; m0 += m_chunk) {
    const int64_t mc = std::min<int64_t>(m_chunk, M - m0);
    const __half* a_slice = a_is_row_major ? (a_base + m0 * lda) : (a_base + m0);
    at::Tensor ea_slice = (m0 == 0 && mc == M) ? ea : ea.narrow(0, m0, mc);
    at::Tensor out_m = (m0 == 0 && mc == M) ? out : out.narrow(0, m0, mc);

    std::optional<at::Tensor> bias_m = bias;
    if (bias.has_value() && bias->defined() && beta != 0.0f && bias->dim() == 2 && bias->size(0) == M &&
        (m0 != 0 || mc != M)) {
      bias_m = bias->narrow(0, m0, mc);
    }

    for (int64_t n0 = 0; n0 < N; n0 += n_chunk) {
      const int64_t nc = std::min<int64_t>(n_chunk, N - n0);
      const __half* b_slice = b_is_row_major ? (b_base + n0) : (b_base + n0 * ldb);
      at::Tensor c_buf = scratch.view({-1}).narrow(0, 0, mc * nc).view({mc, nc});
      cublas_gemm_16f_to_32f(
          handle, b_is_row_major, a_is_row_major,
          mc, nc, K, b_slice, ldb, a_slice, lda, c_buf.data_ptr<float>(), nc);
      epilogue_ldexp_2d_cuda(c_buf, ea_slice, eb, bias_m, out_m, n0, alpha, beta);
    }
  }
}

// ============================================================================
// Core 2D GEMM dispatcher: out = beta * self + alpha * (mat1 @ mat2)
// ============================================================================

inline bool storage_aliases(const at::Tensor& a, const at::Tensor& b) {
  if (!a.has_storage() || !b.has_storage()) return false;
  return a.storage().data_ptr().get() == b.storage().data_ptr().get();
}

void bf16_gemm_2d_impl(
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const std::optional<at::Tensor>& self_opt,
    at::Tensor& out,
    float alpha,
    float beta) {
  c10::cuda::CUDAGuard device_guard(mat1.device());
  const int64_t M = mat1.size(0);
  const int64_t K = mat1.size(1);
  const int64_t N = mat2.size(1);

  // Handle aliasing between out and mat1/mat2/self (with mismatched strides) safely.
  bool need_tmp_out = storage_aliases(out, mat1) || storage_aliases(out, mat2);
  if (!need_tmp_out && self_opt.has_value() && self_opt->defined() && beta != 0.0f &&
      storage_aliases(out, *self_opt)) {
    if (out.data_ptr() != self_opt->data_ptr() || out.sizes() != self_opt->sizes() ||
        out.strides() != self_opt->strides()) {
      need_tmp_out = true;
    }
  }
  at::Tensor target_out = need_tmp_out ? at::empty({M, N}, out.options()) : out;

  // 1. Small-M (2 <= M <= skinny_max_m) zero-quantization BF16 x BF16 FP32-FMA kernel
  //    when mat2 is W.t() (row-major W of shape (N, K)) and K%8==0, aligned.
  const int64_t skinny_max = g_skinny_max_m.load(std::memory_order_relaxed);
  if (M >= 2 && M <= skinny_max && N >= 64 && K >= 64 && (K % 8 == 0) &&
      mat1.stride(1) == 1 && (mat1.stride(0) % 8 == 0) &&
      mat2.stride(0) == 1 && (mat2.stride(1) % 8 == 0) &&
      (reinterpret_cast<uintptr_t>(mat1.data_ptr()) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(mat2.data_ptr()) & 15u) == 0u) {
    g_stats.gemm_skinny_fma_calls.fetch_add(1, std::memory_order_relaxed);
    bf16_skinny_gemm_cuda(mat1, mat2.t(), self_opt, target_out, alpha, beta);
    if (need_tmp_out) out.copy_(target_out);
    return;
  }

  // 2. Ultra-narrow dimensions (e.g. LoRA r <= 64 where N or K < narrow, or small M on small layers):
  //    FP32 SGEMM is faster & exact. Large-weight layers (N, K >= 256) at M >= 9 benefit from Tensor Cores!
  const int64_t narrow = g_narrow_dim.load(std::memory_order_relaxed);
  if (std::min(N, K) < narrow || (M < narrow && std::min(N, K) < 256)) {
    g_stats.gemm_fp32_narrow_calls.fetch_add(1, std::memory_order_relaxed);
    auto a32 = mat1.to(at::kFloat);
    auto b32 = mat2.to(at::kFloat);
    at::Tensor res32;
    if (self_opt.has_value() && self_opt->defined() && beta != 0.0f) {
      res32 = at::cuda::addmm(self_opt->to(at::kFloat), a32, b32, beta, alpha);
    } else {
      res32 = at::cuda::mm(a32, b32);
      if (alpha != 1.0f) res32.mul_(alpha);
    }
    target_out.copy_(res32.to(at::kBFloat16));
    if (need_tmp_out) out.copy_(target_out);
    return;
  }

  const bool capturing = is_stream_capturing();

  // 3. Check static admission weight cache for mat2 (forward X @ W^T and backward dX = dY @ W!)
  CacheKey key2;
  at::Tensor phys2;
  bool mat2_transposed = false;
  uint32_t ver2 = 0;
  bool mat2_cacheable = WeightAndRowCache::canonical_2d(mat2, key2, phys2, mat2_transposed) &&
                        get_tensor_version(mat2, ver2);

  at::Tensor w16, ew;
  int hit2 = 0;
  if (mat2_cacheable) {
    hit2 = g_cache.lookup_weight(key2, ver2, w16, ew);
  }

  // Case 3A: mat2 is W.t() (col-major (K, N), physical (N, K)) — standard F.linear forward!
  if (mat2_cacheable && mat2_transposed) {
    const int64_t chunk_bytes = std::max<int64_t>(16, g_chunk_mb.load(std::memory_order_relaxed)) * 1024LL * 1024LL;
    const bool stream_uncached_w =
        (hit2 != 1) && (static_cast<int64_t>(phys2.nbytes()) > chunk_bytes) &&
        !g_cache.will_fit(key2.device, phys2.nbytes());

    if (stream_uncached_w) {
      // Streaming N-chunked quantization for giant uncached projections (e.g. lm_head 1.02 GiB on 16GB V100):
      // bounds BOTH w16 chunk AND FP32 scratch to <= chunk_bytes each!
      g_stats.cache_misses.fetch_add(1, std::memory_order_relaxed);
      g_stats.gemm_tc_calls.fetch_add(1, std::memory_order_relaxed);
      g_stats.n_chunked_calls.fetch_add(1, std::memory_order_relaxed);

      at::Tensor a16, ea;
      CacheKey key1;
      at::Tensor phys1;
      bool mat1_transposed = false;
      uint32_t ver1 = 0;
      bool can_ephem = !capturing &&
                       WeightAndRowCache::canonical_2d(mat1, key1, phys1, mat1_transposed) &&
                       !mat1_transposed && get_tensor_version(mat1, ver1);
      if (!can_ephem || !g_cache.lookup_ephemeral(key1, ver1, a16, ea)) {
        std::tie(a16, ea) = quantize_rows_cuda(mat1, kTargetExp);
        if (can_ephem) {
          g_cache.store_ephemeral(key1, phys1, ver1, a16, ea, capturing);
        }
      }

      int64_t max_n_for_w = chunk_bytes / std::max<int64_t>(1, K * static_cast<int64_t>(sizeof(__half)));
      int64_t max_n_for_c = chunk_bytes / std::max<int64_t>(1, M * static_cast<int64_t>(sizeof(float)));
      int64_t nc_lim = std::min(max_n_for_w, max_n_for_c);
      int64_t n_chunk = (nc_lim >= 128) ? std::min<int64_t>(N, (nc_lim / 128) * 128)
                                        : std::max<int64_t>(1, std::min<int64_t>(N, nc_lim));
      int64_t m_chunk = M;
      if (m_chunk * n_chunk * static_cast<int64_t>(sizeof(float)) > chunk_bytes) {
        int64_t mc = (chunk_bytes / static_cast<int64_t>(sizeof(float))) / std::max<int64_t>(1, n_chunk);
        m_chunk = std::max<int64_t>(1, std::min<int64_t>(M, (mc >= 64) ? ((mc / 64) * 64) : mc));
      }

      cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
      auto scratch = at::empty({m_chunk, n_chunk}, target_out.options().dtype(at::kFloat));
      const __half* a_base = reinterpret_cast<const __half*>(a16.data_ptr());
      const int64_t lda = a16.stride(0);

      for (int64_t n0 = 0; n0 < N; n0 += n_chunk) {
        const int64_t nc = std::min<int64_t>(n_chunk, N - n0);
        auto [w16_c, ew_c] = quantize_rows_cuda(phys2.narrow(0, n0, nc), kTargetExp);
        const __half* b_ptr = reinterpret_cast<const __half*>(w16_c.data_ptr());
        const int64_t ldb = w16_c.stride(0);
        for (int64_t m0 = 0; m0 < M; m0 += m_chunk) {
          const int64_t mc = std::min<int64_t>(m_chunk, M - m0);
          at::Tensor c_buf = scratch.view({-1}).narrow(0, 0, mc * nc).view({mc, nc});
          at::Tensor ea_slice = (m0 == 0 && mc == M) ? ea : ea.narrow(0, m0, mc);
          at::Tensor out_m = (m0 == 0 && mc == M) ? target_out : target_out.narrow(0, m0, mc);
          std::optional<at::Tensor> bias_m = self_opt;
          if (self_opt.has_value() && self_opt->defined() && beta != 0.0f && self_opt->dim() == 2 &&
              self_opt->size(0) == M && (m0 != 0 || mc != M)) {
            bias_m = self_opt->narrow(0, m0, mc);
          }
          cublas_gemm_16f_to_32f(
              handle, false, true, mc, nc, K, b_ptr, ldb, a_base + m0 * lda, lda,
              c_buf.data_ptr<float>(), nc);
          epilogue_ldexp_2d_cuda(c_buf, ea_slice, ew_c, bias_m, out_m, n0, alpha, beta);
        }
      }
      if (need_tmp_out) out.copy_(target_out);
      return;
    }

    if (hit2 == 1) {
      g_stats.cache_hits.fetch_add(1, std::memory_order_relaxed);
    } else {
      g_stats.cache_misses.fetch_add(1, std::memory_order_relaxed);
      std::tie(w16, ew) = quantize_rows_cuda(phys2, kTargetExp);
      g_cache.maybe_store_weight(key2, phys2, ver2, w16, ew, hit2 == -1, capturing);
    }

    // Optional Turing sm_75 fused GEMM (skips A quantization + FP32 scratch completely!)
    const int64_t mode = g_gemm_mode.load(std::memory_order_relaxed);
    if (mode != 1 && sm75_fused_gemm_available(mat1, w16, target_out, self_opt, alpha, beta)) {
      g_stats.gemm_sm75_fused_calls.fetch_add(1, std::memory_order_relaxed);
      auto ea = row_exp_only_cuda(mat1, kTargetExp);
      sm75_fused_gemm_cuda(mat1, ea, w16, ew, self_opt, target_out, beta);
      if (need_tmp_out) out.copy_(target_out);
      return;
    }

    // Quantize mat1 (with ephemeral row cache so Q/K/V and gate/up share x16!)
    at::Tensor a16, ea;
    CacheKey key1;
    at::Tensor phys1;
    bool mat1_transposed = false;
    uint32_t ver1 = 0;
    bool can_ephem = !capturing &&
                     WeightAndRowCache::canonical_2d(mat1, key1, phys1, mat1_transposed) &&
                     !mat1_transposed && get_tensor_version(mat1, ver1);
    if (!can_ephem || !g_cache.lookup_ephemeral(key1, ver1, a16, ea)) {
      std::tie(a16, ea) = quantize_rows_cuda(mat1, kTargetExp);
      if (can_ephem) {
        g_cache.store_ephemeral(key1, phys1, ver1, a16, ea, capturing);
      }
    }

    g_stats.gemm_tc_calls.fetch_add(1, std::memory_order_relaxed);
    // w16 is (N, K) row-major -> represents col-major B(K, N) with b_is_row_major=false, ldb=K
    run_chunked_2d_gemm_and_epilogue(
        a16, true, ea, w16, false, ew, self_opt, target_out, M, N, K, alpha, beta);
    if (need_tmp_out) out.copy_(target_out);
    return;
  }

  // Case 3B: Contraction-axis exponent folding!
  //   mat2 is row-major W(K, N) and ALREADY HIT in weight cache as (w16(K, N), ew(K,))!
  //   (This is the exact pattern of backward `dX = dY @ W` where forward cached W!)
  if (mat2_cacheable && !mat2_transposed && hit2 == 1) {
    g_stats.cache_hits.fetch_add(1, std::memory_order_relaxed);
    g_stats.cache_folded_hits.fetch_add(1, std::memory_order_relaxed);
    g_stats.gemm_tc_calls.fetch_add(1, std::memory_order_relaxed);
    // Fold ew[k] directly into mat1[m, k] and reuse cached w16(K, N) with ZERO W re-quantization!
    auto [a16, ea] = quantize_rows_folded_cuda(mat1, ew, kTargetExp);
    run_chunked_2d_gemm_and_epilogue(
        a16, true, ea, w16, true, std::nullopt, self_opt, target_out, M, N, K, alpha, beta);
    if (need_tmp_out) out.copy_(target_out);
    return;
  }

  // Case 3C: Check if mat1 is a cached weight!
  CacheKey key1;
  at::Tensor phys1;
  bool mat1_transposed = false;
  uint32_t ver1 = 0;
  bool mat1_cacheable = WeightAndRowCache::canonical_2d(mat1, key1, phys1, mat1_transposed) &&
                        get_tensor_version(mat1, ver1);
  if (mat1_cacheable) {
    at::Tensor w1_16, ew1;
    int hit1 = g_cache.lookup_weight(key1, ver1, w1_16, ew1);
    if (hit1 == 1) {
      g_stats.cache_hits.fetch_add(1, std::memory_order_relaxed);
      g_stats.gemm_tc_calls.fetch_add(1, std::memory_order_relaxed);
      if (!mat1_transposed) {
        // mat1 is (M, K) cached along M -> standard quantize mat2 along columns (N)
        auto [b16, eb] = quantize_cols_cuda(mat2, kTargetExp, std::nullopt);
        run_chunked_2d_gemm_and_epilogue(
            w1_16, true, ew1, b16, true, eb, self_opt, target_out, M, N, K, alpha, beta);
      } else {
        // mat1 is W^T (M, K) where physical W is (K, M) cached along K (contraction axis!)
        // Fold ew1[k] into mat2's rows (k) while quantizing mat2 along columns (n)!
        g_stats.cache_folded_hits.fetch_add(1, std::memory_order_relaxed);
        auto [b16, eb] = quantize_cols_cuda(mat2, kTargetExp, ew1);
        // Zero ea needed since ew1 was folded into b16!
        auto ea_zero = at::zeros({M}, out.options().dtype(at::kShort));
        run_chunked_2d_gemm_and_epilogue(
            w1_16, false, ea_zero, b16, true, eb, self_opt, target_out, M, N, K, alpha, beta);
      }
      if (need_tmp_out) out.copy_(target_out);
      return;
    }
  }

  // Case 3D: General uncached 2D GEMM (e.g., dW = dY^T @ X, or uncached dX = dY @ W).
  // Streaming K-chunked path when row-major mat2 (e.g. lm_head.weight in backward dX = dY @ W)
  // exceeds chunk_bytes so we never allocate a 1+ GiB quantized weight buffer!
  const int64_t chunk_bytes_3d = std::max<int64_t>(16, g_chunk_mb.load(std::memory_order_relaxed)) * 1024LL * 1024LL;
  if (mat2.stride(1) == 1 && static_cast<int64_t>(mat2.nbytes()) > chunk_bytes_3d &&
      M * N * static_cast<int64_t>(sizeof(float)) <= chunk_bytes_3d) {
    g_stats.gemm_tc_calls.fetch_add(1, std::memory_order_relaxed);
    g_stats.n_chunked_calls.fetch_add(1, std::memory_order_relaxed);
    int64_t kc_lim = chunk_bytes_3d / std::max<int64_t>(1, N * static_cast<int64_t>(sizeof(__half)));
    int64_t k_chunk = (kc_lim >= 128) ? std::min<int64_t>(K, (kc_lim / 128) * 128)
                                      : std::max<int64_t>(1, std::min<int64_t>(K, kc_lim));
    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    auto acc_fp32 = at::zeros({M, N}, target_out.options().dtype(at::kFloat));
    auto c_tmp = at::empty({M, N}, target_out.options().dtype(at::kFloat));
    for (int64_t k0 = 0; k0 < K; k0 += k_chunk) {
      const int64_t kc = std::min<int64_t>(k_chunk, K - k0);
      auto [w16_c, ew_c] = quantize_rows_cuda(mat2.narrow(0, k0, kc), kTargetExp);
      auto [a16_c, ea_c] = quantize_rows_folded_cuda(mat1.narrow(1, k0, kc), ew_c, kTargetExp);
      cublas_gemm_16f_to_32f(
          handle, true, true, M, N, kc,
          reinterpret_cast<const __half*>(w16_c.data_ptr()), w16_c.stride(0),
          reinterpret_cast<const __half*>(a16_c.data_ptr()), a16_c.stride(0),
          c_tmp.data_ptr<float>(), N);
      accumulate_ldexp_2d_cuda(c_tmp, ea_c, acc_fp32);
    }
    auto ea_zero = at::zeros({M}, target_out.options().dtype(at::kShort));
    epilogue_ldexp_2d_cuda(acc_fp32, ea_zero, std::nullopt, self_opt, target_out, 0, alpha, beta);
    if (need_tmp_out) out.copy_(target_out);
    return;
  }

  g_stats.gemm_tc_calls.fetch_add(1, std::memory_order_relaxed);

  // Quantize mat1 along K (rows of mat1):
  at::Tensor a16, ea;
  bool a_row_major = true;
  if (mat1.stride(0) == 1 && mat1.stride(1) >= M) {
    // mat1 is col-major (dY^T where dY is (K, M) row-major): quantize dY along its columns (M)
    // WITHOUT calling .t().contiguous()! Result is (K, M) fp16 -> col-major (M, K)!
    std::tie(a16, ea) = quantize_cols_cuda(mat1.t(), kTargetExp, std::nullopt);
    a_row_major = false;
  } else {
    bool ephem_hit = false;
    if (!capturing && mat1_cacheable && !mat1_transposed) {
      ephem_hit = g_cache.lookup_ephemeral(key1, ver1, a16, ea);
    }
    if (!ephem_hit) {
      std::tie(a16, ea) = quantize_rows_cuda(mat1, kTargetExp);
      if (!capturing && mat1_cacheable && !mat1_transposed) {
        g_cache.store_ephemeral(key1, phys1, ver1, a16, ea, capturing);
      }
    }
    a_row_major = true;
  }

  // Quantize mat2 along K (columns of mat2):
  at::Tensor b16, eb;
  bool b_row_major = true;
  if (mat2.stride(0) == 1 && mat2.stride(1) >= K) {
    // mat2 is col-major (transpose of (N, K)): quantize rows of (N, K) directly!
    std::tie(b16, eb) = quantize_rows_cuda(mat2.t(), kTargetExp);
    b_row_major = false;
  } else {
    // mat2 is row-major (K, N): quantize columns directly without .t().contiguous()!
    std::tie(b16, eb) = quantize_cols_cuda(mat2, kTargetExp, std::nullopt);
    b_row_major = true;
  }

  run_chunked_2d_gemm_and_epilogue(
      a16, a_row_major, ea, b16, b_row_major, eb, self_opt, target_out, M, N, K, alpha, beta);
  if (need_tmp_out) out.copy_(target_out);
}

// ============================================================================
// Core 3D Batched GEMM dispatcher: out = beta * self + alpha * (b1 @ b2)
// ============================================================================

void bf16_bmm_3d_impl(
    const at::Tensor& batch1,
    const at::Tensor& batch2,
    const std::optional<at::Tensor>& self_opt,
    at::Tensor& out,
    float alpha,
    float beta) {
  c10::cuda::CUDAGuard device_guard(batch1.device());
  const int64_t B = batch1.size(0);
  const int64_t M = batch1.size(1);
  const int64_t K = batch1.size(2);
  const int64_t N = batch2.size(2);

  bool need_tmp_out = storage_aliases(out, batch1) || storage_aliases(out, batch2);
  if (!need_tmp_out && self_opt.has_value() && self_opt->defined() && beta != 0.0f &&
      storage_aliases(out, *self_opt)) {
    if (out.data_ptr() != self_opt->data_ptr() || out.sizes() != self_opt->sizes() ||
        out.strides() != self_opt->strides()) {
      need_tmp_out = true;
    }
  }
  at::Tensor target_out = need_tmp_out ? at::empty({B, M, N}, out.options()) : out;

  // Narrow-dim check for 3D BMM: allow attention K >= 32 (e.g. head_dim=64) when total FLOPs are high!
  const int64_t min_mnk = std::min({M, N, K});
  if (min_mnk < 32 || (min_mnk < 64 && B * M * N * K < 32LL * 1024LL * 1024LL)) {
    g_stats.gemm_fp32_narrow_calls.fetch_add(1, std::memory_order_relaxed);
    auto a32 = batch1.to(at::kFloat);
    auto b32 = batch2.to(at::kFloat);
    at::Tensor res32;
    if (self_opt.has_value() && self_opt->defined() && beta != 0.0f) {
      res32 = at::cuda::baddbmm(self_opt->to(at::kFloat), a32, b32, beta, alpha);
    } else {
      res32 = at::cuda::bmm(a32, b32);
      if (alpha != 1.0f) res32.mul_(alpha);
    }
    target_out.copy_(res32.to(at::kBFloat16));
    if (need_tmp_out) out.copy_(target_out);
    return;
  }

  g_stats.bmm_tc_calls.fetch_add(1, std::memory_order_relaxed);

  // Batch-stride-0 broadcast awareness for batch1: quantize 1 slice instead of B slices!
  at::Tensor a16, ea;
  int64_t strideA = M * K;
  int64_t ea_sb = M;
  if (B > 1 && batch1.stride(0) == 0) {
    std::tie(a16, ea) = quantize_rows_cuda(batch1.select(0, 0), kTargetExp);
    strideA = 0;
    ea_sb = 0;
  } else {
    std::tie(a16, ea) = quantize_rows_3d_cuda(batch1, kTargetExp);
  }

  // Batch-stride-0 broadcast awareness for batch2 (quantized as transposed (B, N, K) along K):
  at::Tensor b16, eb;
  int64_t strideB = N * K;
  int64_t eb_sb = N;
  auto b2_t = batch2.transpose(1, 2);  // (B, N, K)
  if (B > 1 && b2_t.stride(0) == 0) {
    std::tie(b16, eb) = quantize_rows_cuda(b2_t.select(0, 0), kTargetExp);
    strideB = 0;
    eb_sb = 0;
  } else {
    std::tie(b16, eb) = quantize_rows_3d_cuda(b2_t, kTargetExp);
  }

  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  const int64_t chunk_bytes = std::max<int64_t>(16, g_chunk_mb.load(std::memory_order_relaxed)) * 1024LL * 1024LL;
  const int64_t max_elems = chunk_bytes / static_cast<int64_t>(sizeof(float));

  // Chunk along batch B (and along N if a single batch exceeds chunk_bytes)
  int64_t n_chunk = N;
  int64_t b_chunk = B;
  if (B * M * N > max_elems) {
    g_stats.n_chunked_calls.fetch_add(1, std::memory_order_relaxed);
    if (M * N <= max_elems) {
      b_chunk = std::max<int64_t>(1, max_elems / (M * N));
    } else {
      b_chunk = 1;
      int64_t nc = max_elems / std::max<int64_t>(1, M);
      n_chunk = std::max<int64_t>(1, std::min<int64_t>(N, (nc >= 128) ? ((nc / 128) * 128) : nc));
    }
  }

  auto scratch = at::empty({b_chunk, M, n_chunk}, target_out.options().dtype(at::kFloat));
  const __half* a_base = reinterpret_cast<const __half*>(a16.data_ptr());
  const __half* b_base = reinterpret_cast<const __half*>(b16.data_ptr());
  const float one = 1.0f;
  const float zero = 0.0f;

  for (int64_t b0 = 0; b0 < B; b0 += b_chunk) {
    const int64_t bc = std::min<int64_t>(b_chunk, B - b0);
    const __half* a_b = a_base + b0 * strideA;
    for (int64_t n0 = 0; n0 < N; n0 += n_chunk) {
      const int64_t nc = std::min<int64_t>(n_chunk, N - n0);
      // b16 has shape (B, N, K) row-major -> slice n0 is offset n0 * K within each batch
      const __half* b_bn = b_base + b0 * strideB + n0 * K;
      at::Tensor c_buf = scratch.view({-1}).narrow(0, 0, bc * M * nc).view({bc, M, nc});
      cublasStatus_t st = cublasGemmStridedBatchedEx(
          handle,
          CUBLAS_OP_T,
          CUBLAS_OP_N,
          static_cast<int>(nc),
          static_cast<int>(M),
          static_cast<int>(K),
          &one,
          b_bn,
          CUDA_R_16F,
          static_cast<int>(K),
          strideB,
          a_b,
          CUDA_R_16F,
          static_cast<int>(K),
          strideA,
          &zero,
          c_buf.data_ptr<float>(),
          CUDA_R_32F,
          static_cast<int>(nc),
          M * nc,
          static_cast<int>(bc),
          CUBLAS_COMPUTE_32F,
          CUBLAS_GEMM_DEFAULT_TENSOR_OP);
      TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS,
                  "volta_bf16: cublasGemmStridedBatchedEx failed with status ", static_cast<int>(st));
      epilogue_ldexp_3d_cuda(c_buf, ea, ea_sb, eb, eb_sb, self_opt, target_out, b0, n0, alpha, beta);
    }
  }

  if (need_tmp_out) out.copy_(target_out);
}

// ============================================================================
// Eligibility checks & ATen CUDA Dispatch Overrides
// ============================================================================

inline bool eligible_2d(const at::Tensor& a, const at::Tensor& b, const at::Tensor* self_ptr,
                        const at::Tensor* out_ptr, float alpha) {
  if (!g_enabled.load(std::memory_order_relaxed)) return false;
  if (a.scalar_type() != at::kBFloat16 || b.scalar_type() != at::kBFloat16) return false;
  if (self_ptr && self_ptr->scalar_type() != at::kBFloat16) return false;
  if (out_ptr && out_ptr->scalar_type() != at::kBFloat16) return false;
  if (a.dim() != 2 || b.dim() != 2 || a.size(1) != b.size(0)) return false;
  const int64_t M = a.size(0), K = a.size(1), N = b.size(1);
  if (M == 0 || N == 0 || K == 0) return false;
  if (alpha == 0.0f) return false;
  const int64_t min_m = g_min_m.load(std::memory_order_relaxed);
  if (M < min_m || N == 1) return false;
  if (self_ptr) {
    if (self_ptr->dim() > 2) return false;
    if (self_ptr->dim() == 1 && self_ptr->size(0) != N && self_ptr->size(0) != 1) return false;
    if (self_ptr->dim() == 2 &&
        ((self_ptr->size(0) != M && self_ptr->size(0) != 1) ||
         (self_ptr->size(1) != N && self_ptr->size(1) != 1))) return false;
  }
  return true;
}

inline bool eligible_3d(const at::Tensor& a, const at::Tensor& b, const at::Tensor* self_ptr,
                        const at::Tensor* out_ptr, float alpha) {
  if (!g_enabled.load(std::memory_order_relaxed)) return false;
  if (a.scalar_type() != at::kBFloat16 || b.scalar_type() != at::kBFloat16) return false;
  if (self_ptr && self_ptr->scalar_type() != at::kBFloat16) return false;
  if (out_ptr && out_ptr->scalar_type() != at::kBFloat16) return false;
  if (a.dim() != 3 || b.dim() != 3 || a.size(0) != b.size(0) || a.size(2) != b.size(1)) return false;
  const int64_t B = a.size(0), M = a.size(1), K = a.size(2), N = b.size(2);
  if (B == 0 || M == 0 || N == 0 || K == 0) return false;
  if (alpha == 0.0f) return false;
  const int64_t min_m = g_min_m.load(std::memory_order_relaxed);
  if (M < min_m || N == 1) return false;
  if (self_ptr) {
    if (self_ptr->dim() > 3) return false;
    if (self_ptr->dim() == 1 && self_ptr->size(0) != N && self_ptr->size(0) != 1) return false;
    if (self_ptr->dim() == 2 &&
        ((self_ptr->size(0) != M && self_ptr->size(0) != 1) ||
         (self_ptr->size(1) != N && self_ptr->size(1) != 1))) return false;
    if (self_ptr->dim() == 3 &&
        ((self_ptr->size(0) != B && self_ptr->size(0) != 1) ||
         (self_ptr->size(1) != M && self_ptr->size(1) != 1) ||
         (self_ptr->size(2) != N && self_ptr->size(2) != 1))) return false;
  }
  return true;
}

at::Tensor aten_mm_cuda(const at::Tensor& self, const at::Tensor& mat2) {
  if (!eligible_2d(self, mat2, nullptr, nullptr, 1.0f)) {
    if (g_enabled.load(std::memory_order_relaxed) && self.scalar_type() == at::kBFloat16) {
      g_stats.gemm_native_passthrough_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return at::cuda::mm(self, mat2);
  }
  c10::cuda::CUDAGuard device_guard(self.device());
  if (!device_eligible()) {
    return at::cuda::mm(self, mat2);
  }
  auto out = at::empty({self.size(0), mat2.size(1)}, self.options());
  bf16_gemm_2d_impl(self, mat2, std::nullopt, out, 1.0f, 0.0f);
  return out;
}

at::Tensor& aten_mm_out_cuda(const at::Tensor& self, const at::Tensor& mat2, at::Tensor& out) {
  if (!eligible_2d(self, mat2, nullptr, &out, 1.0f)) {
    if (g_enabled.load(std::memory_order_relaxed) && self.scalar_type() == at::kBFloat16) {
      g_stats.gemm_native_passthrough_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return at::cuda::mm_out(out, self, mat2);
  }
  c10::cuda::CUDAGuard device_guard(self.device());
  if (!device_eligible()) {
    return at::cuda::mm_out(out, self, mat2);
  }
  if (out.dim() != 2 || out.size(0) != self.size(0) || out.size(1) != mat2.size(1)) {
    out.resize_({self.size(0), mat2.size(1)});
  }
  bf16_gemm_2d_impl(self, mat2, std::nullopt, out, 1.0f, 0.0f);
  return out;
}

at::Tensor aten_addmm_cuda(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const at::Scalar& beta,
    const at::Scalar& alpha) {
  const float a_val = alpha.to<float>();
  const float b_val = beta.to<float>();
  if (!eligible_2d(mat1, mat2, &self, nullptr, a_val)) {
    if (g_enabled.load(std::memory_order_relaxed) && mat1.scalar_type() == at::kBFloat16) {
      g_stats.gemm_native_passthrough_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return at::cuda::addmm(self, mat1, mat2, beta, alpha);
  }
  c10::cuda::CUDAGuard device_guard(mat1.device());
  if (!device_eligible()) {
    return at::cuda::addmm(self, mat1, mat2, beta, alpha);
  }
  auto out = at::empty({mat1.size(0), mat2.size(1)}, mat1.options());
  bf16_gemm_2d_impl(mat1, mat2, self, out, a_val, b_val);
  return out;
}

at::Tensor& aten_addmm_out_cuda(
    const at::Tensor& self,
    const at::Tensor& mat1,
    const at::Tensor& mat2,
    const at::Scalar& beta,
    const at::Scalar& alpha,
    at::Tensor& out) {
  const float a_val = alpha.to<float>();
  const float b_val = beta.to<float>();
  if (!eligible_2d(mat1, mat2, &self, &out, a_val)) {
    if (g_enabled.load(std::memory_order_relaxed) && mat1.scalar_type() == at::kBFloat16) {
      g_stats.gemm_native_passthrough_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return at::cuda::addmm_out(out, self, mat1, mat2, beta, alpha);
  }
  c10::cuda::CUDAGuard device_guard(mat1.device());
  if (!device_eligible()) {
    return at::cuda::addmm_out(out, self, mat1, mat2, beta, alpha);
  }
  if (out.dim() != 2 || out.size(0) != mat1.size(0) || out.size(1) != mat2.size(1)) {
    out.resize_({mat1.size(0), mat2.size(1)});
  }
  bf16_gemm_2d_impl(mat1, mat2, self, out, a_val, b_val);
  return out;
}

at::Tensor aten_bmm_cuda(const at::Tensor& self, const at::Tensor& mat2) {
  if (!eligible_3d(self, mat2, nullptr, nullptr, 1.0f)) {
    if (g_enabled.load(std::memory_order_relaxed) && self.scalar_type() == at::kBFloat16) {
      g_stats.gemm_native_passthrough_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return at::cuda::bmm(self, mat2);
  }
  c10::cuda::CUDAGuard device_guard(self.device());
  if (!device_eligible()) {
    return at::cuda::bmm(self, mat2);
  }
  auto out = at::empty({self.size(0), self.size(1), mat2.size(2)}, self.options());
  bf16_bmm_3d_impl(self, mat2, std::nullopt, out, 1.0f, 0.0f);
  return out;
}

at::Tensor& aten_bmm_out_cuda(const at::Tensor& self, const at::Tensor& mat2, at::Tensor& out) {
  if (!eligible_3d(self, mat2, nullptr, &out, 1.0f)) {
    if (g_enabled.load(std::memory_order_relaxed) && self.scalar_type() == at::kBFloat16) {
      g_stats.gemm_native_passthrough_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return at::cuda::bmm_out(out, self, mat2);
  }
  c10::cuda::CUDAGuard device_guard(self.device());
  if (!device_eligible()) {
    return at::cuda::bmm_out(out, self, mat2);
  }
  if (out.dim() != 3 || out.size(0) != self.size(0) || out.size(1) != self.size(1) ||
      out.size(2) != mat2.size(2)) {
    out.resize_({self.size(0), self.size(1), mat2.size(2)});
  }
  bf16_bmm_3d_impl(self, mat2, std::nullopt, out, 1.0f, 0.0f);
  return out;
}

at::Tensor aten_baddbmm_cuda(
    const at::Tensor& self,
    const at::Tensor& batch1,
    const at::Tensor& batch2,
    const at::Scalar& beta,
    const at::Scalar& alpha) {
  const float a_val = alpha.to<float>();
  const float b_val = beta.to<float>();
  if (!eligible_3d(batch1, batch2, &self, nullptr, a_val)) {
    if (g_enabled.load(std::memory_order_relaxed) && batch1.scalar_type() == at::kBFloat16) {
      g_stats.gemm_native_passthrough_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return at::cuda::baddbmm(self, batch1, batch2, beta, alpha);
  }
  c10::cuda::CUDAGuard device_guard(batch1.device());
  if (!device_eligible()) {
    return at::cuda::baddbmm(self, batch1, batch2, beta, alpha);
  }
  auto out = at::empty({batch1.size(0), batch1.size(1), batch2.size(2)}, batch1.options());
  bf16_bmm_3d_impl(batch1, batch2, self, out, a_val, b_val);
  return out;
}

at::Tensor& aten_baddbmm_out_cuda(
    const at::Tensor& self,
    const at::Tensor& batch1,
    const at::Tensor& batch2,
    const at::Scalar& beta,
    const at::Scalar& alpha,
    at::Tensor& out) {
  const float a_val = alpha.to<float>();
  const float b_val = beta.to<float>();
  if (!eligible_3d(batch1, batch2, &self, &out, a_val)) {
    if (g_enabled.load(std::memory_order_relaxed) && batch1.scalar_type() == at::kBFloat16) {
      g_stats.gemm_native_passthrough_calls.fetch_add(1, std::memory_order_relaxed);
    }
    return at::cuda::baddbmm_out(out, self, batch1, batch2, beta, alpha);
  }
  c10::cuda::CUDAGuard device_guard(batch1.device());
  if (!device_eligible()) {
    return at::cuda::baddbmm_out(out, self, batch1, batch2, beta, alpha);
  }
  if (out.dim() != 3 || out.size(0) != batch1.size(0) || out.size(1) != batch1.size(1) ||
      out.size(2) != batch2.size(2)) {
    out.resize_({batch1.size(0), batch1.size(1), batch2.size(2)});
  }
  bf16_bmm_3d_impl(batch1, batch2, self, out, a_val, b_val);
  return out;
}

// ============================================================================
// Custom op wrappers (CUDA + Meta fake impls for torch.compile)
// ============================================================================

at::Tensor op_epilogue_ldexp_cuda(
    const at::Tensor& c_fp32,
    const at::Tensor& ea,
    const std::optional<at::Tensor>& eb,
    const std::optional<at::Tensor>& bias,
    double alpha,
    double beta) {
  c10::cuda::CUDAGuard device_guard(c_fp32.device());
  auto out = at::empty({c_fp32.size(0), c_fp32.size(1)}, c_fp32.options().dtype(at::kBFloat16));
  epilogue_ldexp_2d_cuda(c_fp32.contiguous(), ea.contiguous(), eb, bias, out, 0,
                         static_cast<float>(alpha), static_cast<float>(beta));
  return out;
}

void op_sdpa_check_sticky_cuda(
    const at::Tensor& amax_q,
    const at::Tensor& amax_k,
    const at::Tensor& eq,
    const at::Tensor& ek,
    at::Tensor sticky_flag,
    int64_t limit) {
  sdpa_check_sticky_cuda(amax_q, amax_k, eq, ek, sticky_flag, limit);
}

// Meta (FakeTensor) implementations
std::tuple<at::Tensor, at::Tensor> op_quantize_rows_meta(const at::Tensor& x, int64_t) {
  return {at::empty({x.size(0), x.size(1)}, x.options().dtype(at::kHalf)),
          at::empty({x.size(0)}, x.options().dtype(at::kShort))};
}

std::tuple<at::Tensor, at::Tensor> op_quantize_rows_folded_meta(
    const at::Tensor& x, const at::Tensor&, int64_t) {
  return {at::empty({x.size(0), x.size(1)}, x.options().dtype(at::kHalf)),
          at::empty({x.size(0)}, x.options().dtype(at::kShort))};
}

std::tuple<at::Tensor, at::Tensor> op_quantize_cols_meta(
    const at::Tensor& x, int64_t, const std::optional<at::Tensor>&) {
  return {at::empty({x.size(0), x.size(1)}, x.options().dtype(at::kHalf)),
          at::empty({x.size(1)}, x.options().dtype(at::kShort))};
}

at::Tensor op_epilogue_ldexp_meta(
    const at::Tensor& c_fp32,
    const at::Tensor&,
    const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&,
    double,
    double) {
  return at::empty({c_fp32.size(0), c_fp32.size(1)}, c_fp32.options().dtype(at::kBFloat16));
}

at::Tensor op_head_amax_meta(const at::Tensor& x) {
  return at::empty({x.size(0), x.size(1)}, x.options().dtype(at::kFloat));
}

at::Tensor op_head_scale_cast_meta(const at::Tensor& x, const at::Tensor&, at::ScalarType out_dtype) {
  return at::empty(x.sizes(), x.options().dtype(out_dtype));
}

void op_sdpa_check_sticky_meta(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor, int64_t) {}

}  // namespace
}  // namespace volta_bf16

// ============================================================================
// TORCH_LIBRARY registrations
// ============================================================================

TORCH_LIBRARY(volta_bf16, m) {
  m.def("quantize_rows(Tensor x, int target_exp=15) -> (Tensor, Tensor)");
  m.def("quantize_rows_folded(Tensor x, Tensor col_exp, int target_exp=15) -> (Tensor, Tensor)");
  m.def("quantize_cols(Tensor x, int target_exp=15, Tensor? row_exp=None) -> (Tensor, Tensor)");
  m.def("epilogue_ldexp(Tensor c_fp32, Tensor ea, Tensor? eb=None, Tensor? bias=None, float alpha=1.0, float beta=0.0) -> Tensor");
  m.def("head_amax(Tensor x) -> Tensor");
  m.def("head_scale_cast(Tensor x, Tensor exp_i32, ScalarType out_dtype) -> Tensor");
  m.def("sdpa_check_sticky(Tensor amax_q, Tensor amax_k, Tensor eq, Tensor ek, Tensor(a!) sticky_flag, int limit=30) -> ()");
}

TORCH_LIBRARY_IMPL(volta_bf16, CUDA, m) {
  m.impl("quantize_rows", &volta_bf16::quantize_rows_cuda);
  m.impl("quantize_rows_folded", &volta_bf16::quantize_rows_folded_cuda);
  m.impl("quantize_cols", &volta_bf16::quantize_cols_cuda);
  m.impl("epilogue_ldexp", &volta_bf16::op_epilogue_ldexp_cuda);
  m.impl("head_amax", &volta_bf16::head_amax_cuda);
  m.impl("head_scale_cast", &volta_bf16::head_scale_cast_cuda);
  m.impl("sdpa_check_sticky", &volta_bf16::op_sdpa_check_sticky_cuda);
}

TORCH_LIBRARY_IMPL(volta_bf16, Meta, m) {
  m.impl("quantize_rows", &volta_bf16::op_quantize_rows_meta);
  m.impl("quantize_rows_folded", &volta_bf16::op_quantize_rows_folded_meta);
  m.impl("quantize_cols", &volta_bf16::op_quantize_cols_meta);
  m.impl("epilogue_ldexp", &volta_bf16::op_epilogue_ldexp_meta);
  m.impl("head_amax", &volta_bf16::op_head_amax_meta);
  m.impl("head_scale_cast", &volta_bf16::op_head_scale_cast_meta);
  m.impl("sdpa_check_sticky", &volta_bf16::op_sdpa_check_sticky_meta);
}

TORCH_LIBRARY_IMPL(aten, CUDA, m) {
  m.impl("mm", &volta_bf16::aten_mm_cuda);
  m.impl("mm.out", &volta_bf16::aten_mm_out_cuda);
  m.impl("addmm", &volta_bf16::aten_addmm_cuda);
  m.impl("addmm.out", &volta_bf16::aten_addmm_out_cuda);
  m.impl("bmm", &volta_bf16::aten_bmm_cuda);
  m.impl("bmm.out", &volta_bf16::aten_bmm_out_cuda);
  m.impl("baddbmm", &volta_bf16::aten_baddbmm_cuda);
  m.impl("baddbmm.out", &volta_bf16::aten_baddbmm_out_cuda);
}

// ============================================================================
// Pybind11 runtime control & introspection module
// ============================================================================

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("set_enabled", [](bool v) { volta_bf16::g_enabled.store(v, std::memory_order_release); });
  m.def("is_enabled", []() { return volta_bf16::g_enabled.load(std::memory_order_acquire); });
  m.def("set_force_all_gpus", [](bool v) { volta_bf16::g_force_all_gpus.store(v, std::memory_order_release); });
  m.def("set_config", [](int64_t cache_mb, int64_t chunk_mb, int64_t min_m,
                         int64_t skinny_max_m, int64_t narrow_dim, int64_t gemm_mode) {
    volta_bf16::g_cache_mb.store(cache_mb, std::memory_order_release);
    volta_bf16::g_chunk_mb.store(chunk_mb, std::memory_order_release);
    volta_bf16::g_min_m.store(min_m, std::memory_order_release);
    volta_bf16::g_skinny_max_m.store(skinny_max_m, std::memory_order_release);
    volta_bf16::g_narrow_dim.store(narrow_dim, std::memory_order_release);
    volta_bf16::g_gemm_mode.store(gemm_mode, std::memory_order_release);
    volta_bf16::g_cache.reset_budgets();
  });
  m.def("clear_cache", []() { volta_bf16::g_cache.clear(); });
  m.def("cache_info", [](int64_t device) {
    auto [entries, used, budget, ephem] = volta_bf16::g_cache.info(static_cast<int8_t>(device));
    py::dict d;
    d["entries"] = entries;
    d["used_bytes"] = used;
    d["budget_bytes"] = budget;
    d["ephemeral_bytes"] = ephem;
    return d;
  });
  m.def("get_stats", []() {
    py::dict d;
    d["gemm_tc_calls"] = volta_bf16::g_stats.gemm_tc_calls.load(std::memory_order_relaxed);
    d["gemm_sm75_fused_calls"] = volta_bf16::g_stats.gemm_sm75_fused_calls.load(std::memory_order_relaxed);
    d["gemm_skinny_fma_calls"] = volta_bf16::g_stats.gemm_skinny_fma_calls.load(std::memory_order_relaxed);
    d["gemm_fp32_narrow_calls"] = volta_bf16::g_stats.gemm_fp32_narrow_calls.load(std::memory_order_relaxed);
    d["gemm_native_passthrough_calls"] = volta_bf16::g_stats.gemm_native_passthrough_calls.load(std::memory_order_relaxed);
    d["bmm_tc_calls"] = volta_bf16::g_stats.bmm_tc_calls.load(std::memory_order_relaxed);
    d["cache_hits"] = volta_bf16::g_stats.cache_hits.load(std::memory_order_relaxed);
    d["cache_misses"] = volta_bf16::g_stats.cache_misses.load(std::memory_order_relaxed);
    d["cache_invalidations"] = volta_bf16::g_stats.cache_invalidations.load(std::memory_order_relaxed);
    d["cache_folded_hits"] = volta_bf16::g_stats.cache_folded_hits.load(std::memory_order_relaxed);
    d["ephemeral_hits"] = volta_bf16::g_stats.ephemeral_hits.load(std::memory_order_relaxed);
    d["n_chunked_calls"] = volta_bf16::g_stats.n_chunked_calls.load(std::memory_order_relaxed);
    return d;
  });
  m.def("reset_stats", []() { volta_bf16::g_stats.reset(); });
}
