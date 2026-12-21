// Explicit batch-epoch LRU control; the pinned library is unchanged.
#include "hkv_bridge.cu"
#ifdef AE1_CANDIDATE_OPTIONS
#include "candidate_options_manifest.h"
#endif

struct EpochCache {
  CountAllocator alloc;
  HashTable<K, V, S, EvictStrategy::kCustomized> table;
  bool dual;
  size_t capacity;
  K *audit_keys = nullptr, *audit_device_keys = nullptr;
  S *audit_scores = nullptr, *audit_device_scores = nullptr;
  unsigned long long* audit_count = nullptr;
  explicit EpochCache(size_t cap, bool dual = false)
      : dual(dual), capacity(cap) {
    HashTableOptions o;
    o.init_capacity = o.max_capacity = cap;
    o.dim = 32;
    o.max_bucket_size = 128;
    o.table_mode = dual ? TableMode::kMemory : TableMode::kThroughput;
    o.max_hbm_for_vectors = dual ? 0 : cap * 32 * sizeof(V);
    o.api_lock = true;
#ifdef AE1_CANDIDATE_OPTIONS
#include "candidate_options.inc"
#endif
    table.init(o, &alloc);
    MERLIN_CHECK(table.capacity() == cap, "audit capacity must match table");
  }
  ~EpochCache() {
    if (audit_keys) alloc.free(Pinned, audit_keys);
    if (audit_scores) alloc.free(Pinned, audit_scores);
    if (audit_count) alloc.free(Device, audit_count);
  }
  void prepare_audit() {
    if (audit_keys) return;
    K *new_keys = nullptr, *new_device_keys = nullptr;
    S *new_scores = nullptr, *new_device_scores = nullptr;
    unsigned long long* new_count = nullptr;
    try {
      alloc.alloc(Pinned, reinterpret_cast<void**>(&new_keys),
                  capacity * sizeof(K), cudaHostAllocMapped);
      alloc.alloc(Pinned, reinterpret_cast<void**>(&new_scores),
                  capacity * sizeof(S), cudaHostAllocMapped);
      alloc.alloc(Device, reinterpret_cast<void**>(&new_count),
                  sizeof(unsigned long long));
      CUDA_CHECK(cudaHostGetDevicePointer(
          reinterpret_cast<void**>(&new_device_keys), new_keys, 0));
      CUDA_CHECK(cudaHostGetDevicePointer(
          reinterpret_cast<void**>(&new_device_scores), new_scores, 0));
    } catch (...) {
      // Attempt every rollback even if an allocator free reports an error;
      // preserve the original allocation/mapping failure for the caller.
      auto rollback = [&](MemoryType kind, void* buffer) noexcept {
        try {
          if (buffer) alloc.free(kind, buffer);
        } catch (...) {
        }
      };
      rollback(Device, new_count);
      rollback(Pinned, new_scores);
      rollback(Pinned, new_keys);
      throw;
    }
    audit_keys = new_keys;
    audit_scores = new_scores;
    audit_count = new_count;
    audit_device_keys = new_device_keys;
    audit_device_scores = new_device_scores;
  }
};

// Read-only quiescent traversal: audit metadata goes directly to mapped host
// buffers, avoiding a cache-sized value export that would distort HBM budgets.
struct MetadataAudit {
  K* keys;
  S* scores;
  unsigned long long* count;
  template <int GroupSize>
  __device__ void operator()(const K& key, V*, S* score,
                             cg::thread_block_tile<GroupSize>&) {
    if (!IS_RESERVED_KEY<K>(key)) {
      auto i = atomicAdd(count, 1ULL);
      keys[i] = key;
      scores[i] = *score;
    }
  }
};

extern "C" {
const char* epoch_candidate_options_json() {
#ifdef AE1_CANDIDATE_OPTIONS
  return AE1_CANDIDATE_OPTIONS_JSON;
#else
  return "{}";
#endif
}
void* epoch_create(size_t cap) {
  try {
    return new EpochCache(cap);
  } catch (const std::exception& e) {
    error = e.what();
    return nullptr;
  }
}
void* epoch_create_dual(size_t cap) {
  try {
    return new EpochCache(cap, true);
  } catch (const std::exception& e) {
    error = e.what();
    return nullptr;
  }
}
int epoch_readthrough(void* c, size_t n, K* keys, const V* backing, V* out,
                      bool* found, const S* scores) {
  try {
    auto& cache = *static_cast<EpochCache*>(c);
    auto& t = cache.table;
    // Missing keys are ignored by assign_scores. Every initial hit is protected
    // with the current batch epoch before any miss can evict an old entry.
    // Dual mode supports find and insert_or_assign only. Its native control
    // refreshes through the latter, after lookup; do not claim pre-protection.
    if (!cache.dual) t.assign_scores(n, keys, scores, 0, false);
    t.find(n, keys, out, found, nullptr, 0);
    gather_missing<<<(n * 32 + 255) / 256, 256>>>(n, keys, backing, found, out);
    CUDA_CHECK(cudaGetLastError());
    t.insert_or_assign(n, keys, out, scores, 0, cache.dual);
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
  } catch (const std::exception& e) {
    error = e.what();
    return 1;
  }
}
size_t epoch_export(void* c, size_t cap, K* keys, V* values, S* scores) {
  auto n = static_cast<EpochCache*>(c)->table.export_batch(cap, 0, keys, values,
                                                           scores, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  return n;
}
int epoch_metadata_host(void* c, size_t* count, K** keys, S** scores) {
  try {
    auto& cache = *static_cast<EpochCache*>(c);
    cache.prepare_audit();
    CUDA_CHECK(cudaMemset(cache.audit_count, 0, sizeof(unsigned long long)));
    MetadataAudit audit{cache.audit_device_keys, cache.audit_device_scores,
                        cache.audit_count};
    cache.table.for_each(0, cache.capacity, audit, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(count, cache.audit_count, sizeof(size_t),
                          cudaMemcpyDeviceToHost));
    MERLIN_CHECK(*count == cache.table.size(0),
                 "metadata audit must cover every resident");
    *keys = cache.audit_keys;
    *scores = cache.audit_scores;
    return 0;
  } catch (const std::exception& e) {
    error = e.what();
    return 1;
  }
}
size_t epoch_size(void* c) {
  return static_cast<EpochCache*>(c)->table.size(0);
}
size_t epoch_bytes(void* c) {
  return static_cast<EpochCache*>(c)->alloc.current[Device];
}
size_t epoch_peak_bytes(void* c) {
  return static_cast<EpochCache*>(c)->alloc.peak[Device];
}
int epoch_allocation_state(void* c, size_t* current, size_t* peak) {
  auto& alloc = static_cast<EpochCache*>(c)->alloc;
  for (int i = 0; i < 4; ++i) {
    current[i] = alloc.current[i];
    peak[i] = alloc.peak[i];
  }
  return 0;
}
void epoch_delete(void* c) { delete static_cast<EpochCache*>(c); }
int epoch_clear(void* c) {
  try {
    static_cast<EpochCache*>(c)->table.clear(0);
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
  } catch (const std::exception& e) {
    error = e.what();
    return 1;
  }
}
int epoch_pool_state(size_t* reserved, size_t* used, size_t* high) {
  cudaMemPool_t pool;
  auto rc = cudaDeviceGetDefaultMemPool(&pool, 0);
  if (rc != cudaSuccess) return int(rc);
  rc = cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent,
                               reserved);
  if (rc != cudaSuccess) return int(rc);
  rc = cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, used);
  if (rc != cudaSuccess) return int(rc);
  return int(
      cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemHigh, high));
}
int epoch_memory_info(size_t* free_bytes, size_t* total_bytes) {
  return int(cudaMemGetInfo(free_bytes, total_bytes));
}
}
