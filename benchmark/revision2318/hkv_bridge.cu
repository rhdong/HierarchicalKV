#include <chrono>
#include <cstdio>
#include <map>
#include <string>
#include <thread>
#include "merlin_hashtable.cuh"
using namespace nv::merlin;
using K = uint64_t;
using V = float;
using S = uint64_t;
struct CountAllocator : DefaultAllocator {
  std::map<void*, std::pair<MemoryType, size_t>> live;
  size_t current[4] = {}, peak[4] = {};
  void track(MemoryType t, void* p, size_t n) {
    live[p] = {t, n};
    current[t] += n;
    peak[t] = std::max(peak[t], current[t]);
  }
  void forget(void* p) {
    auto it = live.find(p);
    if (it != live.end()) {
      current[it->second.first] -= it->second.second;
      live.erase(it);
    }
  }
  void alloc(MemoryType t, void** p, size_t n,
             unsigned int f = cudaHostAllocDefault) override {
    DefaultAllocator::alloc(t, p, n, f);
    track(t, *p, n);
  }
  void alloc_async(MemoryType t, void** p, size_t n, cudaStream_t s) override {
    DefaultAllocator::alloc_async(t, p, n, s);
    track(t, *p, n);
  }
  void free(MemoryType t, void* p) override {
    forget(p);
    DefaultAllocator::free(t, p);
  }
  void free_async(MemoryType t, void* p, cudaStream_t s) override {
    forget(p);
    DefaultAllocator::free_async(t, p, s);
  }
};
struct Cache {
  CountAllocator alloc;
  HashTable<K, V, S, EvictStrategy::kLru> table;
  Cache(size_t cap) {
    HashTableOptions o;
    o.init_capacity = o.max_capacity = cap;
    o.dim = 32;
    o.max_bucket_size = 128;
    o.max_hbm_for_vectors = cap * 32 * 4;
    o.api_lock = true;
    table.init(o, &alloc);
  }
};
__global__ void gather_missing(size_t n, const K* keys, const V* backing,
                               const bool* found, V* values) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n * 32 && !found[i / 32])
    values[i] = backing[keys[i / 32] * 32 + i % 32];
}
static std::string error;
extern "C" {
void* hkv_create(size_t cap) {
  try {
    return new Cache(cap);
  } catch (const std::exception& e) {
    error = e.what();
    return nullptr;
  }
}
int hkv_find(void* c, size_t n, K* keys, V* out, bool* found) {
  try {
    static_cast<Cache*>(c)->table.find(n, keys, out, found, nullptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
  } catch (const std::exception& e) {
    error = e.what();
    return 1;
  }
}
int hkv_upsert(void* c, size_t n, K* keys, V* vals) {
  try {
    static_cast<Cache*>(c)->table.insert_or_assign(n, keys, vals, nullptr, 0,
                                                   false);
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
  } catch (const std::exception& e) {
    error = e.what();
    return 1;
  }
}
size_t hkv_export(void* c, size_t cap, K* keys, V* vals, S* scores) {
  auto n =
      static_cast<Cache*>(c)->table.export_batch(cap, 0, keys, vals, scores, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  return n;
}
size_t hkv_size(void* c) { return static_cast<Cache*>(c)->table.size(0); }
size_t hkv_bytes(void* c) {
  return static_cast<Cache*>(c)->alloc.current[Device];
}
const char* hkv_error() { return error.c_str(); }
// Complete read-through service. Both arms use the native TBE UVM allocation.
// Refresh all requested keys after the lookup; batch tie ordering remains a
// documented difference from native TBE's prefetch-time LRU update.
int hkv_readthrough(void* c, size_t n, K* keys, const V* backing, V* out,
                    bool* found, bool unique) {
  try {
    auto& t = static_cast<Cache*>(c)->table;
    t.find(n, keys, out, found, nullptr, 0);
    gather_missing<<<(n * 32 + 255) / 256, 256>>>(n, keys, backing, found, out);
    CUDA_CHECK(cudaGetLastError());
    t.insert_or_assign(n, keys, out, nullptr, 0, unique);
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
  } catch (const std::exception& e) {
    error = e.what();
    return 1;
  }
}
// Optional diagnostic: enqueue all three phases before polling their events.
// Preserve the original service and keep all diagnostic times out of rankings.
#ifdef HKV2318_STAGE_EVENTS
static void observe_service(Cache* cache, size_t n, K* keys, const V* backing,
                            V* out, bool* found, bool unique) {
  cudaEvent_t done[3];
  for (auto& event : done)
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
  std::fprintf(stderr, "enqueue=find\\n");
  cache->table.find(n, keys, out, found, nullptr, 0);
  CUDA_CHECK(cudaEventRecord(done[0]));
  std::fprintf(stderr, "enqueue=gather\\n");
  gather_missing<<<(n * 32 + 255) / 256, 256>>>(n, keys, backing, found, out);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventRecord(done[1]));
  std::fprintf(stderr, "enqueue=upsert\\n");
  cache->table.insert_or_assign(n, keys, out, nullptr, 0, unique);
  CUDA_CHECK(cudaEventRecord(done[2]));
  std::fprintf(stderr, "enqueue=complete\\n");
  for (int i = 0; i < 3; ++i) {
    while (true) {
      auto result = cudaEventQuery(done[i]);
      if (result == cudaSuccess) break;
      if (result != cudaErrorNotReady) CUDA_CHECK(result);
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    std::fprintf(stderr, "complete=%s\\n",
                 i == 0 ? "find" : (i == 1 ? "gather" : "upsert"));
    CUDA_CHECK(cudaEventDestroy(done[i]));
  }
  CUDA_CHECK(cudaDeviceSynchronize());
}
#endif
// Diagnostic-only synchronous boundaries. This is never a performance arm.
int hkv_readthrough_diagnostic(void* c, size_t n, K* keys, const V* backing,
                               V* out, bool* found, bool unique) {
  try {
#ifdef HKV2318_STAGE_EVENTS
    observe_service(static_cast<Cache*>(c), n, keys, backing, out, found,
                    unique);
    return 0;
#endif
    auto& t = static_cast<Cache*>(c)->table;
    std::fprintf(stderr, "native_phase=find_begin\n");
    std::fflush(stderr);
    t.find(n, keys, out, found, nullptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::fprintf(stderr, "native_phase=find_end gather_begin\n");
    std::fflush(stderr);
    gather_missing<<<(n * 32 + 255) / 256, 256>>>(n, keys, backing, found, out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::fprintf(stderr, "native_phase=gather_end upsert_begin\n");
    std::fflush(stderr);
    t.insert_or_assign(n, keys, out, nullptr, 0, unique);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::fprintf(stderr, "native_phase=upsert_end\n");
    std::fflush(stderr);
    return 0;
  } catch (const std::exception& e) {
    error = e.what();
    return 1;
  }
}
int hkv_managed_info(void* p) {
  cudaPointerAttributes a;
  if (cudaPointerGetAttributes(&a, p) != cudaSuccess) return -1;
  return int(a.type);
}
int hkv_backing_to_cpu(void* p, size_t bytes) {
#if CUDART_VERSION >= 13000
  cudaMemLocation location = {cudaMemLocationTypeHost, 0};
  auto rc = cudaMemPrefetchAsync(p, bytes, location, 0, 0);
#else
  auto rc = cudaMemPrefetchAsync(p, bytes, cudaCpuDeviceId, 0);
#endif
  if (rc != cudaSuccess) return int(rc);
  return int(cudaDeviceSynchronize());
}
size_t hkv_peak_bytes(void* c) {
  return static_cast<Cache*>(c)->alloc.peak[Device];
}
void hkv_delete(void* c) { delete static_cast<Cache*>(c); }
}
