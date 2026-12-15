#include <map>
#include <string>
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
void hkv_delete(void* c) { delete static_cast<Cache*>(c); }
}
