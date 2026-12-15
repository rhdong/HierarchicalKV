// Explicit batch-epoch LRU control; the pinned library is unchanged.
#include "hkv_bridge.cu"

struct EpochCache {
  CountAllocator alloc;
  HashTable<K, V, S, EvictStrategy::kCustomized> table;
  explicit EpochCache(size_t cap) {
    HashTableOptions o;
    o.init_capacity = o.max_capacity = cap;
    o.dim = 32;
    o.max_bucket_size = 128;
    o.max_hbm_for_vectors = cap * 32 * sizeof(V);
    o.api_lock = true;
    table.init(o, &alloc);
  }
};

extern "C" {
void* epoch_create(size_t cap) {
  try {
    return new EpochCache(cap);
  } catch (const std::exception& e) {
    error = e.what();
    return nullptr;
  }
}
int epoch_readthrough(void* c, size_t n, K* keys, const V* backing, V* out,
                      bool* found, const S* scores) {
  try {
    auto& t = static_cast<EpochCache*>(c)->table;
    // Missing keys are ignored by assign_scores. Every initial hit is protected
    // with the current batch epoch before any miss can evict an old entry.
    t.assign_scores(n, keys, scores, 0, true);
    t.find(n, keys, out, found, nullptr, 0);
    gather_missing<<<(n * 32 + 255) / 256, 256>>>(n, keys, backing, found, out);
    CUDA_CHECK(cudaGetLastError());
    t.insert_or_assign(n, keys, out, scores, 0, true);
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
size_t epoch_size(void* c) {
  return static_cast<EpochCache*>(c)->table.size(0);
}
size_t epoch_bytes(void* c) {
  return static_cast<EpochCache*>(c)->alloc.current[Device];
}
size_t epoch_peak_bytes(void* c) {
  return static_cast<EpochCache*>(c)->alloc.peak[Device];
}
void epoch_delete(void* c) { delete static_cast<EpochCache*>(c); }
}
