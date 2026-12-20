#include <algorithm>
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
__global__ void gather_missing(size_t n, const K* keys, const V* backing,
                               const bool* found, V* values) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n * 32 && !found[i / 32])
    values[i] = backing[keys[i / 32] * 32 + i % 32];
}
static thread_local std::string error;
extern "C" {
const char* hkv_error() { return error.c_str(); }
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
}
