// Thin service adapter over the unmodified, separately pinned HugeCTR module.
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include "nv_gpu_cache.cu"

using Huge = gpu_cache::gpu_cache<long long, uint64_t,
                                  std::numeric_limits<long long>::max(), 2, 32>;
static thread_local std::string huge_error_text;
struct HugeService {
  size_t capacity, maximum_request = 0;
  Huge cache;
  long long* missing_keys = nullptr;
  uint64_t* missing_indices = nullptr;
  float* missing_values = nullptr;
  size_t *missing_count = nullptr, *dump_count = nullptr;
  long long *host_keys = nullptr, *device_host_keys = nullptr;
  explicit HugeService(size_t cap) : capacity(cap), cache(cap / 64, 32) {
    if (!cap || cap % 64)
      throw std::runtime_error("capacity must be a multiple of 64");
    CUDA_CHECK(cudaMalloc(&missing_count, sizeof(size_t)));
    try {
      CUDA_CHECK(cudaMalloc(&dump_count, sizeof(size_t)));
    } catch (...) {
      (void)cudaFree(missing_count);
      throw;
    }
  }
  ~HugeService() {
    cudaFree(missing_keys);
    cudaFree(missing_indices);
    cudaFree(missing_values);
    cudaFree(missing_count);
    cudaFree(dump_count);
    if (host_keys) cudaFreeHost(host_keys);
  }
  void reserve(size_t n) {
    if (n <= maximum_request) return;
    long long* new_keys = nullptr;
    uint64_t* new_indices = nullptr;
    float* new_values = nullptr;
    try {
      CUDA_CHECK(cudaMalloc(&new_keys, n * sizeof(long long)));
      CUDA_CHECK(cudaMalloc(&new_indices, n * sizeof(uint64_t)));
      CUDA_CHECK(cudaMalloc(&new_values, n * 32 * sizeof(float)));
    } catch (...) {
      (void)cudaFree(new_values);
      (void)cudaFree(new_indices);
      (void)cudaFree(new_keys);
      throw;
    }
    std::swap(missing_keys, new_keys);
    std::swap(missing_indices, new_indices);
    std::swap(missing_values, new_values);
    maximum_request = n;
    (void)cudaFree(new_values);
    (void)cudaFree(new_indices);
    (void)cudaFree(new_keys);
  }
};
__global__ void huge_fetch(size_t misses, const long long* keys,
                           const uint64_t* indices, const float* backing,
                           float* missing_values, float* values, bool* found) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < misses * 32) {
    size_t row = i / 32, component = i % 32;
    float value = backing[keys[row] * 32 + component];
    missing_values[i] = value;
    values[indices[row] * 32 + component] = value;
    if (!component) found[indices[row]] = false;
  }
}
extern "C" {
const char* huge_error() { return huge_error_text.c_str(); }
void* huge_create(size_t cap) {
  try {
    return new HugeService(cap);
  } catch (const std::exception& e) {
    huge_error_text = e.what();
    return nullptr;
  }
}
void huge_delete(void* c) { delete static_cast<HugeService*>(c); }
int huge_readthrough(void* c, size_t n, const long long* keys,
                     const float* backing, float* values, bool* found) {
  try {
    auto& s = *static_cast<HugeService*>(c);
    s.reserve(n);
    CUDA_CHECK(cudaMemset(found, 1, n));
    s.cache.Query(keys, n, values, s.missing_indices, s.missing_keys,
                  s.missing_count, 0);
    size_t misses;
    CUDA_CHECK(cudaMemcpy(&misses, s.missing_count, sizeof(size_t),
                          cudaMemcpyDeviceToHost));
    if (misses) {
      huge_fetch<<<(misses * 32 + 255) / 256, 256>>>(
          misses, s.missing_keys, s.missing_indices, backing, s.missing_values,
          values, found);
      CUDA_CHECK(cudaGetLastError());
      s.cache.Replace(s.missing_keys, misses, s.missing_values, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
  } catch (const std::exception& e) {
    huge_error_text = e.what();
    return 1;
  }
}
int huge_metadata_host(void* c, size_t* count, long long** keys) {
  try {
    auto& s = *static_cast<HugeService*>(c);
    if (!s.host_keys) {
      CUDA_CHECK(cudaHostAlloc(&s.host_keys, s.capacity * sizeof(long long),
                               cudaHostAllocMapped));
      CUDA_CHECK(cudaHostGetDevicePointer(&s.device_host_keys, s.host_keys, 0));
    }
    s.cache.Dump(s.device_host_keys, s.dump_count, 0, s.capacity / 64, 0);
    CUDA_CHECK(cudaMemcpy(count, s.dump_count, sizeof(size_t),
                          cudaMemcpyDeviceToHost));
    if (*count > s.capacity)
      throw std::runtime_error("native dump exceeded capacity");
    *keys = s.host_keys;
    return 0;
  } catch (const std::exception& e) {
    huge_error_text = e.what();
    return 1;
  }
}
size_t huge_requested_device_bytes(void* c) {
  auto& s = *static_cast<HugeService*>(c);
  return s.capacity *
             (sizeof(long long) + 32 * sizeof(float) + sizeof(uint64_t)) +
         (s.capacity / 64) * sizeof(Huge::mutex) +
         sizeof(Huge::atomic_ref_counter_type) + 2 * sizeof(size_t) +
         s.maximum_request *
             (sizeof(long long) + sizeof(uint64_t) + 32 * sizeof(float));
}
}
