#include <mutex>
#include "hugectr_serial.cu"
struct OverlapHugeService : HugeService {
  std::mutex call_mutex;
  cudaStream_t copy_stream = nullptr;
  cudaEvent_t output_ready = nullptr;
  explicit OverlapHugeService(size_t cap) : HugeService(cap) {
    CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
    try {
      CUDA_CHECK(
          cudaEventCreateWithFlags(&output_ready, cudaEventDisableTiming));
    } catch (...) {
      (void)cudaStreamDestroy(copy_stream);
      throw;
    }
  }
  ~OverlapHugeService() {
    cudaStreamDestroy(copy_stream);
    cudaEventDestroy(output_ready);
  }
};
extern "C" {
void* huge_overlap_create(size_t cap) {
  try {
    return static_cast<HugeService*>(new OverlapHugeService(cap));
  } catch (const std::exception& e) {
    huge_error_text = e.what();
    return nullptr;
  }
}
void huge_overlap_delete(void* p) {
  delete static_cast<OverlapHugeService*>(static_cast<HugeService*>(p));
}
int huge_readthrough_return(void* p, size_t n, const long long* keys,
                            const float* backing, float* values, bool* found,
                            float* host_output) {
  try {
    auto& s = *static_cast<OverlapHugeService*>(static_cast<HugeService*>(p));
    std::lock_guard<std::mutex> call_guard(s.call_mutex);
    s.reserve(n);
    cudaPointerAttributes attr{};
    CUDA_CHECK(cudaPointerGetAttributes(&attr, host_output));
    if (attr.type != cudaMemoryTypeHost)
      throw std::runtime_error("pinned output required");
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
    }
    CUDA_CHECK(cudaEventRecord(s.output_ready, 0));
    CUDA_CHECK(cudaStreamWaitEvent(s.copy_stream, s.output_ready, 0));
    CUDA_CHECK(cudaMemcpyAsync(host_output, values, n * 32 * sizeof(float),
                               cudaMemcpyDeviceToHost, s.copy_stream));
    if (misses) s.cache.Replace(s.missing_keys, misses, s.missing_values, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
  } catch (const std::exception& e) {
    huge_error_text = e.what();
    return 1;
  }
}
}
