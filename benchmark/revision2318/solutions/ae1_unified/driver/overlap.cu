#include <mutex>
#include "epoch_bridge.cu"
struct OverlapEpochCache : EpochCache {
  std::mutex call_mutex;
  cudaStream_t copy_stream = nullptr;
  cudaEvent_t output_ready = nullptr;
  explicit OverlapEpochCache(size_t cap) : EpochCache(cap) {
    CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
    try {
      CUDA_CHECK(
          cudaEventCreateWithFlags(&output_ready, cudaEventDisableTiming));
    } catch (...) {
      (void)cudaStreamDestroy(copy_stream);
      throw;
    }
  }
  ~OverlapEpochCache() {
    cudaStreamDestroy(copy_stream);
    cudaEventDestroy(output_ready);
  }
};
extern "C" {
void* epoch_overlap_create(size_t cap) {
  try {
    return static_cast<EpochCache*>(new OverlapEpochCache(cap));
  } catch (const std::exception& e) {
    error = e.what();
    return nullptr;
  }
}
void epoch_overlap_delete(void* p) {
  delete static_cast<OverlapEpochCache*>(static_cast<EpochCache*>(p));
}
int epoch_readthrough_return(void* p, size_t n, K* keys, const V* backing,
                             V* out, bool* found, const S* scores,
                             V* host_output) {
  try {
    auto& c = *static_cast<OverlapEpochCache*>(static_cast<EpochCache*>(p));
    auto& t = c.table;
    std::lock_guard<std::mutex> call_guard(c.call_mutex);
    cudaPointerAttributes attr{};
    CUDA_CHECK(cudaPointerGetAttributes(&attr, host_output));
    MERLIN_CHECK(attr.type == cudaMemoryTypeHost,
                 "overlap requires pinned host output");
    t.find_and_assign_scores(n, keys, out, found, scores, 0, false);
    gather_missing<<<(n * 32 + 255) / 256, 256>>>(n, keys, backing, found, out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(c.output_ready, 0));
    CUDA_CHECK(cudaStreamWaitEvent(c.copy_stream, c.output_ready, 0));
    CUDA_CHECK(cudaMemcpyAsync(host_output, out, n * 32 * sizeof(V),
                               cudaMemcpyDeviceToHost, c.copy_stream));
    // Copy and upsert both read the completed output. Every original request,
    // score update and cache write is still executed; both finish before
    // return.
    t.insert_or_assign(n, keys, out, scores, 0, false);
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
  } catch (const std::exception& e) {
    error = e.what();
    return 1;
  }
}
}
