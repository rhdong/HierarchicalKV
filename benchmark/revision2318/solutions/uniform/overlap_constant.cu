#include "overlap.cu"
extern "C" int epoch_readthrough_constant_return(void* p, size_t n, K* keys,
                                                 const V* backing, V* out,
                                                 bool* found, S* score_scratch,
                                                 S constant_score,
                                                 V* host_output) {
  try {
    auto& c = *static_cast<OverlapEpochCache*>(static_cast<EpochCache*>(p));
    std::lock_guard<std::mutex> guard(c.call_mutex);
    auto& t = c.table;
    cudaPointerAttributes attr{};
    CUDA_CHECK(cudaPointerGetAttributes(&attr, host_output));
    MERLIN_CHECK(attr.type == cudaMemoryTypeHost, "pinned output required");
    t.readthrough_and_assign_scores_constant(
        n, keys, backing, out, found, constant_score, score_scratch, 0, false);
    CUDA_CHECK(cudaEventRecord(c.output_ready, 0));
    CUDA_CHECK(cudaStreamWaitEvent(c.copy_stream, c.output_ready, 0));
    CUDA_CHECK(cudaMemcpyAsync(host_output, out, n * 32 * sizeof(V),
                               cudaMemcpyDeviceToHost, c.copy_stream));
    t.insert_or_assign(n, keys, out, score_scratch, 0, false);
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
  } catch (const std::exception& e) {
    error = e.what();
    return 1;
  }
}
