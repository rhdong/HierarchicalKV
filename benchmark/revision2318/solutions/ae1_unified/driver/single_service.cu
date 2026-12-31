// Parameterized complete single service (raw requests, constant batch score,
// pinned full D2H overlapped with the all-request upsert). Three builds:
//   AE1_LIBRARY_MODE        call public library methods of an unmodified core
//                           (method names via AE1_READ_METHOD/AE1_UPSERT_METHOD;
//                           AE1_READ_FORM_MISS_HANDLER passes the backing rows
//                           as a miss functor instead of a pointer argument);
//   AE1_DIAGNOSTIC_PHASES   same calls plus CUDA events between phases, for the
//                           separately labeled diagnostic pass only;
//   neither                 not built; overlay mode measures the frozen
//                           overlap_constant.cu, whose call sequence this
//                           file repeats.
// The call order, streams, synchronization and pinned-output check match
// overlap_constant.cu exactly.
#ifdef AE1_LIBRARY_MODE
#include <mutex>
#include "epoch_bridge.cu"
// Same cache object as overlap.cu, which needs the overlay's non-constant
// find_and_assign_scores and therefore cannot compile against a plain core.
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
// Exported so that loaders resolving the full overlay symbol set still work;
// library mode serves only the constant-score complete single service.
int epoch_readthrough_return(void*, size_t, K*, const V*, V*, bool*, const S*,
                             V*) {
  error = "library mode provides only epoch_readthrough_constant_return";
  return 1;
}
}
#else
#include "overlap.cu"
#endif

#include <chrono>

#ifndef AE1_READ_METHOD
#define AE1_READ_METHOD readthrough_and_assign_scores_constant
#endif
#ifndef AE1_UPSERT_METHOD
#define AE1_UPSERT_METHOD insert_or_assign
#endif
#define AE1_STRINGIFY_(x) #x
#define AE1_STRINGIFY(x) AE1_STRINGIFY_(x)

#ifdef AE1_READ_FORM_MISS_HANDLER
#define AE1_READ_FORM "miss-handler"
namespace ae1_read {
// Fills a missed row from the backing store exactly as the C8 overlay does
// (copy_vector: lane-strided element copy of backing + key * dim).
struct BackingRow {
  const V* backing;
  template <class Tile>
  __device__ void operator()(const Tile& g, size_t, const K& key, V* row,
                             size_t dim) const {
    const V* src = backing + static_cast<size_t>(key) * dim;
    for (size_t j = g.thread_rank(); j < dim; j += g.size()) row[j] = src[j];
  }
};
}  // namespace ae1_read
#else
#define AE1_READ_FORM "backing"
#endif

#ifdef AE1_DIAGNOSTIC_PHASES
// Event 0 before the read, 1 after it (stream 0); 2/3 around the D2H on the
// copy stream; 4 after the upsert (stream 0). Diagnostic builds only.
namespace ae1_diag {
constexpr int kEvents = 5;
cudaEvent_t events[kEvents] = {};
double host_enqueue_ms = 0, host_sync_ms = 0, host_total_ms = 0;
bool ready = false;
void ensure() {
  if (ready) return;
  for (auto& e : events) CUDA_CHECK(cudaEventCreate(&e));
  ready = true;
}
}  // namespace ae1_diag
#define AE1_MARK(i, stream) \
  CUDA_CHECK(cudaEventRecord(ae1_diag::events[i], stream))
#else
#define AE1_MARK(i, stream)
#endif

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
#ifdef AE1_DIAGNOSTIC_PHASES
    ae1_diag::ensure();
    auto host_start = std::chrono::steady_clock::now();
#endif
    AE1_MARK(0, 0);
#ifdef AE1_READ_FORM_MISS_HANDLER
    t.AE1_READ_METHOD(n, keys, out, found, constant_score, score_scratch, 0,
                      false, ae1_read::BackingRow{backing});
#else
    t.AE1_READ_METHOD(n, keys, backing, out, found, constant_score,
                      score_scratch, 0, false);
#endif
    AE1_MARK(1, 0);
    CUDA_CHECK(cudaEventRecord(c.output_ready, 0));
    CUDA_CHECK(cudaStreamWaitEvent(c.copy_stream, c.output_ready, 0));
    AE1_MARK(2, c.copy_stream);
    CUDA_CHECK(cudaMemcpyAsync(host_output, out, n * 32 * sizeof(V),
                               cudaMemcpyDeviceToHost, c.copy_stream));
    AE1_MARK(3, c.copy_stream);
    t.AE1_UPSERT_METHOD(n, keys, out, score_scratch, 0, false);
    AE1_MARK(4, 0);
#ifdef AE1_DIAGNOSTIC_PHASES
    auto host_enqueued = std::chrono::steady_clock::now();
#endif
    CUDA_CHECK(cudaDeviceSynchronize());
#ifdef AE1_DIAGNOSTIC_PHASES
    auto host_done = std::chrono::steady_clock::now();
    using ms = std::chrono::duration<double, std::milli>;
    ae1_diag::host_enqueue_ms = ms(host_enqueued - host_start).count();
    ae1_diag::host_sync_ms = ms(host_done - host_enqueued).count();
    ae1_diag::host_total_ms = ms(host_done - host_start).count();
#endif
    return 0;
  } catch (const std::exception& e) {
    error = e.what();
    return 1;
  }
}

extern "C" const char* epoch_single_service_methods() {
  return AE1_STRINGIFY(AE1_READ_METHOD) "," AE1_STRINGIFY(
      AE1_UPSERT_METHOD) ",read_form=" AE1_READ_FORM;
}

#ifdef AE1_DIAGNOSTIC_PHASES
extern "C" const char* epoch_diag_phase_names() {
  return "read_ms,upsert_ms,d2h_ms,read_to_d2h_start_ms,gpu_span_ms,"
         "d2h_end_after_upsert_ms,host_enqueue_ms,host_sync_wait_ms,"
         "host_call_ms";
}
// Phase times of the last completed call, in the order of the names above.
extern "C" int epoch_diag_last_phases(double* out, size_t count) {
  try {
    MERLIN_CHECK(ae1_diag::ready && count == 9, "no diagnostic call recorded");
    auto span = [](int a, int b) {
      float v = 0;
      CUDA_CHECK(
          cudaEventElapsedTime(&v, ae1_diag::events[a], ae1_diag::events[b]));
      return double(v);
    };
    const double read = span(0, 1), upsert = span(1, 4), d2h = span(2, 3);
    const double to_d2h = span(1, 2), end_upsert = span(0, 4);
    const double end_d2h = span(0, 3);
    out[0] = read;
    out[1] = upsert;
    out[2] = d2h;
    out[3] = to_d2h;
    out[4] = end_upsert > end_d2h ? end_upsert : end_d2h;
    out[5] = end_d2h - end_upsert;
    out[6] = ae1_diag::host_enqueue_ms;
    out[7] = ae1_diag::host_sync_ms;
    out[8] = ae1_diag::host_total_ms;
    return 0;
  } catch (const std::exception& e) {
    error = e.what();
    return 1;
  }
}
#endif
