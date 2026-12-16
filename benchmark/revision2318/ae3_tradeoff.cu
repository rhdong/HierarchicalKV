#include <chrono>
#include <cstring>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>
#include "merlin_hashtable.cuh"
#include "zipf_original.hpp"
using namespace nv::merlin;
using V = float;
using S = uint64_t;
void require(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}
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
constexpr size_t DIM = 32, CAP = 16384;
static size_t BUCKET = 128;
static uint64_t QUERY_SEED = 12345;
__global__ void reference_hashes(K* hashes, size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) hashes[i] = Murmur3HashDevice(K(i));
}
// Quality-only CPU control using the exact GPU hash. This intentionally picks
// one of the two candidate buckets randomly, without load/score selection.
// Its execution time is never compared with a GPU implementation.
std::pair<size_t, size_t> random_reference(
    const std::vector<K>& trace, const std::vector<K>& query,
    const std::vector<std::pair<S, K>>& rank, uint64_t seed) {
  K* device_hashes;
  CUDA_CHECK(cudaMalloc(&device_hashes, CAP * 10 * sizeof(K)));
  reference_hashes<<<(CAP * 10 + 255) / 256, 256>>>(device_hashes, CAP * 10);
  std::vector<K> hashes(CAP * 10);
  CUDA_CHECK(cudaMemcpy(hashes.data(), device_hashes, hashes.size() * sizeof(K),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(device_hashes));
  std::vector<std::vector<std::pair<S, K>>> buckets(CAP / 128);
  std::mt19937_64 rng(seed);
  S score = 0;
  for (K key : trace) {
    ++score;
    size_t first = uint32_t(hashes[key]) % buckets.size();
    size_t second = uint32_t(hashes[key] >> 32) % buckets.size();
    if (first == second) second = (second + 1) % buckets.size();
    bool present = false;
    for (size_t candidate : {first, second})
      for (auto& entry : buckets[candidate])
        if (entry.second == key) {
          entry.first = score;
          present = true;
        }
    if (present) continue;
    auto& bucket = buckets[(rng() & 1) ? first : second];
    if (bucket.size() < 128)
      bucket.push_back({score, key});
    else
      *std::min_element(bucket.begin(), bucket.end()) = {score, key};
  }
  std::set<K> resident;
  for (const auto& bucket : buckets)
    for (const auto& entry : bucket) resident.insert(entry.second);
  size_t hits = 0, retained = 0;
  for (K key : query) hits += resident.count(key);
  for (size_t i = 0; i < std::min(CAP, rank.size()); ++i)
    retained += resident.count(rank[i].second);
  return {hits, retained};
}
__global__ void return_misses(size_t n, const K* keys, const bool* found,
                              const V* backing, V* values) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n * DIM && !found[i / DIM])
    values[i] = backing[keys[i / DIM] * DIM + i % DIM];
}
struct Buffers {
  K* k;
  S* s;
  V* v;
  bool* f;
  Buffers() {
    CUDA_CHECK(cudaMalloc(&k, CAP * sizeof(K)));
    CUDA_CHECK(cudaMalloc(&s, CAP * sizeof(S)));
    CUDA_CHECK(cudaMalloc(&v, CAP * DIM * sizeof(V)));
    CUDA_CHECK(cudaMalloc(&f, CAP));
  }
  ~Buffers() {
    cudaFree(k);
    cudaFree(s);
    cudaFree(v);
    cudaFree(f);
  }
  void upload(const std::vector<K>& keys, const std::vector<S>& scores) {
    std::vector<V> vals(keys.size() * DIM);
    for (size_t i = 0; i < keys.size(); i++)
      for (size_t j = 0; j < DIM; j++) vals[i * DIM + j] = V(keys[i] * DIM + j);
    CUDA_CHECK(cudaMemcpy(k, keys.data(), keys.size() * sizeof(K),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(s, scores.data(), scores.size() * sizeof(S),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(v, vals.data(), vals.size() * sizeof(V),
                          cudaMemcpyHostToDevice));
  }
};
template <int Policy>
void run(TableMode mode, bool quality, uint64_t seed) {
  size_t before_free, before_total;
  CUDA_CHECK(cudaMemGetInfo(&before_free, &before_total));
  CountAllocator alloc;
  HashTableOptions opts;
  opts.init_capacity = opts.max_capacity = CAP;
  opts.dim = DIM;
  opts.max_bucket_size = BUCKET;
  opts.table_mode = mode;
  opts.max_hbm_for_vectors =
      mode == TableMode::kMemory ? 0 : CAP * DIM * sizeof(V);
  opts.api_lock = true;
  HashTable<K, V, S, Policy> t;
  t.init(opts, &alloc);
  require(alloc.current[Pinned] == 0, "table vectors unexpectedly pinned");
  for (auto kv : alloc.live)
    if (kv.second.first == Device) {
      cudaPointerAttributes a;
      CUDA_CHECK(cudaPointerGetAttributes(&a, kv.first));
      require(a.type == cudaMemoryTypeDevice,
              "allocator device placement mismatch");
    }
  Buffers b;
  OccupyResult* d_out;
  CUDA_CHECK(cudaMalloc(&d_out, 256 * sizeof(OccupyResult)));
  size_t evicts = 0, refused = 0;
  std::set<K> prefill;
  std::map<K, S> freq, latest;
  std::vector<K> trace;
  if (quality) {
    for (K k = 0; k < CAP; k++) trace.push_back(k);
    ZipfianGenerator z(CAP * 10, .99, seed);
    for (size_t i = 0; i < CAP * 5; i++) trace.push_back(z.next());
  } else {
    trace = {1, 2, 1, 3, 1, 2, 4, 1, 4, 2};
  }
  std::vector<std::vector<K>> batches;
  std::vector<K> batch;
  std::set<K> seen;
  for (K k : trace) {
    if (seen.count(k) || batch.size() == 256) {
      batches.push_back(batch);
      batch.clear();
      seen.clear();
    }
    batch.push_back(k);
    seen.insert(k);
  }
  if (!batch.empty()) batches.push_back(batch);
  V* backing;
  CUDA_CHECK(
      cudaHostAlloc(&backing, CAP * 10 * DIM * sizeof(V), cudaHostAllocMapped));
  for (size_t i = 0; i < CAP * 10 * DIM; ++i) backing[i] = V(i);
  V* device_backing;
  CUDA_CHECK(cudaHostGetDevicePointer(&device_backing, backing, 0));
  cudaEvent_t begin, end;
  CUDA_CHECK(cudaEventCreate(&begin));
  CUDA_CHECK(cudaEventCreate(&end));
  double device_ms = 0, api_s = 0;
  size_t logical = 0, submissions = 0;
  auto start = std::chrono::steady_clock::now();
  // Contiguous unique segments retain every logical request and per-key order.
  // Service time includes vector preparation, H2D, API/lock, kernel and sync.
  for (auto& batch : batches) {
    std::vector<S> scores;
    for (K k : batch) {
      ++logical;
      freq[k]++;
      latest[k] = logical;
      scores.push_back(Policy == EvictStrategy::kLfu ? 1 : logical);
    }
    b.upload(batch, scores);
    auto api_begin = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaEventRecord(begin));
    if constexpr (Policy == EvictStrategy::kCustomized) {
      if (BUCKET == 128)
        t.template insert_or_assign_impl<EvictStrategy::kCustomized>(
            batch.size(), b.k, b.v, b.s, 0, true, false, d_out);
      else
        t.insert_or_assign(batch.size(), b.k, b.v, b.s, 0, true);
    } else
      t.insert_or_assign(batch.size(), b.k, b.v, nullptr, 0, true);
    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaEventSynchronize(end));
    float elapsed_ms;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, begin, end));
    device_ms += elapsed_ms;
    api_s += std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                           api_begin)
                 .count();
    ++submissions;
    if constexpr (Policy == EvictStrategy::kCustomized) {
      if (BUCKET == 128) {
        std::vector<OccupyResult> outcomes(batch.size());
        CUDA_CHECK(cudaMemcpy(outcomes.data(), d_out,
                              outcomes.size() * sizeof(OccupyResult),
                              cudaMemcpyDeviceToHost));
        for (auto r : outcomes) {
          evicts += r == OccupyResult::EVICT;
          refused += r == OccupyResult::REFUSED;
        }
      }
    }
    if (logical == CAP) {
      auto n = t.export_batch(CAP, 0, b.k, b.v, b.s, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<K> ks(n);
      CUDA_CHECK(
          cudaMemcpy(ks.data(), b.k, n * sizeof(K), cudaMemcpyDeviceToHost));
      prefill.insert(ks.begin(), ks.end());
      device_ms = 0;
      api_s = 0;
      start = std::chrono::steady_clock::now();
    }
  }

  double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  auto n = t.export_batch(CAP, 0, b.k, b.v, b.s, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<K> keys(n);
  std::vector<S> scores(n);
  std::vector<V> values(n * DIM);
  CUDA_CHECK(
      cudaMemcpy(keys.data(), b.k, n * sizeof(K), cudaMemcpyDeviceToHost));
  CUDA_CHECK(
      cudaMemcpy(scores.data(), b.s, n * sizeof(S), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(values.data(), b.v, n * DIM * sizeof(V),
                        cudaMemcpyDeviceToHost));
  std::set<K> actual(keys.begin(), keys.end());
  require(actual.size() == n, "duplicate exported keys");
  size_t bad = 0;
  for (size_t i = 0; i < n; i++) {
    require(latest.count(keys[i]), "unrequested key");
    for (size_t j = 0; j < DIM; j++)
      if (values[i * DIM + j] != V(keys[i] * DIM + j)) ++bad;
    if (!quality)
      require(scores[i] == (Policy == EvictStrategy::kLfu ? freq[keys[i]]
                                                          : latest[keys[i]]),
              "score oracle mismatch");
    if (quality && Policy == EvictStrategy::kCustomized)
      require(scores[i] == latest[keys[i]], "latest score mismatch");
  }
  require(bad == 0, "value oracle mismatch");
  if (!quality) require(n == freq.size(), "small table lost key");
  std::vector<std::pair<S, K>> rank;
  for (auto kv : latest) rank.push_back({kv.second, kv.first});
  std::sort(rank.rbegin(), rank.rend());
  size_t retained = 0;
  for (size_t i = 0; i < std::min(CAP, rank.size()); i++)
    retained += actual.count(rank[i].second);
  ZipfianGenerator query(CAP * 10, .99, QUERY_SEED);
  std::vector<K> q(8192);
  std::vector<S> dummy(q.size());
  for (auto& k : q) k = query.next();
  b.upload(q, dummy);
  auto service_begin = std::chrono::steady_clock::now();
  CUDA_CHECK(cudaEventRecord(begin));
  t.find(q.size(), b.k, b.v, b.f, nullptr, 0);
  CUDA_CHECK(cudaEventRecord(end));
  CUDA_CHECK(cudaEventSynchronize(end));
  float find_ms;
  CUDA_CHECK(cudaEventElapsedTime(&find_ms, begin, end));
  auto find_s = std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              service_begin)
                    .count();
  return_misses<<<(q.size() * DIM + 255) / 256, 256>>>(q.size(), b.k, b.f,
                                                       backing, b.v);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<unsigned char> found(q.size());
  std::vector<V> out(q.size() * DIM);
  CUDA_CHECK(cudaMemcpy(found.data(), b.f, q.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(out.data(), b.v, out.size() * sizeof(V),
                        cudaMemcpyDeviceToHost));
  double readthrough_s = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - service_begin)
                             .count();
  size_t fa_hits = 0;
  std::set<K> ideal;
  for (size_t i = 0; i < std::min(CAP, rank.size()); ++i)
    ideal.insert(rank[i].second);
  for (K k : q) fa_hits += ideal.count(k);
  size_t hits = 0;
  for (size_t i = 0; i < q.size(); i++) {
    require(bool(found[i]) == bool(actual.count(q[i])),
            "found flag mismatch against export");
    hits += found[i];
    for (size_t j = 0; j < DIM; j++)
      require(out[i * DIM + j] == V(q[i] * DIM + j), "full return mismatch");
  }
  size_t evicted_prefill = 0;
  for (K k : prefill) evicted_prefill += !actual.count(k);
  require(evicted_prefill > 0, "no proven eviction of prefill keys");
  if constexpr (Policy == EvictStrategy::kCustomized)
    if (BUCKET == 128) require(evicts > 0, "no actual EVICT outcome");
  size_t after_free, after_total;
  CUDA_CHECK(cudaMemGetInfo(&after_free, &after_total));
  require(
      before_free >= after_free && before_free - after_free <= 64 * 1024 * 1024,
      "64MiB device allocation envelope exceeded");
  auto random = random_reference(trace, q, rank, seed + 1000003);
  std::cout
      << "{\"phase\":\""
      << (quality ? "ae3_manybucket_ordered_segments" : "duplicate_small_table")
      << "\",\"mode\":\"" << (mode == TableMode::kMemory ? "dual" : "single")
      << "\",\"policy\":" << Policy << ",\"seed\":" << seed
      << ",\"logical_requests\":" << logical
      << ",\"submissions\":" << submissions << ",\"capacity\":" << CAP
      << ",\"occupancy\":" << n << ",\"queries\":" << q.size()
      << ",\"hits\":" << hits << ",\"misses\":" << q.size() - hits
      << ",\"retained_caller_top_capacity\":" << retained
      << ",\"distinct_requested\":" << freq.size()
      << ",\"hbm_current_bytes\":" << alloc.current[Device]
      << ",\"hbm_peak_bytes\":" << alloc.peak[Device]
      << ",\"pinned_current_bytes\":" << alloc.current[Pinned]
      << ",\"actual_pure_hbm\":true,\"write_service_wall_seconds\":" << seconds
      << ",\"write_service_keys_per_s\":" << (logical - CAP) / seconds
      << ",\"timed_logical_requests\":" << logical - CAP
      << ",\"explicit_evictions\":"
      << ((Policy == EvictStrategy::kCustomized && BUCKET == 128)
              ? std::to_string(evicts)
              : "null")
      << ",\"refused\":"
      << ((Policy == EvictStrategy::kCustomized && BUCKET == 128)
              ? std::to_string(refused)
              : "null")
      << ",\"prefill_keys_evicted_lower_bound\":" << evicted_prefill
      << ",\"hbm_envelope_bytes\":67108864,\"observed_device_delta_bytes\":"
      << before_free - after_free << ",\"buckets\":" << CAP / BUCKET
      << ",\"query_seed\":" << QUERY_SEED << ",\"bucket_slots\":" << BUCKET
      << ",\"write_device_event_ms\":" << device_ms
      << ",\"write_api_sync_s\":" << api_s << ",\"find_event_ms\":" << find_ms
      << ",\"find_api_sync_s\":" << find_s
      << ",\"snapshot_readthrough_cpu_return_s\":" << readthrough_s
      << ",\"fully_associative_latest_hits\":" << fa_hits
      << ",\"random_two_choice_cpu_hits\":" << random.first
      << ",\"random_two_choice_cpu_retained\":" << random.second
      << ",\"random_control_timing_comparable\":false"
#ifdef HKV2318_RANDOM_FULL_PAIR
      << ",\"gpu_full_pair_choice\":\"pseudorandom_bucket_local_min\""
#else
      << ",\"gpu_full_pair_choice\":\"lower_bucket_min_score\""
#endif
      << ",\"miss_backing_pinned_bytes\":" << CAP * 10 * DIM * sizeof(V)
      << ",\"formal_admissible\":false,\"correct\":true}" << std::endl;
  CUDA_CHECK(cudaFreeHost(backing));
  CUDA_CHECK(cudaEventDestroy(begin));
  CUDA_CHECK(cudaEventDestroy(end));
  CUDA_CHECK(cudaFree(d_out));
}
int main(int argc, char** argv) {
  try {
    require(argc == 6,
            "usage: ae3 <single|dual|wide> <counter|lru> <write-seed> "
            "<query-seed> <128|256>");
    QUERY_SEED = std::stoull(argv[4]);
    BUCKET = std::stoull(argv[5]);
    require(BUCKET == 128 || BUCKET == 256, "invalid bucket");
    require(std::string(argv[1]) != "dual" || BUCKET == 128,
            "dual uses 128 slots");
    cudaDeviceProp props;
    CUDA_CHECK(cudaGetDeviceProperties(&props, 0));
    require(std::string(props.name) == "NVIDIA H100 NVL", "H100 NVL required");
    CUDA_CHECK(cudaFree(0));
    std::cerr << "GPU=" << props.name << " CUDA runtime=" << CUDART_VERSION
              << "; counter topN is an objective only for native device kLru; "
                 "batch order of distinct keys is not serialized. 64MiB "
                 "envelope covers observed table+buffers delta, context "
                 "excluded; transient direct allocations not proven bounded.\n";
    auto mode = std::string(argv[1]) == "dual" ? TableMode::kMemory
                                               : TableMode::kThroughput;
    auto seed = std::stoull(argv[3]);
    if (std::string(argv[2]) == "counter")
      run<EvictStrategy::kCustomized>(mode, true, seed);
    else if (std::string(argv[2]) == "lru")
      run<EvictStrategy::kLru>(mode, true, seed);
    else
      return 3;
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << std::endl;
    return 2;
  }
}
