#include <chrono>
#include <cstring>
#include <iostream>
#include <map>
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
constexpr size_t DIM = 4, CAP = 256;
struct Buffers {
  K* k;
  S* s;
  V* v;
  bool* f;
  Buffers() {
    CUDA_CHECK(cudaMalloc(&k, 8192 * sizeof(K)));
    CUDA_CHECK(cudaMalloc(&s, 8192 * sizeof(S)));
    CUDA_CHECK(cudaMalloc(&v, 8192 * DIM * sizeof(V)));
    CUDA_CHECK(cudaMalloc(&f, 8192));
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
  CountAllocator alloc;
  HashTableOptions opts;
  opts.init_capacity = opts.max_capacity = CAP;
  opts.dim = DIM;
  opts.max_bucket_size = 128;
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
  std::map<K, S> freq, latest;
  std::vector<K> trace;
  if (quality) {
    for (K k = 0; k < CAP; k++) trace.push_back(k);
    ZipfianGenerator z(CAP * 10, .99, seed);
    for (size_t i = 0; i < CAP * 5; i++) trace.push_back(z.next());
  } else {
    trace = {1, 2, 1, 3, 1, 2, 4, 1, 4, 2};
  }
  size_t logical = 0, submissions = 0;
  auto start = std::chrono::steady_clock::now();
  // Serial calls make oracle order exact. Batched kernels need a partial-order
  // objective and are measured separately; this pilot never calls serial QPS a
  // throughput result.
  for (K k : trace) {
    ++logical;
    freq[k]++;
    latest[k] = logical;
    b.upload({k}, {Policy == EvictStrategy::kLfu ? 1 : logical});
    t.insert_or_assign(1, b.k, b.v, b.s, 0, true);
    CUDA_CHECK(cudaDeviceSynchronize());
    ++submissions;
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
  ZipfianGenerator query(CAP * 10, .99, 12345);
  std::vector<K> q(2048);
  std::vector<S> dummy(q.size());
  for (auto& k : q) k = query.next();
  b.upload(q, dummy);
  t.find(q.size(), b.k, b.v, b.f, nullptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<unsigned char> found(q.size());
  std::vector<V> out(q.size() * DIM);
  CUDA_CHECK(cudaMemcpy(found.data(), b.f, q.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(out.data(), b.v, out.size() * sizeof(V),
                        cudaMemcpyDeviceToHost));
  size_t hits = 0;
  for (size_t i = 0; i < q.size(); i++) {
    require(bool(found[i]) == bool(actual.count(q[i])),
            "found flag mismatch against export");
    hits += found[i];
    if (found[i])
      for (size_t j = 0; j < DIM; j++)
        require(out[i * DIM + j] == V(q[i] * DIM + j), "full return mismatch");
  }
  std::cout << "{\"phase\":\""
            << (quality ? "ae3_serial_quality_pilot" : "duplicate_small_table")
            << "\",\"mode\":\""
            << (mode == TableMode::kMemory ? "dual" : "single")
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
            << ",\"actual_pure_hbm\":true,\"serial_wall_seconds\":" << seconds
            << ",\"timing_admissible\":false,\"correct\":true}" << std::endl;
}
int main() {
  try {
    cudaDeviceProp props;
    CUDA_CHECK(cudaGetDeviceProperties(&props, 0));
    require(std::string(props.name) == "NVIDIA H100 NVL", "H100 NVL required");
    std::cerr << "GPU=" << props.name << " CUDA runtime=" << CUDART_VERSION
              << "\n";
    for (auto m : {TableMode::kThroughput, TableMode::kMemory}) {
      run<EvictStrategy::kLfu>(m, false, 42);
      run<EvictStrategy::kCustomized>(m, false, 42);
      run<EvictStrategy::kCustomized>(m, true, 42);
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << std::endl;
    return 2;
  }
}
