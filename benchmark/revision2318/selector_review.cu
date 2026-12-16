// R2-D5/R4-W7/W10: only threshold/width/legally aligned placement controls.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>
#include "merlin_hashtable.cuh"

using namespace nv::merlin;
using K = uint64_t;
using S = uint64_t;
constexpr size_t CAP = 65536;
#ifndef HKV2318_SELECTOR_LABEL
#define HKV2318_SELECTOR_LABEL "adaptive"
#endif
void require(bool ok, const char* s) {
  if (!ok) throw std::runtime_error(s);
}
struct PlacementAllocator : DefaultAllocator {
  size_t shift;
  // In the pinned core with one bucket per allocation a 128-slot digest,
  // key and score slab is exactly 128*(1+8+8) bytes.
  static constexpr size_t metadata_bytes = 128 * 17;
  size_t metadata_count = 0;
  bool metadata_only;
  std::map<void*, void*> original;
  std::vector<size_t> device_alignment;
  explicit PlacementAllocator(size_t offset, bool only)
      : shift(offset), metadata_only(only) {}
  void remember(MemoryType t, void** p, void* base, size_t n) {
    if (t == Device) {
      bool slab = n == metadata_bytes;
      if (slab) ++metadata_count;
      *p = static_cast<unsigned char*>(base) +
           ((slab || !metadata_only) ? shift : 0);
      require(reinterpret_cast<uintptr_t>(*p) % 128 == 0,
              "device placement must preserve 128-byte alignment");
      device_alignment.push_back(reinterpret_cast<uintptr_t>(*p) % 256);
    } else
      *p = base;
    original[*p] = base;
  }
  void* base(void* p) {
    auto it = original.find(p);
    if (it == original.end()) return p;
    void* result = it->second;
    original.erase(it);
    return result;
  }
  void alloc(MemoryType t, void** p, size_t n,
             unsigned int f = cudaHostAllocDefault) override {
    void* raw;
    DefaultAllocator::alloc(
        t, &raw, n + (t == Device ? (metadata_only ? 128 : shift) : 0), f);
    remember(t, p, raw, n);
  }
  void alloc_async(MemoryType t, void** p, size_t n,
                   cudaStream_t stream) override {
    void* raw;
    DefaultAllocator::alloc_async(
        t, &raw, n + (t == Device ? (metadata_only ? 128 : shift) : 0), stream);
    remember(t, p, raw, n);
  }
  void free(MemoryType t, void* p) override {
    DefaultAllocator::free(t, base(p));
  }
  void free_async(MemoryType t, void* p, cudaStream_t stream) override {
    DefaultAllocator::free_async(t, base(p), stream);
  }
};
int main(int argc, char** argv) {
  try {
    require(argc == 8 || (argc == 9 && std::string(argv[8]) == "metadata"),
            "usage: selector <float-dim> <load> <batch> <seed> "
            "<base-offset0|128> <trials> <input-dump>");
    size_t dim = std::stoull(argv[1]), batch = std::stoull(argv[3]);
    double load = std::stod(argv[2]);
    auto seed = std::stoull(argv[4]);
    size_t offset = std::stoull(argv[5]);
    int trials = std::stoi(argv[6]);
    require((dim == 4 || dim == 8 || dim == 16) && load > 0 && load < 1 &&
                batch > 0 && batch <= CAP && (offset == 0 || offset == 128) &&
                trials > 0,
            "unsupported review control");
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    require(std::string(prop.name) == "NVIDIA H100 NVL", "H100 NVL required");
    size_t target = size_t(load * CAP), buckets = CAP / 128;
    std::vector<size_t> used(buckets);
    std::vector<K> initial;
    K candidate = 1;
    while (initial.size() < target) {
      K key = candidate++;
      size_t bucket = (HkvMurmur3Mix64Host(key) % CAP) / 128;
      size_t quota = target / buckets + (bucket < target % buckets);
      if (used[bucket] >= quota) continue;
      ++used[bucket];
      initial.push_back(key);
    }
    std::mt19937_64 rng(seed);
    std::shuffle(initial.begin(), initial.end(), rng);
    std::ofstream dump(argv[7], std::ios::binary);
    uint64_t header[] = {dim, target, batch, static_cast<uint64_t>(trials)};
    dump.write(reinterpret_cast<const char*>(header), sizeof(header));
    dump.write(reinterpret_cast<const char*>(initial.data()),
               initial.size() * sizeof(K));
    PlacementAllocator allocator(offset, argc == 9);
    HashTableOptions options;
    options.init_capacity = options.max_capacity = CAP;
    options.dim = dim;
    options.max_bucket_size = 128;
    options.max_hbm_for_vectors = CAP * dim * sizeof(float);
    options.api_lock = true;
    HashTable<K, float, S, EvictStrategy::kCustomized> table;
    options.num_of_buckets_per_alloc = 1;
    table.init(options, &allocator);
    if (argc == 9)
      require(allocator.metadata_count == buckets,
              "unexpected metadata allocation count");
    K* keys;
    S* scores;
    float* values;
    bool* found;
    CUDA_CHECK(cudaMalloc(&keys, CAP * sizeof(K)));
    CUDA_CHECK(cudaMalloc(&scores, CAP * sizeof(S)));
    CUDA_CHECK(cudaMalloc(&values, CAP * dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&found, CAP));
    auto upload = [&](const std::vector<K>& k, const std::vector<S>& s) {
      std::vector<float> v(k.size() * dim);
      for (size_t i = 0; i < k.size(); ++i)
        for (size_t j = 0; j < dim; ++j) v[i * dim + j] = float(k[i] * dim + j);
      CUDA_CHECK(cudaMemcpy(keys, k.data(), k.size() * sizeof(K),
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(scores, s.data(), s.size() * sizeof(S),
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(values, v.data(), v.size() * sizeof(float),
                            cudaMemcpyHostToDevice));
    };
    cudaEvent_t begin, end;
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    size_t calls = 0;
    std::vector<double> api_us, stream_ms;
    std::vector<size_t> sampling_call, occupancy, final_backcheck_survivors;
    for (int rep = 0; rep < trials; ++rep) {
      table.clear(0);
      CUDA_CHECK(cudaDeviceSynchronize());
      upload(initial, std::vector<S>(initial.size(), 1));
      table.insert_or_assign(initial.size(), keys, values, scores, 0, true);
      ++calls;
      CUDA_CHECK(cudaDeviceSynchronize());
      require(table.size(0) == target,
              "balanced prefill actual occupancy mismatch");
      upload({initial[0]}, {1});
      for (int i = 0; i < 7; ++i) {
        table.insert_or_assign(1, keys, values, scores, 0, true);
        ++calls;
        CUDA_CHECK(cudaDeviceSynchronize());
      }
      std::vector<K> fresh(batch);
      std::vector<S> fresh_scores(batch);
      for (size_t i = 0; i < batch; ++i) {
        fresh[i] = candidate + rep * batch + i;
        fresh_scores[i] = 1000 + rep * batch + i;
      }
      dump.write(reinterpret_cast<const char*>(fresh.data()),
                 batch * sizeof(K));
      dump.write(reinterpret_cast<const char*>(fresh_scores.data()),
                 batch * sizeof(S));
      upload(fresh, fresh_scores);
      sampling_call.push_back(calls % 7 == 0);
      auto start = std::chrono::steady_clock::now();
      CUDA_CHECK(cudaEventRecord(begin));
      table.insert_or_assign(batch, keys, values, scores, 0, true);
      ++calls;
      CUDA_CHECK(cudaEventRecord(end));
      CUDA_CHECK(cudaEventSynchronize(end));
      api_us.push_back(std::chrono::duration<double, std::micro>(
                           std::chrono::steady_clock::now() - start)
                           .count());
      float span;
      CUDA_CHECK(cudaEventElapsedTime(&span, begin, end));
      stream_ms.push_back(span);
      table.find(batch, keys, values, found, scores, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<unsigned char> mask(batch);
      std::vector<float> returned(batch * dim);
      std::vector<S> actual_scores(batch);
      CUDA_CHECK(cudaMemcpy(mask.data(), found, batch, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(returned.data(), values,
                            returned.size() * sizeof(float),
                            cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(actual_scores.data(), scores, batch * sizeof(S),
                            cudaMemcpyDeviceToHost));
      size_t hits = 0;
      for (size_t i = 0; i < batch; ++i)
        if (mask[i]) {
          ++hits;
          require(actual_scores[i] == fresh_scores[i],
                  "fresh survivor score differs");
          for (size_t j = 0; j < dim; ++j)
            require(returned[i * dim + j] == float(fresh[i] * dim + j),
                    "full survivor vector differs");
        }
      final_backcheck_survivors.push_back(hits);
      occupancy.push_back(table.size(0));
    }
    dump.close();
    require(bool(dump), "input dump failed");
    std::cout << std::setprecision(12);
    std::cout
        << "{\"phase\":\"selector_threshold_control\",\"variant\":\""
        << HKV2318_SELECTOR_LABEL << "\",\"float_dim\":" << dim
        << ",\"value_bytes\":" << dim * 4 << ",\"seed\":" << seed
        << ",\"independent_N\":1,\"capacity\":" << CAP
        << ",\"actual_initial_occupancy\":" << target
        << ",\"actual_initial_load\":" << double(target) / CAP
        << ",\"batch\":" << batch << ",\"base_offset\":" << offset
        << ",\"trials\":" << trials
        << ",\"full_return_checks\":true,"
           "\"event_span_is_pure_kernel\":false,\"insertion_outcomes\":null";
    auto field = [&](const char* name, const auto& v) {
      std::cout << ",\"" << name << "\":[";
      for (size_t i = 0; i < v.size(); ++i) std::cout << (i ? "," : "") << v[i];
      std::cout << ']';
    };
    field("api_sync_us", api_us);
    field("stream_span_ms", stream_ms);
    field("sample_expected_from_upsert_call_count", sampling_call);
    field("final_occupancy", occupancy);
    field("final_fresh_backcheck_survivors", final_backcheck_survivors);
    field("table_device_allocation_mod256", allocator.device_alignment);
    std::cout << ",\"metadata_allocations\":" << allocator.metadata_count
              << ",\"placement_scope\":\""
              << (argc == 9 ? "metadata slabs only" : "all table device bases")
              << "\"}" << std::endl;
    CUDA_CHECK(cudaEventDestroy(begin));
    CUDA_CHECK(cudaEventDestroy(end));
    CUDA_CHECK(cudaFree(keys));
    CUDA_CHECK(cudaFree(scores));
    CUDA_CHECK(cudaFree(values));
    CUDA_CHECK(cudaFree(found));
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
