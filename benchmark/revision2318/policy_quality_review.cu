// R1-Table8: fixed logical events, preserved LFU increments and active epochs.
// No timing claim: unique contiguous segments retain every offered occurrence.
#include <algorithm>
#include <fstream>
#include <iostream>
#include <list>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#include "merlin_hashtable.cuh"
#include "zipf_original.hpp"

using namespace nv::merlin;
using S = uint64_t;
constexpr size_t CAP = 16384, DIM = 32, UNIVERSE = 10 * CAP,
                 LOGICAL_BATCH = 128;
void require(bool b, const char* s) {
  if (!b) throw std::runtime_error(s);
}

template <int Policy>
void run(const std::string& kind, uint64_t write_seed, uint64_t query_seed,
         const char* dump_path) {
  bool semantic = kind == "semantic";
  std::vector<K> trace;
  if (semantic)
    trace = {1, 2, 1, 3, 1, 2, 4, 1, 4, 2, 3, 1, 2, 4, 4, 3};
  else {
    for (K k = 0; k < CAP; ++k) trace.push_back(k);
    ZipfianGenerator generator(UNIVERSE, .99, write_seed);
    for (size_t i = 0; i < 5 * CAP; ++i) trace.push_back(generator.next());
  }
  std::vector<K> queries(40960);
  ZipfianGenerator generator(UNIVERSE, .99, query_seed);
  for (size_t i = 0; i < queries.size(); ++i)
    queries[i] = semantic ? 1 + i % 4 : generator.next();
  std::ofstream dump(dump_path, std::ios::binary);
  dump.write(reinterpret_cast<const char*>(trace.data()),
             trace.size() * sizeof(K));
  dump.write(reinterpret_cast<const char*>(queries.data()),
             queries.size() * sizeof(K));
  dump.close();
  require(bool(dump), "input dump failed");
  std::vector<S> lifetime_frequency(UNIVERSE), last_request(UNIVERSE),
      last_epoch(UNIVERSE);
  std::list<K> recency;
  std::unordered_map<K, std::list<K>::iterator> associative;
  for (size_t i = 0; i < trace.size(); ++i) {
    K k = trace[i];
    ++lifetime_frequency[k];
    last_request[k] = i + 1;
    last_epoch[k] = i / (semantic ? 4 : LOGICAL_BATCH) + 1;
    auto found = associative.find(k);
    if (found != associative.end())
      recency.erase(found->second);
    else if (recency.size() == CAP) {
      associative.erase(recency.back());
      recency.pop_back();
    }
    recency.push_front(k);
    associative[k] = recency.begin();
  }
  HashTableOptions options;
  options.init_capacity = options.max_capacity = CAP;
  options.dim = DIM;
  options.max_bucket_size = 128;
  options.max_hbm_for_vectors = CAP * DIM * sizeof(float);
  options.api_lock = true;
  HashTable<K, float, S, Policy> table;
  table.init(options);
  size_t buffer = std::max(CAP, queries.size());
  K* keys;
  S* scores;
  float* values;
  bool* found;
  CUDA_CHECK(cudaMalloc(&keys, buffer * sizeof(K)));
  CUDA_CHECK(cudaMalloc(&scores, buffer * sizeof(S)));
  CUDA_CHECK(cudaMalloc(&values, buffer * DIM * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&found, buffer));
  size_t submissions = 0, epoch_advances = 0;
  S epoch = 0;
  for (size_t first = 0; first < trace.size();) {
    S next_epoch = first / (semantic ? 4 : LOGICAL_BATCH) + 1;
    if (next_epoch != epoch) {
      epoch = next_epoch;
      if constexpr (Policy == EvictStrategy::kEpochLru ||
                    Policy == EvictStrategy::kEpochLfu) {
        table.set_global_epoch(epoch);
        ++epoch_advances;
      }
    }
    size_t end =
        std::min(trace.size(), size_t(epoch) * (semantic ? 4 : LOGICAL_BATCH));
    std::set<K> seen;
    size_t last = first;
    while (last < end && !seen.count(trace[last])) {
      seen.insert(trace[last]);
      ++last;
    }
    std::vector<S> weight(last - first, 1);
    std::vector<float> payload((last - first) * DIM);
    for (size_t i = first; i < last; ++i) {
      if constexpr (Policy == EvictStrategy::kCustomized)
        weight[i - first] = i + 1;
      for (size_t j = 0; j < DIM; ++j)
        payload[(i - first) * DIM + j] = float(trace[i] * DIM + j);
    }
    CUDA_CHECK(cudaMemcpy(keys, trace.data() + first,
                          (last - first) * sizeof(K), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(values, payload.data(),
                          payload.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    const S* supplied = nullptr;
    if constexpr (Policy != EvictStrategy::kLru &&
                  Policy != EvictStrategy::kEpochLru) {
      CUDA_CHECK(cudaMemcpy(scores, weight.data(), weight.size() * sizeof(S),
                            cudaMemcpyHostToDevice));
      supplied = scores;
    }
    table.insert_or_assign(last - first, keys, values, supplied, 0, true);
    CUDA_CHECK(cudaDeviceSynchronize());
    ++submissions;
    first = last;
  }
  size_t n = table.export_batch(CAP, 0, keys, values, scores, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  require(n == table.size(0), "resident count mismatch");
  std::vector<K> resident(n);
  std::vector<S> stored(n);
  std::vector<float> payload(n * DIM);
  CUDA_CHECK(
      cudaMemcpy(resident.data(), keys, n * sizeof(K), cudaMemcpyDeviceToHost));
  CUDA_CHECK(
      cudaMemcpy(stored.data(), scores, n * sizeof(S), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(payload.data(), values, payload.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  std::set<K> actual(resident.begin(), resident.end());
  require(actual.size() == n, "duplicate resident");
  for (size_t i = 0; i < n; ++i) {
    K k = resident[i];
    require(k < UNIVERSE && lifetime_frequency[k] > 0, "unrequested resident");
    for (size_t j = 0; j < DIM; ++j)
      require(payload[i * DIM + j] == float(k * DIM + j),
              "full resident value differs");
    if constexpr (Policy == EvictStrategy::kCustomized)
      require(stored[i] == last_request[k], "custom exact score differs");
    if constexpr (Policy == EvictStrategy::kLfu) {
      require(stored[i] > 0 && stored[i] <= lifetime_frequency[k],
              "LFU score bound differs");
      if (semantic)
        require(stored[i] == lifetime_frequency[k],
                "no-eviction LFU exact score differs");
    }
    if constexpr (Policy == EvictStrategy::kEpochLfu) {
      require((stored[i] >> 32) == last_epoch[k], "epoch LFU high bits differ");
      S low = stored[i] & UINT64_C(0xffffffff);
      require(low > 0 && low <= lifetime_frequency[k],
              "epoch LFU frequency bound differs");
      if (semantic)
        require(low == lifetime_frequency[k],
                "no-eviction epoch LFU exact count differs");
    }
    if constexpr (Policy == EvictStrategy::kEpochLru)
      require((stored[i] >> 32) == last_epoch[k], "epoch LRU high bits differ");
    if constexpr (Policy == EvictStrategy::kLru)
      require(stored[i] > 0, "native timestamp missing");
  }
  if (semantic) require(n == 4, "small semantic trace lost key");
  CUDA_CHECK(cudaMemcpy(keys, queries.data(), queries.size() * sizeof(K),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(found, 0, queries.size()));
  table.find(queries.size(), keys, values, found, nullptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<unsigned char> mask(queries.size());
  std::vector<float> returned(queries.size() * DIM);
  CUDA_CHECK(
      cudaMemcpy(mask.data(), found, queries.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(returned.data(), values,
                        returned.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  size_t hits = 0, reference_hits = 0;
  for (size_t i = 0; i < queries.size(); ++i) {
    K k = queries[i];
    require(bool(mask[i]) == bool(actual.count(k)), "query mask differs");
    hits += mask[i];
    reference_hits += associative.count(k);
    if (mask[i])
      for (size_t j = 0; j < DIM; ++j)
        require(returned[i * DIM + j] == float(k * DIM + j),
                "full hit vector differs");
  }
  std::cout << "{\"phase\":\"five_policy_quality_reference\",\"kind\":\""
            << kind << "\",\"policy\":" << Policy
            << ",\"write_seed\":" << write_seed
            << ",\"query_seed\":" << query_seed
            << ",\"independent_N\":1,\"capacity\":" << CAP
            << ",\"universe\":" << UNIVERSE
            << ",\"logical_requests\":" << trace.size()
            << ",\"unique_submissions\":" << submissions
            << ",\"logical_epoch_batch\":" << (semantic ? 4 : LOGICAL_BATCH)
            << ",\"epoch_advances\":" << epoch_advances
            << ",\"alpha\":0.99,\"occupancy\":" << n
            << ",\"queries\":" << queries.size() << ",\"hits\":" << hits
            << ",\"fully_associative_write_lru_hits\":" << reference_hits
            << ",\"reference_is_universal_upper_bound\":false,\"frozen_query_"
               "set\":true,\"query_refresh\":false,"
               "\"all_logical_occurrences_preserved\":true,\"complete_hit_"
               "values_and_masks\":true,"
               "\"score_scope\":\"custom exact; no-eviction LFU exact; "
               "eviction LFU bounded by lifetime frequency; epoch high bits "
               "exact; native timestamp source retained\","
               "\"timing_admissible\":false}"
            << std::endl;
  CUDA_CHECK(cudaFree(keys));
  CUDA_CHECK(cudaFree(scores));
  CUDA_CHECK(cudaFree(values));
  CUDA_CHECK(cudaFree(found));
}
int main(int argc, char** argv) {
  try {
    require(argc == 6,
            "usage: policy_quality <semantic|quality> <policy0..4> "
            "<write-seed> <query-seed> <input-dump>");
    std::string kind = argv[1];
    require(kind == "semantic" || kind == "quality", "bad kind");
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    require(std::string(prop.name) == "NVIDIA H100 NVL", "H100 NVL required");
    int policy = std::stoi(argv[2]);
    auto w = std::stoull(argv[3]), q = std::stoull(argv[4]);
    switch (policy) {
      case 0:
        run<EvictStrategy::kLru>(kind, w, q, argv[5]);
        break;
      case 1:
        run<EvictStrategy::kLfu>(kind, w, q, argv[5]);
        break;
      case 2:
        run<EvictStrategy::kEpochLru>(kind, w, q, argv[5]);
        break;
      case 3:
        run<EvictStrategy::kEpochLfu>(kind, w, q, argv[5]);
        break;
      case 4:
        run<EvictStrategy::kCustomized>(kind, w, q, argv[5]);
        break;
      default:
        throw std::runtime_error("bad policy");
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
