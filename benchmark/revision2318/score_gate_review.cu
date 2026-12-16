// LFU gate on/off counterfactual: same complete initial state and burst scores.
// A gate-off executable must use the separately labeled experimental overlay.
#include <algorithm>
#include <chrono>
#include <fstream>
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
constexpr size_t CAP = 4096, DIM = 32, BURST = 2 * CAP;
#ifndef HKV2318_GATE_OFF
#define HKV2318_GATE_OFF 0
#endif

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

__global__ void fetch_misses(size_t n, const K* keys, const bool* found,
                             const float* backing, float* out) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n * DIM && !found[i / DIM])
    out[i] = backing[keys[i / DIM] * DIM + i % DIM];
}

int main(int argc, char** argv) {
  try {
    require(argc == 3, "usage: score_gate_review <seed> <input-dump-file>");
    uint64_t seed = std::stoull(argv[1]);
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    require(std::string(prop.name) == "NVIDIA H100 NVL", "H100 NVL required");
    std::mt19937_64 rng(seed);
    std::vector<size_t> counts(CAP / 128);
    std::vector<K> hot, burst;
    K next = 1;
    while (hot.size() < CAP) {
      K key = next++;
      size_t bucket = (HkvMurmur3Mix64Host(key) % CAP) / 128;
      if (counts[bucket] == 128) continue;
      ++counts[bucket];
      hot.push_back(key);
    }
    std::shuffle(hot.begin(), hot.end(), rng);
    for (size_t i = 0; i < BURST; ++i) burst.push_back(next++);
    std::shuffle(burst.begin(), burst.end(), rng);
    std::vector<S> initial_scores(CAP);
    for (auto& score : initial_scores) score = 100 + rng() % 97;
    std::vector<S> burst_scores(BURST, 1);
    std::ofstream dump(argv[2], std::ios::binary);
    for (const auto& vector : {hot, initial_scores, burst, burst_scores})
      dump.write(reinterpret_cast<const char*>(vector.data()),
                 vector.size() * sizeof(uint64_t));
    dump.close();
    require(bool(dump), "input dump failed");
    K* keys;
    S* scores;
    float* values;
    bool* found;
    CUDA_CHECK(cudaMalloc(&keys, BURST * sizeof(K)));
    CUDA_CHECK(cudaMalloc(&scores, BURST * sizeof(S)));
    CUDA_CHECK(cudaMalloc(&values, BURST * DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&found, BURST));
    float *backing, *device_backing;
    CUDA_CHECK(cudaHostAlloc(&backing, next * DIM * sizeof(float),
                             cudaHostAllocMapped));
    for (size_t i = 0; i < next * DIM; ++i) backing[i] = float(i);
    CUDA_CHECK(cudaHostGetDevicePointer(&device_backing, backing, 0));
    HashTableOptions options;
    options.init_capacity = options.max_capacity = CAP;
    options.dim = DIM;
    options.max_bucket_size = 128;
    options.max_hbm_for_vectors = CAP * DIM * sizeof(float);
    HashTable<K, float, S, EvictStrategy::kLfu> table;
    table.init(options);
    auto upload = [&](const std::vector<K>& input,
                      const std::vector<S>& weight) {
      std::vector<float> rows(input.size() * DIM);
      for (size_t i = 0; i < input.size(); ++i)
        std::copy_n(backing + input[i] * DIM, DIM, rows.data() + i * DIM);
      CUDA_CHECK(cudaMemcpy(keys, input.data(), input.size() * sizeof(K),
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(scores, weight.data(), weight.size() * sizeof(S),
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(values, rows.data(), rows.size() * sizeof(float),
                            cudaMemcpyHostToDevice));
    };
    upload(hot, initial_scores);
    table.insert_or_assign(hot.size(), keys, values, scores, 0, true);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto snapshot = [&] {
      size_t n = table.export_batch(CAP, 0, keys, values, scores, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<K> k(n);
      std::vector<S> s(n);
      std::vector<float> v(n * DIM);
      CUDA_CHECK(
          cudaMemcpy(k.data(), keys, n * sizeof(K), cudaMemcpyDeviceToHost));
      CUDA_CHECK(
          cudaMemcpy(s.data(), scores, n * sizeof(S), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(v.data(), values, v.size() * sizeof(float),
                            cudaMemcpyDeviceToHost));
      std::map<K, S> state;
      for (size_t i = 0; i < n; ++i) {
        require(state.emplace(k[i], s[i]).second, "duplicate resident key");
        for (size_t j = 0; j < DIM; ++j)
          require(v[i * DIM + j] == backing[k[i] * DIM + j],
                  "resident value mismatch");
      }
      return state;
    };
    auto initial = snapshot();
    require(initial.size() == CAP, "initial state not full");
    for (size_t i = 0; i < CAP; ++i)
      require(initial.at(hot[i]) == initial_scores[i],
              "initial LFU score differs");
    auto start = std::chrono::steady_clock::now();
    size_t refused = 0, evicted = 0;
    // The native outcome hook accepts customized policy only. Use public LFU
    // calls, one fresh key at a time, then a read-only backcheck. Because the
    // table starts full and no key repeats or is erased, each admitted key
    // evicts exactly one row. LFU find does not change the counter or policy.
    for (K key : burst) {
      upload({key}, {1});
      table.insert_or_assign(1, keys, values, scores, 0, true);
      CUDA_CHECK(cudaMemset(found, 0, 1));
      table.find(1, keys, values, found, nullptr, 0);
      unsigned char admitted;
      CUDA_CHECK(cudaMemcpy(&admitted, found, 1, cudaMemcpyDeviceToHost));
      evicted += admitted != 0;
      refused += admitted == 0;
    }
    double burst_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    require(refused + evicted == BURST, "serial admission counts differ");
    auto final = snapshot();
    require(final.size() == CAP, "full-table occupancy changed");
    for (const auto& entry : final) {
      auto expected = initial.find(entry.first);
      require(
          entry.second == (expected == initial.end() ? 1 : expected->second),
          "final LFU score mismatch");
    }
    size_t lost = 0;
    for (K k : hot) lost += !final.count(k);
    auto query = [&](const std::vector<K>& input) {
      CUDA_CHECK(cudaMemcpy(keys, input.data(), input.size() * sizeof(K),
                            cudaMemcpyHostToDevice));
      auto begin = std::chrono::steady_clock::now();
      table.find(input.size(), keys, values, found, nullptr, 0);
      fetch_misses<<<(input.size() * DIM + 255) / 256, 256>>>(
          input.size(), keys, found, device_backing, values);
      CUDA_CHECK(cudaGetLastError());
      std::vector<float> out(input.size() * DIM);
      CUDA_CHECK(cudaMemcpy(out.data(), values, out.size() * sizeof(float),
                            cudaMemcpyDeviceToHost));
      double seconds = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - begin)
                           .count();
      std::vector<unsigned char> mask(input.size());
      CUDA_CHECK(
          cudaMemcpy(mask.data(), found, input.size(), cudaMemcpyDeviceToHost));
      size_t hits = 0;
      for (size_t i = 0; i < input.size(); ++i) {
        require(bool(mask[i]) == bool(final.count(input[i])),
                "query hit mask mismatch");
        hits += mask[i];
        for (size_t j = 0; j < DIM; ++j)
          require(out[i * DIM + j] == backing[input[i] * DIM + j],
                  "complete readthrough mismatch");
      }
      return std::make_pair(hits, seconds);
    };
    auto old = query(hot), shifted = query(burst);
    std::cout
        << "{\"phase\":\"lfu_gate_counterfactual\",\"seed\":" << seed
        << ",\"gate_off_overlay\":" << HKV2318_GATE_OFF
        << ",\"independent_N\":1,\"capacity\":" << CAP
        << ",\"initial_state_exact\":true,\"burst_requests\":" << BURST
        << ",\"burst_score\":1,\"refused\":" << refused
        << ",\"evicted\":" << evicted << ",\"hot_keys_lost\":" << lost
        << ",\"burst_service_s\":" << burst_s
        << ",\"old_queries\":" << hot.size() << ",\"old_hits\":" << old.first
        << ",\"old_complete_return_s\":" << old.second
        << ",\"shift_queries\":" << burst.size()
        << ",\"shift_hits\":" << shifted.first
        << ",\"shift_complete_return_s\":" << shifted.second
        << ",\"query_fills\":false,\"query_warmup\":false,"
           "\"burst_execution\":\"serial public LFU upsert and non-mutating "
           "backcheck\","
           "\"timing_admissible\":false,\"complete_outputs_correct\":true}"
        << std::endl;
    CUDA_CHECK(cudaFreeHost(backing));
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
