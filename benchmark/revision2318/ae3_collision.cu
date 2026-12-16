// R4-W9: one ordinary/forced-collision example, not a new hash optimization.
// Frozen query row IDs locate the same compact mapped backing in every arm.
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <vector>
#include "merlin_hashtable.cuh"
#include "zipf_original.hpp"

using namespace nv::merlin;
using K = uint64_t;
using S = uint64_t;
constexpr size_t CAP = 1024, HOT = 512, DIM = 32, QUERIES = 8192;
void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
__global__ void collision_misses(size_t n, const uint32_t* rows,
                                 const bool* found, const float* backing,
                                 float* values) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n * DIM && !found[i / DIM])
    values[i] = backing[rows[i / DIM] * DIM + i % DIM];
}
int main(int argc, char** argv) {
  try {
    require(argc == 6,
            "usage: collision <single|dual|wide> <normal|collision> "
            "<write-seed> <query-seed> <trace-dump>");
    std::string mode = argv[1], kind = argv[2];
    require(mode == "single" || mode == "dual" || mode == "wide", "bad mode");
    require(kind == "normal" || kind == "collision", "bad trace");
    auto seed = std::stoull(argv[3]), query_seed = std::stoull(argv[4]);
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    require(std::string(prop.name) == "NVIDIA H100 NVL", "H100 NVL required");
    std::mt19937_64 rng(seed);
    std::vector<K> logical_keys(CAP + HOT);
    std::iota(logical_keys.begin(), logical_keys.begin() + CAP, K(1));
    K candidate = CAP + 1;
    for (size_t i = CAP; i < logical_keys.size(); ++i) {
      for (;;) {
        K key = candidate++, hash = HkvMurmur3Mix64Host(key);
        if (kind == "normal" ||
            (hash % CAP == 0 && uint32_t(hash >> 32) % (CAP / 128) <= 1)) {
          logical_keys[i] = key;
          break;
        }
      }
    }
    std::vector<uint32_t> trace(CAP);
    std::iota(trace.begin(), trace.end(), 0);
    std::shuffle(trace.begin(), trace.end(), rng);
    for (int round = 0; round < 3; ++round) {
      std::vector<uint32_t> rows(HOT);
      std::iota(rows.begin(), rows.end(), CAP);
      std::shuffle(rows.begin(), rows.end(), rng);
      trace.insert(trace.end(), rows.begin(), rows.end());
    }
    ZipfianGenerator query(HOT, .99, query_seed);
    std::vector<uint32_t> query_rows(QUERIES);
    for (auto& row : query_rows) row = CAP + query.next();
    std::ofstream dump(argv[5], std::ios::binary);
    dump.write(reinterpret_cast<const char*>(logical_keys.data()),
               logical_keys.size() * sizeof(K));
    dump.write(reinterpret_cast<const char*>(trace.data()),
               trace.size() * sizeof(uint32_t));
    dump.write(reinterpret_cast<const char*>(query_rows.data()),
               query_rows.size() * sizeof(uint32_t));
    dump.close();
    require(bool(dump), "trace dump failed");
    K* keys;
    S* scores;
    uint32_t* rows;
    float* values;
    bool* found;
    CUDA_CHECK(cudaMalloc(&keys, QUERIES * sizeof(K)));
    CUDA_CHECK(cudaMalloc(&scores, QUERIES * sizeof(S)));
    CUDA_CHECK(cudaMalloc(&rows, QUERIES * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&values, QUERIES * DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&found, QUERIES));
    float *backing, *device_backing;
    CUDA_CHECK(cudaHostAlloc(&backing,
                             logical_keys.size() * DIM * sizeof(float),
                             cudaHostAllocMapped));
    for (size_t i = 0; i < logical_keys.size() * DIM; ++i)
      backing[i] = float(i);
    CUDA_CHECK(cudaHostGetDevicePointer(&device_backing, backing, 0));
    HashTableOptions options;
    options.init_capacity = options.max_capacity = CAP;
    options.dim = DIM;
    options.max_bucket_size = mode == "wide" ? 256 : 128;
    options.table_mode =
        mode == "dual" ? TableMode::kMemory : TableMode::kThroughput;
    options.max_hbm_for_vectors =
        mode == "dual" ? 0 : CAP * DIM * sizeof(float);
    options.api_lock = true;
    HashTable<K, float, S, EvictStrategy::kCustomized> table;
    table.init(options);
    std::map<K, size_t> key_row;
    for (size_t i = 0; i < logical_keys.size(); ++i)
      key_row[logical_keys[i]] = i;
    std::vector<S> latest(logical_keys.size());
    S clock = 0;
    for (uint32_t row : trace) {
      S score = ++clock;
      latest[row] = score;
      CUDA_CHECK(cudaMemcpy(keys, &logical_keys[row], sizeof(K),
                            cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(scores, &score, sizeof(S), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(values, backing + row * DIM, DIM * sizeof(float),
                            cudaMemcpyHostToDevice));
      table.insert_or_assign(1, keys, values, scores, 0, true);
      CUDA_CHECK(cudaDeviceSynchronize());
    }
    size_t n = table.export_batch(CAP, 0, keys, values, scores, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<K> resident(n);
    std::vector<S> resident_scores(n);
    std::vector<float> resident_values(n * DIM);
    CUDA_CHECK(cudaMemcpy(resident.data(), keys, n * sizeof(K),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(resident_scores.data(), scores, n * sizeof(S),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(resident_values.data(), values,
                          n * DIM * sizeof(float), cudaMemcpyDeviceToHost));
    std::set<K> actual(resident.begin(), resident.end());
    require(actual.size() == n && n == table.size(0),
            "resident membership/count differs");
    size_t hot_residents = 0;
    for (size_t i = 0; i < n; ++i) {
      size_t row = key_row.at(resident[i]);
      require(resident_scores[i] == latest[row], "exact score differs");
      hot_residents += row >= CAP;
      for (size_t j = 0; j < DIM; ++j)
        require(resident_values[i * DIM + j] == backing[row * DIM + j],
                "resident vector differs");
    }
    std::vector<size_t> ideal_rows(logical_keys.size());
    std::iota(ideal_rows.begin(), ideal_rows.end(), 0);
    std::sort(ideal_rows.begin(), ideal_rows.end(),
              [&](size_t a, size_t b) { return latest[a] > latest[b]; });
    std::set<size_t> ideal(ideal_rows.begin(), ideal_rows.begin() + CAP);
    size_t retained = 0;
    for (size_t row : ideal) retained += actual.count(logical_keys[row]);
    std::vector<K> query_keys(QUERIES);
    for (size_t i = 0; i < QUERIES; ++i)
      query_keys[i] = logical_keys[query_rows[i]];
    CUDA_CHECK(cudaMemcpy(keys, query_keys.data(), QUERIES * sizeof(K),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(rows, query_rows.data(), QUERIES * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
    auto start = std::chrono::steady_clock::now();
    table.find(QUERIES, keys, values, found, nullptr, 0);
    collision_misses<<<(QUERIES * DIM + 255) / 256, 256>>>(
        QUERIES, rows, found, device_backing, values);
    CUDA_CHECK(cudaGetLastError());
    std::vector<float> out(QUERIES * DIM);
    CUDA_CHECK(cudaMemcpy(out.data(), values, out.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    double service_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    std::vector<unsigned char> mask(QUERIES);
    CUDA_CHECK(cudaMemcpy(mask.data(), found, QUERIES, cudaMemcpyDeviceToHost));
    size_t hits = 0, fa_hits = 0;
    for (size_t i = 0; i < QUERIES; ++i) {
      require(bool(mask[i]) == bool(actual.count(query_keys[i])),
              "mask differs");
      hits += mask[i];
      fa_hits += ideal.count(query_rows[i]);
      for (size_t j = 0; j < DIM; ++j)
        require(out[i * DIM + j] == backing[query_rows[i] * DIM + j],
                "complete miss return differs");
    }
    if (kind == "collision")
      require(hot_residents <= (mode == "single" ? 128 : 256),
              "forced bucket limit violated");
    std::cout << "{\"phase\":\"forced_collision_example\",\"mode\":\"" << mode
              << "\",\"trace\":\"" << kind << "\",\"write_seed\":" << seed
              << ",\"query_seed\":" << query_seed
              << ",\"independent_N\":1,\"capacity\":" << CAP
              << ",\"bucket_slots\":" << options.max_bucket_size
              << ",\"occupancy\":" << n << ",\"hot_universe\":" << HOT
              << ",\"hot_residents\":" << hot_residents
              << ",\"retained_exact_top_capacity\":" << retained
              << ",\"queries\":" << QUERIES << ",\"hits\":" << hits
              << ",\"fully_associative_latest_hits\":" << fa_hits
              << ",\"snapshot_complete_return_s\":" << service_s
              << ",\"query_fills\":false,\"write_timing_admissible\":false,"
                 "\"service_scope\":\"frozen request row IDs address common "
                 "compact mapped backing; no physical PCIe byte claim\","
                 "\"complete_outputs_correct\":true}"
              << std::endl;
    CUDA_CHECK(cudaFreeHost(backing));
    CUDA_CHECK(cudaFree(keys));
    CUDA_CHECK(cudaFree(scores));
    CUDA_CHECK(cudaFree(rows));
    CUDA_CHECK(cudaFree(values));
    CUDA_CHECK(cudaFree(found));
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
