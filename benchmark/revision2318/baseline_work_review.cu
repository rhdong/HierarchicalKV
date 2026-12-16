// R1-D1/R2 methods: one all-hit work-accounting point, not eviction service.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#if BASELINE_KIND == 0
#include <warpcore/single_value_hash_table.cuh>
#elif BASELINE_KIND == 1
#include <bght/bcht.hpp>
#else
#include <bght/p2bht.hpp>
#endif

using K = uint64_t;
constexpr size_t CAP = 1048576, ROWS = CAP / 2, DIM = 32, BATCH = 65536;
struct alignas(16) Value {
  float data[DIM];
};
void ck(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void require(bool ok, const char* s) {
  if (!ok) throw std::runtime_error(s);
}
__global__ void gather(const K* index, const Value* values, Value* output) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < BATCH * DIM) {
    K row = index[i / DIM];
    reinterpret_cast<float*>(output)[i] =
        row < ROWS ? values[row].data[i % DIM] : 0;
  }
}
int main(int argc, char** argv) {
  try {
    require(argc == 3, "usage: baseline_work SEED INPUT_DUMP");
    uint64_t seed = std::stoull(argv[1]);
    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, 0));
    require(std::string(prop.name) == "NVIDIA H100 NVL", "H100 NVL required");
    size_t before, total;
    ck(cudaMemGetInfo(&before, &total));
    std::vector<K> keys(ROWS), query(BATCH), returned_index(BATCH);
    std::vector<Value> values(ROWS), returned(BATCH);
    for (size_t i = 0; i < ROWS; ++i) {
      keys[i] = i + 1;
      for (size_t j = 0; j < DIM; ++j) values[i].data[j] = float(i * DIM + j);
    }
    for (size_t i = 0; i < BATCH; ++i)
      query[i] = (seed * 104729 + i * 65537) % ROWS + 1;
    std::ofstream dump(argv[2], std::ios::binary);
    dump.write(reinterpret_cast<const char*>(query.data()),
               query.size() * sizeof(K));
    dump.close();
    require(bool(dump), "input dump failed");
    K *dk, *dq, *di;
    Value *dv, *out;
    ck(cudaMalloc(&dk, ROWS * sizeof(K)));
    ck(cudaMalloc(&dq, BATCH * sizeof(K)));
    ck(cudaMalloc(&di, BATCH * sizeof(K)));
    ck(cudaMalloc(&dv, ROWS * sizeof(Value)));
    ck(cudaMalloc(&out, BATCH * sizeof(Value)));
    ck(cudaMemcpy(dk, keys.data(), ROWS * sizeof(K), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dv, values.data(), ROWS * sizeof(Value),
                  cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dq, query.data(), BATCH * sizeof(K), cudaMemcpyHostToDevice));
#if BASELINE_KIND == 0
    const char* name = "WarpCore";
    warpcore::SingleValueHashTable<K, Value> table(CAP);
    table.insert(dk, dv, ROWS, 0);
    ck(cudaDeviceSynchronize());
    size_t actual_capacity = table.capacity();
#else
    using Pair = bght::pair<K, K>;
    std::vector<Pair> pairs(ROWS);
    for (size_t i = 0; i < ROWS; ++i) pairs[i] = {keys[i], i};
    Pair* dp;
    ck(cudaMalloc(&dp, ROWS * sizeof(Pair)));
    ck(cudaMemcpy(dp, pairs.data(), ROWS * sizeof(Pair),
                  cudaMemcpyHostToDevice));
#if BASELINE_KIND == 1
    const char* name = "BGHT";
    bght::bcht<K, K> table(CAP, ~K(0), ~K(0));
#else
    const char* name = "BP2HT";
    bght::p2bht<K, K> table(CAP, ~K(0), ~K(0));
#endif
    require(table.insert(dp, dp + ROWS), "native insert failure");
    ck(cudaDeviceSynchronize());
    // Pinned constructors round only to bucket size; CAP is divisible by it.
    static_assert(CAP % decltype(table)::bucket_size == 0);
    size_t actual_capacity = CAP;
#endif
    require(table.size() == ROWS, "actual occupancy differs");
    // Backcheck every inserted key/value, not only the last inserted batch.
    for (size_t first = 0; first < ROWS; first += BATCH) {
#if BASELINE_KIND == 0
      table.retrieve(dk + first, BATCH, out, 0);
#else
      table.find(dk + first, dk + first + BATCH, di);
      // clang-format off
      gather<<<(BATCH * DIM + 255) / 256, 256>>>(di, dv, out);
      // clang-format on
      ck(cudaGetLastError());
      ck(cudaMemcpy(returned_index.data(), di, BATCH * sizeof(K),
                    cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < BATCH; ++i)
        require(returned_index[i] == first + i, "retained index differs");
#endif
      ck(cudaMemcpy(returned.data(), out, BATCH * sizeof(Value),
                    cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < BATCH; ++i)
        for (size_t j = 0; j < DIM; ++j)
          require(returned[i].data[j] == values[first + i].data[j],
                  "retained full value differs");
    }
    std::vector<double> lookup_us, gather_us, visible_s;
    cudaEvent_t a, b, c;
    ck(cudaEventCreate(&a));
    ck(cudaEventCreate(&b));
    ck(cudaEventCreate(&c));
    for (size_t call = 0; call < 33; ++call) {
      auto start = std::chrono::steady_clock::now();
      ck(cudaEventRecord(a));
#if BASELINE_KIND == 0
      table.retrieve(dq, BATCH, out, 0);
      ck(cudaEventRecord(b));
      ck(cudaEventRecord(c));
#else
      table.find(dq, dq + BATCH, di);
      ck(cudaEventRecord(b));
      // clang-format off
      gather<<<(BATCH * DIM + 255) / 256, 256>>>(di, dv, out);
      // clang-format on
      ck(cudaGetLastError());
      ck(cudaEventRecord(c));
#endif
      ck(cudaEventSynchronize(c));
      ck(cudaMemcpy(returned.data(), out, BATCH * sizeof(Value),
                    cudaMemcpyDeviceToHost));
      double visible = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - start)
                           .count();
      for (size_t i = 0; i < BATCH; ++i)
        for (size_t j = 0; j < DIM; ++j)
          require(returned[i].data[j] == values[query[i] - 1].data[j],
                  "query complete value differs");
      float key, value;
      ck(cudaEventElapsedTime(&key, a, b));
      ck(cudaEventElapsedTime(&value, b, c));
      if (call) {
        lookup_us.push_back(key * 1000);
        gather_us.push_back(value * 1000);
        visible_s.push_back(visible);
      }
    }
    size_t after;
    ck(cudaMemGetInfo(&after, &total));
    std::cout << "{\"backend\":\"" << name
              << "\",\"independent_N\":1,\"seed\":" << seed
              << ",\"requested_capacity\":" << CAP
              << ",\"actual_capacity\":" << actual_capacity
              << ",\"actual_occupancy\":" << table.size()
              << ",\"batch\":" << BATCH
              << ",\"dim\":32,\"warmup_calls\":1,\"calls\":32,\"known_miss_"
                 "fraction\":0"
              << ",\"all_retained_and_query_values_checked\":true,\"setup_"
                 "memory_delta\":"
              << (before - after)
              << ",\"memory_scope\":\"endpoint; not transient "
                 "peak\",\"eviction_service\":false"
              << ",\"gather_is_separate\":"
              << (BASELINE_KIND ? "true" : "false");
    auto field = [&](const char* label, const std::vector<double>& v) {
      std::cout << ",\"" << label << "\":[";
      for (size_t i = 0; i < v.size(); ++i) std::cout << (i ? "," : "") << v[i];
      std::cout << ']';
    };
    field("lookup_or_inline_value_us", lookup_us);
    field("separate_gather_us", gather_us);
    field("full_cpu_return_s", visible_s);
    std::cout << "}\n";
    ck(cudaEventDestroy(a));
    ck(cudaEventDestroy(b));
    ck(cudaEventDestroy(c));
    ck(cudaFree(dk));
    ck(cudaFree(dq));
    ck(cudaFree(di));
    ck(cudaFree(dv));
    ck(cudaFree(out));
#if BASELINE_KIND != 0
    ck(cudaFree(dp));
#endif
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
