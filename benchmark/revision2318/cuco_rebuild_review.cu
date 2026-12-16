// R1-D1: best-case reserved dictionary maintenance, not a new eviction policy.
// Retained key/index sets and immutable values are preselected; selection and
// miss fetch are deliberately not charged, so rebuild cost is a lower bound.
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cuco/static_map.cuh>
#include <iostream>
#include <stdexcept>
#include <vector>

using K = int64_t;
constexpr size_t ROWS = 524288, DIM = 32, BATCH = 65536, WINDOW = 32,
                 GENERATIONS = 4;
void ck(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void require(bool b, const char* s) {
  if (!b) throw std::runtime_error(s);
}
using Pair = cuco::pair<K, K>;
__global__ void make_retained(Pair* pairs, size_t generation) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < ROWS) pairs[i] = Pair{K(generation * ROWS + i + 1), K(i)};
}
__global__ void make_values(float* values) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < ROWS * DIM) values[i] = float(i);
}
__global__ void make_retained_query(K* keys, size_t generation, size_t start) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < BATCH) keys[i] = K(generation * ROWS + start + i + 1);
}
__global__ void make_queries(K* keys, size_t generation, uint64_t seed,
                             bool mixed) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < BATCH) {
    size_t row = (seed * 104729 + i * 65537) % ROWS;
    keys[i] = K(((mixed && i % 4 == 0) ? generation + 100 : generation) * ROWS +
                row + 1);
  }
}
__global__ void gather_dictionary(const K* indices, const float* values,
                                  float* out) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < BATCH * DIM) {
    K row = indices[i / DIM];
    out[i] = row >= 0 && row < K(ROWS) ? values[row * DIM + i % DIM] : 0.0f;
  }
}
int main(int argc, char** argv) {
  try {
    require(argc == 4,
            "usage: cuco_rebuild <load.5|.8> <seed> <known-miss0|1>");
    double load = std::stod(argv[1]);
    uint64_t seed = std::stoull(argv[2]);
    bool mixed = std::stoi(argv[3]) != 0;
    require(load == .5 || load == .8, "only reviewer headroom controls");
    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, 0));
    require(std::string(prop.name) == "NVIDIA H100 NVL", "H100 NVL required");
    size_t free_before, total;
    ck(cudaMemGetInfo(&free_before, &total));
    thrust::device_vector<Pair> pairs(ROWS);
    thrust::device_vector<K> queries(BATCH), indices(BATCH);
    thrust::device_vector<float> values(ROWS * DIM), output(BATCH * DIM);
    make_values<<<(ROWS * DIM + 255) / 256, 256>>>(
        thrust::raw_pointer_cast(values.data()));
    ck(cudaGetLastError());
    auto map = cuco::static_map<K, K>(size_t(std::ceil(ROWS / load)),
                                      cuco::empty_key{K(-1)},
                                      cuco::empty_value{K(-1)});
    std::vector<K> returned_indices(BATCH);
    std::vector<float> returned(BATCH * DIM);
    std::vector<double> pauses, lookup_s, gather_s, visible_s;
    size_t checked = 0, hit_count = 0;
    for (size_t generation = 0; generation < GENERATIONS; ++generation) {
      make_retained<<<(ROWS + 255) / 256, 256>>>(
          thrust::raw_pointer_cast(pairs.data()), generation);
      ck(cudaGetLastError());
      ck(cudaDeviceSynchronize());
      auto start = std::chrono::steady_clock::now();
      map.clear();
      map.insert(pairs.begin(), pairs.end());
      ck(cudaDeviceSynchronize());
      double pause = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - start)
                         .count();
      require(map.size() == ROWS,
              "actual successful rebuild occupancy differs");
      if (generation) pauses.push_back(pause);
      // Full retained-key backcheck outside the maintenance and query timers.
      for (size_t start = 0; start < ROWS; start += BATCH) {
        make_retained_query<<<(BATCH + 255) / 256, 256>>>(
            thrust::raw_pointer_cast(queries.data()), generation, start);
        ck(cudaGetLastError());
        map.find(queries.begin(), queries.end(), indices.begin());
        ck(cudaMemcpy(returned_indices.data(),
                      thrust::raw_pointer_cast(indices.data()),
                      BATCH * sizeof(K), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < BATCH; ++i)
          require(returned_indices[i] == K(start + i),
                  "retained rebuild key/index differs");
      }
      make_queries<<<(BATCH + 255) / 256, 256>>>(
          thrust::raw_pointer_cast(queries.data()), generation, seed, mixed);
      ck(cudaGetLastError());
      ck(cudaDeviceSynchronize());
      for (size_t call = 0; call < WINDOW; ++call) {
        auto a = std::chrono::steady_clock::now();
        map.find(queries.begin(), queries.end(), indices.begin());
        ck(cudaDeviceSynchronize());
        auto b = std::chrono::steady_clock::now();
        gather_dictionary<<<(BATCH * DIM + 255) / 256, 256>>>(
            thrust::raw_pointer_cast(indices.data()),
            thrust::raw_pointer_cast(values.data()),
            thrust::raw_pointer_cast(output.data()));
        ck(cudaGetLastError());
        ck(cudaDeviceSynchronize());
        auto c = std::chrono::steady_clock::now();
        ck(cudaMemcpy(returned.data(), thrust::raw_pointer_cast(output.data()),
                      returned.size() * sizeof(float), cudaMemcpyDeviceToHost));
        auto d = std::chrono::steady_clock::now();
        double key = std::chrono::duration<double>(b - a).count(),
               gather = std::chrono::duration<double>(c - b).count();
        lookup_s.push_back(key);
        gather_s.push_back(gather);
        visible_s.push_back(std::chrono::duration<double>(d - a).count() +
                            (generation && call == 0 ? pause : 0));
        ck(cudaMemcpy(returned_indices.data(),
                      thrust::raw_pointer_cast(indices.data()),
                      BATCH * sizeof(K), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < BATCH; ++i) {
          bool expected = !(mixed && i % 4 == 0);
          K row = K((seed * 104729 + i * 65537) % ROWS);
          require(returned_indices[i] == (expected ? row : K(-1)),
                  "actual hit mask or index differs");
          hit_count += expected;
          ++checked;
          for (size_t j = 0; j < DIM; ++j)
            require(returned[i * DIM + j] ==
                        (expected ? float(row * DIM + j) : 0.0f),
                    "complete gather value differs");
        }
      }
    }
    size_t free_after;
    ck(cudaMemGetInfo(&free_after, &total));
    std::cout << "{\"phase\":\"reserved_dictionary_periodic_rebuild\",\"seed\":"
              << seed << ",\"independent_N\":1,\"requested_load\":" << load
              << ",\"actual_capacity\":" << map.capacity()
              << ",\"actual_occupancy\":" << map.size()
              << ",\"resident_rows\":" << ROWS << ",\"value_bytes_per_row\":128"
              << ",\"batch\":" << BATCH
              << ",\"known_miss_fraction\":" << (mixed ? .25 : 0)
              << ",\"queries_checked\":" << checked
              << ",\"hits_checked\":" << hit_count
              << ",\"rebuild_interval_queries\":" << WINDOW
              << ",\"rebuild_events\":" << pauses.size()
              << ",\"observed_setup_device_delta\":"
              << (free_before >= free_after ? free_before - free_after : 0)
              << ",\"peak_memory_scope\":\"endpoint only; N1 allocation trace "
                 "required for transient peak\""
              << ",\"selection_cost_included\":false,\"missing_value_fetch_"
                 "included\":false,\"lower_bound_maintenance_only\":true"
              << ",\"complete_vectors_and_all_retained_keys\":true";
    auto field = [&](const char* name, const auto& v) {
      std::cout << ",\"" << name << "\":[";
      for (size_t i = 0; i < v.size(); ++i) std::cout << (i ? "," : "") << v[i];
      std::cout << ']';
    };
    field("pause_s", pauses);
    field("lookup_s", lookup_s);
    field("gather_s", gather_s);
    field("client_visible_s_including_rebuild", visible_s);
    std::cout << "}" << std::endl;
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
