// Exp. 3: compare pointer-only, pointer plus materialization and direct copy.
// All three return into GPU memory. CPU validation is outside the timed call.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <vector>
#include "merlin_hashtable.cuh"
using namespace nv::merlin;
using K = uint64_t;
constexpr size_t CAP = 128UL << 20, N = 1UL << 20, DIM = 64;
__device__ float word(K key, int d) {
  return float(d == 0 ? key >> 16 : (key & 65535) + d);
}
__global__ void generate(K* keys, float* v, K start, K stride) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  K key = (start + stride * i) % (CAP / 2) + 1;
  keys[i] = key;
  for (int d = 0; d < DIM; d++) v[i * DIM + d] = word(key, d);
}
__global__ void consume(float* const* ptr, const bool* mask, float* output) {
  size_t j = blockIdx.x * blockDim.x + threadIdx.x;
  if (mask[j / DIM]) output[j] = ptr[j / DIM][j % DIM];
}
__global__ void validate(const K* keys, const float* v, const bool* mask,
                         int* bad) {
  size_t j = blockIdx.x * blockDim.x + threadIdx.x;
  if (!mask[j / DIM] || v[j] != word(keys[j / DIM], j % DIM)) atomicAdd(bad, 1);
}
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const int budget = std::stoi(argv[1]), seed = std::stoi(argv[2]);
  if (budget != 16 && budget != 32) return 2;
  HashTableOptions opts;
  opts.init_capacity = opts.max_capacity = CAP;
  opts.dim = DIM;
  opts.max_hbm_for_vectors = size_t(budget) << 30;
  HashTable<K, float, K, EvictStrategy::kLru> table;
  table.init(opts);
  K* keys;
  float *values, **pointers;
  bool* found;
  int* bad;
  CUDA_CHECK(cudaMalloc(&keys, N * sizeof(K)));
  CUDA_CHECK(cudaMalloc(&values, N * DIM * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&pointers, N * sizeof(float*)));
  CUDA_CHECK(cudaMalloc(&found, N));
  CUDA_CHECK(cudaMalloc(&bad, sizeof(int)));
  for (K i = 0; i < CAP / 2; i += N) {
    generate<<<N / 256, 256>>>(keys, values, i, 1);
    table.insert_or_assign(N, keys, values, nullptr, 0, true);
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  auto rows = table.size(0);
  if (rows != CAP / 2) return 3;
  // Odd stride gives distinct keys modulo this power-of-two universe.
  generate<<<N / 256, 256>>>(keys, values, K(seed) * 123457, 65537);
  CUDA_CHECK(cudaDeviceSynchronize());
  table.find(N, keys, pointers, found, nullptr, 0, true);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float*> ptrs(N);
  CUDA_CHECK(cudaMemcpy(ptrs.data(), pointers, N * sizeof(float*),
                        cudaMemcpyDeviceToHost));
  size_t host = 0;
  for (size_t j = 0; j < 256; j++) {
    cudaPointerAttributes attr;
    CUDA_CHECK(cudaPointerGetAttributes(&attr, ptrs[j * 4093]));
    if (attr.type == cudaMemoryTypeHost)
      host++;
    else if (attr.type != cudaMemoryTypeDevice)
      return 4;
  }
  if ((budget == 16 && (host == 0 || host == 256)) || (budget == 32 && host))
    return 5;
  printf("STATE,%d,%d,%zu,%zu,256\n", budget, seed, rows, host);
  for (int pass = 0; pass < 8; pass++) {
    for (int order = 0; order < 3; order++) {
      int kind = (pass + order + seed) % 3;
      CUDA_CHECK(cudaMemset(values, 0xff, N * DIM * sizeof(float)));
      CUDA_CHECK(cudaMemset(found, 0, N));
      CUDA_CHECK(cudaDeviceSynchronize());
      auto begin = std::chrono::steady_clock::now();
      if (kind == 2)
        table.find(N, keys, values, found, nullptr, 0);
      else {
        table.find(N, keys, pointers, found, nullptr, 0, true);
        if (kind == 1) consume<<<N * DIM / 256, 256>>>(pointers, found, values);
      }
      CUDA_CHECK(cudaDeviceSynchronize());
      double us = std::chrono::duration<double, std::micro>(
                      std::chrono::steady_clock::now() - begin)
                      .count();
      if (kind == 0) consume<<<N * DIM / 256, 256>>>(pointers, found, values);
      CUDA_CHECK(cudaMemset(bad, 0, sizeof(int)));
      validate<<<N * DIM / 256, 256>>>(keys, values, found, bad);
      int errors;
      CUDA_CHECK(cudaMemcpy(&errors, bad, sizeof(int), cudaMemcpyDeviceToHost));
      if (errors) return 6;
      if (pass >= 3) printf("CALL,%d,%d,%.6f\n", kind, pass, us);
    }
  }
  CUDA_CHECK(cudaFree(keys));
  CUDA_CHECK(cudaFree(values));
  CUDA_CHECK(cudaFree(pointers));
  CUDA_CHECK(cudaFree(found));
  CUDA_CHECK(cudaFree(bad));
}
