// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// Validate sparse, values-only lookup across a wraparound cluster and erasures.
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include "merlin_hashtable.cuh"

namespace {
using namespace nv::merlin;
using TableType =
    HashTable<uint64_t, float, uint64_t, EvictStrategy::kCustomized, Sm80>;
constexpr size_t dim = 32, capacity = 4096;

template <class T>
T* managed(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMallocManaged(&p, n * sizeof(T)));
  return p;
}

void run(size_t count) {
  HashTableOptions opt;
  opt.init_capacity = opt.max_capacity = capacity;
  opt.max_hbm_for_vectors = capacity * dim * sizeof(float);
  opt.dim = dim;
  opt.max_bucket_size = 128;
  TableType table;
  table.init(opt);
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  auto keys = managed<uint64_t>(count);
  auto values = managed<float>(count * dim);
  auto scores = managed<uint64_t>(count);
  auto found = managed<bool>(count);
  size_t n = 0;
  for (uint64_t k = 1; n < count; ++k) {
    if (Murmur3HashHost(k) % capacity != 124) continue;
    keys[n] = k;
    scores[n] = n + 1;
    for (size_t j = 0; j < dim; ++j) values[n * dim + j] = float(n * dim + j);
    ++n;
  }
  for (size_t i = 0; i < count - 1; ++i) {
    table.insert_or_assign(1, keys + i, values + i * dim, scores + i, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  auto check = [&](size_t first, size_t end, bool with_score) {
    CUDA_CHECK(cudaMemsetAsync(found, 1, count * sizeof(bool), stream));
    CUDA_CHECK(
        cudaMemsetAsync(values, 255, count * dim * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(scores, 0, count * sizeof(uint64_t), stream));
    table.find(count, keys, values, found, with_score ? scores : nullptr,
               stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (size_t i = 0; i < count; ++i) {
      const bool present = i >= first && i < end;
      if (found[i] != present) throw std::runtime_error("hit mask mismatch");
      if (!present) continue;
      if (with_score && scores[i] != i + 1)
        throw std::runtime_error("score mismatch");
      for (size_t j = 0; j < dim; ++j)
        if (values[i * dim + j] != float(i * dim + j))
          throw std::runtime_error("value mismatch");
    }
  };
  if (table.size(stream) != count - 1)
    throw std::runtime_error("incorrect inserted size");
  check(0, count - 1, false);
  table.erase(4, keys, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  if (table.size(stream) != count - 5)
    throw std::runtime_error("incorrect size after erasure");
  check(4, count - 1, false);
  check(4, count - 1, true);
  keys[0] = DEFAULT_EMPTY_KEY;
  keys[1] = DEFAULT_RECLAIM_KEY;
  keys[2] = DEFAULT_LOCKED_KEY;
  check(4, count - 1, false);
  table.clear(stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  check(0, 0, false);
  CUDA_CHECK(cudaFree(keys));
  CUDA_CHECK(cudaFree(values));
  CUDA_CHECK(cudaFree(scores));
  CUDA_CHECK(cudaFree(found));
  CUDA_CHECK(cudaStreamDestroy(stream));
}
}  // namespace

int main() {
  run(37);
  run(129);
  std::puts(
      "lookup masks, values, scores, erasures, reserved keys and clear passed");
}
