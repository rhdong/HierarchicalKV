#pragma once
#include <gtest/gtest.h>
#include <cstring>
#include <vector>
#include "merlin_hashtable.cuh"
template <class T, class K, class S>
void fused_scores(T& t, size_t n, const K* keys, const S* scores,
                  cudaStream_t stream, bool) {
  if (!n) return;
  float *out = nullptr, *ref = nullptr;
  bool *f = nullptr, *rf = nullptr;
  K* reference_keys = nullptr;
  // The raw find API does not define reserved-key queries. These score fixtures
  // contain keys 1..128 only, so map reserved reference queries to valid
  // missing key 0. The actual fused input is unchanged and must still report
  // false and leave its entire output row untouched for every reserved key.
  std::vector<K> original(n), reference(n);
  CUDA_CHECK(
      cudaMemcpy(original.data(), keys, n * sizeof(K), cudaMemcpyDeviceToHost));
  reference = original;
  for (auto& k : reference)
    if (k >= static_cast<K>(nv::merlin::DEFAULT_RESERVED_KEY_MASK)) k = 0;
  CUDA_CHECK(cudaMalloc(&reference_keys, n * sizeof(K)));
  CUDA_CHECK(cudaMemcpy(reference_keys, reference.data(), n * sizeof(K),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&out, n * 32 * 4));
  CUDA_CHECK(cudaMalloc(&ref, n * 32 * 4));
  CUDA_CHECK(cudaMalloc(&f, n));
  CUDA_CHECK(cudaMalloc(&rf, n));
  CUDA_CHECK(cudaMemsetAsync(out, 0xdd, n * 128, stream));
  t.find_and_assign_scores(n, keys, out, f, scores, stream, false);
  t.find(n, reference_keys, ref, rf, nullptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<unsigned char> a(n), b(n);
  std::vector<float> x(n * 32), y(n * 32);
  CUDA_CHECK(cudaMemcpy(a.data(), f, n, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(b.data(), rf, n, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(x.data(), out, n * 128, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(y.data(), ref, n * 128, cudaMemcpyDeviceToHost));
  EXPECT_EQ(a, b);
  for (size_t i = 0; i < n; ++i) {
    if (original[i] >= static_cast<K>(nv::merlin::DEFAULT_RESERVED_KEY_MASK))
      EXPECT_EQ(a[i], 0);
    if (a[i])
      EXPECT_EQ(std::memcmp(x.data() + i * 32, y.data() + i * 32, 128), 0);
    else {
      auto* p = reinterpret_cast<unsigned char*>(x.data() + i * 32);
      for (size_t j = 0; j < 128; ++j) EXPECT_EQ(p[j], 0xdd);
    }
  }
  cudaFree(reference_keys);
  cudaFree(out);
  cudaFree(ref);
  cudaFree(f);
  cudaFree(rf);
}
