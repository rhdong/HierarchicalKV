#include "extra-regression.cu"

// The ordinary concurrent LFU test starts sparsely populated. This additional
// case forces the high-load fallback branch changed by the optimization.
TEST(FallbackExtra, FullBucketConcurrentLfuRefreshRetainsEveryIncrement) {
  HT<EvictStrategy::kLfu> t;
  t.init(opts());
  Batch initial(128);
  for (size_t i = 0; i < 128; ++i) {
    initial.hk[i] = i + 1;
    initial.hs[i] = 7;
    for (size_t j = 0; j < 32; ++j)
      initial.hv[i * 32 + j] = V((i + 1) * 32 + j);
  }
  initial.upload();
  t.insert_or_assign(initial.n, initial.k, initial.v, initial.s, 0, false);
  CUDA_CHECK(cudaDeviceSynchronize());
  ASSERT_EQ(t.size(0), 128u);
  Batch b(4099);
  std::array<S, 8> expected;
  expected.fill(7);
  for (size_t i = 0; i < b.n; ++i) {
    b.hk[i] = (i % 17 == 0) ? nv::merlin::EMPTY_KEY_CPU : K(1 + i % 8);
    b.hs[i] = 1 + i % 7;
    if (b.hk[i] != nv::merlin::EMPTY_KEY_CPU)
      expected[b.hk[i] - 1] += 8 * b.hs[i];
  }
  b.upload();
  std::array<cudaStream_t, 2> streams;
  for (auto& st : streams)
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  auto refresh = [&](cudaStream_t st) {
    CUDA_CHECK(cudaSetDevice(0));
    for (int r = 0; r < 4; ++r) fused_scores(t, b.n, b.k, b.s, st, false);
    CUDA_CHECK(cudaStreamSynchronize(st));
  };
  std::thread first(refresh, streams[0]), second(refresh, streams[1]);
  first.join();
  second.join();
  Batch out(128);
  size_t count = 0;
  export_unique(t, out, count);
  ASSERT_EQ(count, 128u);
  for (size_t i = 0; i < count; ++i) {
    ASSERT_GE(out.hk[i], 1u);
    ASSERT_LE(out.hk[i], 128u);
    EXPECT_EQ(out.hs[i], out.hk[i] <= 8 ? expected[out.hk[i] - 1] : S(7));
    for (size_t j = 0; j < 32; ++j)
      EXPECT_EQ(out.hv[i * 32 + j], V(out.hk[i] * 32 + j));
  }
  for (auto st : streams) CUDA_CHECK(cudaStreamDestroy(st));
}
