#include <limits>
#include "full-lfu-regression.cu"
TEST(FallbackBounds, FullBucketMaximumScoreEviction) {
  HT<EvictStrategy::kCustomized> t;
  t.init(opts());
  Batch init(128);
  for (size_t i = 0; i < 128; ++i) {
    init.hk[i] = i + 1;
    init.hs[i] = std::numeric_limits<S>::max();
    for (size_t j = 0; j < 32; ++j) init.hv[i * 32 + j] = V((i + 1) * 32 + j);
  }
  init.upload();
  t.insert_or_assign(128, init.k, init.v, init.s, 0, false);
  CUDA_CHECK(cudaDeviceSynchronize());
  Batch b(1);
  b.hk[0] = 129;
  b.hs[0] = std::numeric_limits<S>::max();
  for (size_t j = 0; j < 32; ++j) b.hv[j] = V(129 * 32 + j);
  b.upload();
  t.insert_or_assign(1, b.k, b.v, b.s, 0, false);
  CUDA_CHECK(cudaDeviceSynchronize());
  Batch e(128);
  size_t count = 0;
  export_unique(t, e, count);
  ASSERT_EQ(count, 128u);
  bool found = false;
  for (size_t i = 0; i < count; ++i) {
    found |= e.hk[i] == 129;
    EXPECT_EQ(e.hs[i], std::numeric_limits<S>::max());
    for (size_t j = 0; j < 32; ++j)
      EXPECT_EQ(e.hv[i * 32 + j], V(e.hk[i] * 32 + j));
  }
  EXPECT_TRUE(found);
}
