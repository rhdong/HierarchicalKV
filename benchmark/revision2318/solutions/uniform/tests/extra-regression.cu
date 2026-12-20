#include <cstdio>
#include <cstdlib>
#include "fused-check.cuh"
unsigned hkv_qualification_seed() {
  const char* value = std::getenv("HKV_TEST_SEED");
  if (!value) {
    std::fputs("missing HKV_TEST_SEED\n", stderr);
    std::abort();
  }
  unsigned seed = unsigned(std::strtoul(value, nullptr, 10));
  if (seed < 42 || seed > 46) std::abort();
  return seed;
}
#include <unordered_map>
#include "regression.cu"

namespace {
struct Batch {
  size_t n;
  K* k;
  V* v;
  S* s;
  bool* f;
  std::vector<K> hk;
  std::vector<V> hv;
  std::vector<S> hs;
  explicit Batch(size_t count) : n(count), hk(n), hv(n * 32), hs(n) {
    CUDA_CHECK(cudaMalloc(&k, n * sizeof(K)));
    CUDA_CHECK(cudaMalloc(&v, n * 32 * sizeof(V)));
    CUDA_CHECK(cudaMalloc(&s, n * sizeof(S)));
    CUDA_CHECK(cudaMalloc(&f, n));
  }
  ~Batch() {
    cudaFree(k);
    cudaFree(v);
    cudaFree(s);
    cudaFree(f);
  }
  void upload() {
    CUDA_CHECK(cudaMemcpy(k, hk.data(), n * sizeof(K), cudaMemcpyHostToDevice));
    CUDA_CHECK(
        cudaMemcpy(v, hv.data(), n * 32 * sizeof(V), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(s, hs.data(), n * sizeof(S), cudaMemcpyHostToDevice));
    // Inputs must be visible before any nonblocking-stream worker starts.
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  void version_values() {
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < 32; ++j) hv[i * 32 + j] = V(hs[i] * 32 + j);
  }
};
TableOptions opts(size_t cap = 128) {
  TableOptions o;
  o.init_capacity = o.max_capacity = cap;
  o.max_bucket_size = 128;
  o.dim = 32;
  o.max_hbm_for_vectors = cap * 32 * sizeof(V);
  o.api_lock = true;
  return o;
}
template <int Strategy>
using HT = nv::merlin::HashTable<K, V, S, Strategy>;
bool IsAllowedVersion(
    const std::unordered_map<K, std::unordered_set<S>>& allowed, K key,
    S score) {
  auto it = allowed.find(key);
  return it != allowed.end() && it->second.count(score) != 0;
}
template <int Strategy>
void export_unique(HT<Strategy>& t, Batch& b, size_t& count) {
  count = t.export_batch(b.n, 0, b.k, b.v, b.s, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  ASSERT_GT(count, 0u);
  ASSERT_LE(count, b.n);
  ASSERT_EQ(count, t.size(0));
  CUDA_CHECK(
      cudaMemcpy(b.hk.data(), b.k, count * sizeof(K), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(b.hv.data(), b.v, count * 32 * sizeof(V),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(
      cudaMemcpy(b.hs.data(), b.s, count * sizeof(S), cudaMemcpyDeviceToHost));
  std::unordered_set<K> seen;
  for (size_t i = 0; i < count; ++i) {
    ASSERT_TRUE(seen.insert(b.hk[i]).second);
    ASSERT_NE(b.hk[i], nv::merlin::EMPTY_KEY_CPU);
  }
}
}  // namespace

TEST(FallbackExtra, RefreshDuplicateKeysAndNonWarpTails) {
  for (size_t n : {1u, 3u, 5u, 31u, 33u, 127u, 129u, 4099u}) {
    HT<EvictStrategy::kCustomized> t;
    t.init(opts());
    Batch init(128);
    for (size_t i = 0; i < 128; ++i) {
      init.hk[i] = i + 1;
      init.hs[i] = 1;
    }
    init.version_values();
    init.upload();
    t.insert_or_assign(128, init.k, init.v, init.s, 0, false);
    for (unsigned seed : {42u, 43u, 44u}) {
      std::mt19937 rng(seed ^ hkv_qualification_seed());
      Batch b(n);
      std::unordered_map<K, std::unordered_set<S>> allowed;
      for (size_t i = 0; i < n; ++i) {
        b.hk[i] = (i % 7 == 0) ? nv::merlin::EMPTY_KEY_CPU : K(1 + rng() % 16);
        b.hs[i] = S(seed * 10000 + i + 1);
        if (b.hk[i] != nv::merlin::EMPTY_KEY_CPU)
          allowed[b.hk[i]].insert(b.hs[i]);
      }
      uint64_t signature = 1469598103934665603ull;
      for (size_t i = 0; i < n; ++i) {
        signature = (signature ^ b.hk[i]) * 1099511628211ull;
        signature = (signature ^ b.hs[i]) * 1099511628211ull;
      }
      std::printf("QUAL_INPUT seed=%u local=%u n=%zu signature=%llu\n",
                  hkv_qualification_seed(), seed, n,
                  (unsigned long long)signature);
      b.upload();
      fused_scores(t, n, b.k, b.s, 0, false);
      CUDA_CHECK(cudaDeviceSynchronize());
      Batch e(128);
      size_t count = 0;
      export_unique(t, e, count);
      ASSERT_EQ(count, 128u);
      for (size_t i = 0; i < count; ++i) {
        auto it = allowed.find(e.hk[i]);
        if (it != allowed.end()) EXPECT_EQ(it->second.count(e.hs[i]), 1u);
        for (size_t j = 0; j < 32; ++j) EXPECT_EQ(e.hv[i * 32 + j], V(32 + j));
      }
    }
  }
}

TEST(FallbackExtra, FullBucketRefusalThenCompetingEvictions) {
  HT<EvictStrategy::kCustomized> t;
  t.init(opts());
  Batch init(128);
  for (size_t i = 0; i < 128; ++i) {
    init.hk[i] = i + 1;
    init.hs[i] = 1000;
  }
  init.version_values();
  init.upload();
  t.insert_or_assign(128, init.k, init.v, init.s, 0, false);
  Batch b(4099);
  for (size_t i = 0; i < b.n; ++i) {
    b.hk[i] = i % 11 == 0 ? nv::merlin::EMPTY_KEY_CPU : K(129 + i % 128);
    b.hs[i] = 1;
  }
  b.version_values();
  b.upload();
  t.insert_or_assign(b.n, b.k, b.v, b.s, 0, false);
  Batch e(128);
  size_t count = 0;
  export_unique(t, e, count);
  ASSERT_EQ(count, 128u);
  for (size_t i = 0; i < count; ++i) {
    EXPECT_LE(e.hk[i], 128u);
    EXPECT_EQ(e.hs[i], 1000u);
    for (size_t j = 0; j < 32; ++j)
      EXPECT_EQ(e.hv[i * 32 + j], V(1000 * 32 + j));
  }
  for (size_t round = 0; round < 4; ++round) {
    for (size_t i = 0; i < b.n; ++i) b.hs[i] = S(2000 + round * 5000 + i);
    std::unordered_map<K, std::unordered_set<S>> allowed;
    for (size_t i = 0; i < b.n; ++i)
      if (b.hk[i] != nv::merlin::EMPTY_KEY_CPU)
        allowed[b.hk[i]].insert(b.hs[i]);
    b.version_values();
    // Host negative control: keep one submitted score and its coherent full
    // vector, but associate them with a different requested key. Bounds and
    // score/vector coherence alone accept this tuple; per-key membership must
    // reject it. The actual requests and values uploaded below are unchanged.
    ASSERT_NE(b.hk[1], b.hk[2]);
    ASSERT_TRUE(IsAllowedVersion(allowed, b.hk[1], b.hs[1]));
    ASSERT_TRUE(IsAllowedVersion(allowed, b.hk[2], b.hs[2]));
    const K swapped_key = b.hk[2];
    const S unchanged_score = b.hs[1];
    const V* unchanged_values = b.hv.data() + 32;
    EXPECT_GE(swapped_key, 129u);
    EXPECT_LE(swapped_key, 256u);
    for (size_t j = 0; j < 32; ++j)
      EXPECT_EQ(unchanged_values[j], V(unchanged_score * 32 + j));
    EXPECT_FALSE(IsAllowedVersion(allowed, swapped_key, unchanged_score));
    b.upload();
    t.insert_or_assign(b.n, b.k, b.v, b.s, 0, false);
    export_unique(t, e, count);
    ASSERT_EQ(count, 128u);
    for (size_t i = 0; i < count; ++i) {
      EXPECT_GE(e.hk[i], 129u);
      EXPECT_LE(e.hk[i], 256u);
      EXPECT_TRUE(IsAllowedVersion(allowed, e.hk[i], e.hs[i]));
      for (size_t j = 0; j < 32; ++j)
        EXPECT_EQ(e.hv[i * 32 + j], V(e.hs[i] * 32 + j));
    }
  }
}

TEST(FallbackExtra, SupportedConcurrentCustomWritersKeepWholeVersion) {
  HT<EvictStrategy::kCustomized> t;
  t.init(opts());
  Batch a(4099), b(4099);
  for (size_t i = 0; i < a.n; ++i) {
    a.hk[i] = b.hk[i] =
        (i % 13 == 0) ? nv::merlin::EMPTY_KEY_CPU : K(1 + i % 8);
    a.hs[i] = 10000 + i;
    b.hs[i] = 20000 + i;
  }
  a.version_values();
  b.version_values();
  a.upload();
  b.upload();
  std::array<cudaStream_t, 2> streams;
  for (auto& st : streams)
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  auto writer = [&](Batch& d, cudaStream_t st) {
    CUDA_CHECK(cudaSetDevice(0));
    for (int r = 0; r < 8; ++r)
      t.insert_or_assign(d.n, d.k, d.v, d.s, st, false);
    CUDA_CHECK(cudaStreamSynchronize(st));
  };
  std::thread first(writer, std::ref(a), streams[0]),
      second(writer, std::ref(b), streams[1]);
  first.join();
  second.join();
  Batch e(128);
  size_t count = 0;
  export_unique(t, e, count);
  ASSERT_EQ(count, 8u);
  for (size_t i = 0; i < count; ++i) {
    bool legal = false;
    for (size_t j = 0; j < a.n; ++j)
      if (a.hk[j] == e.hk[i] && (a.hs[j] == e.hs[i] || b.hs[j] == e.hs[i]))
        legal = true;
    EXPECT_TRUE(legal);
    for (size_t j = 0; j < 32; ++j)
      EXPECT_EQ(e.hv[i * 32 + j], V(e.hs[i] * 32 + j));
  }
  for (auto st : streams) CUDA_CHECK(cudaStreamDestroy(st));
}

TEST(FallbackExtra, ConcurrentLfuUpsertsAndRefreshDoNotLoseIncrements) {
  HT<EvictStrategy::kLfu> t;
  t.init(opts());
  Batch a(4099), b(4099);
  std::array<S, 8> expected{};
  for (size_t i = 0; i < a.n; ++i) {
    a.hk[i] = b.hk[i] =
        (i % 17 == 0) ? nv::merlin::EMPTY_KEY_CPU : K(1 + i % 8);
    a.hs[i] = S(1 + i % 5);
    b.hs[i] = S(1 + i % 7);
    if (a.hk[i] != nv::merlin::EMPTY_KEY_CPU)
      expected[a.hk[i] - 1] += 8 * (a.hs[i] + b.hs[i]);
    for (size_t j = 0; j < 32; ++j)
      a.hv[i * 32 + j] = b.hv[i * 32 + j] = V((i % 8 + 1) * 32 + j);
  }
  a.upload();
  b.upload();
  std::array<cudaStream_t, 2> streams;
  for (auto& st : streams)
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  auto writer = [&](Batch& d, cudaStream_t st) {
    CUDA_CHECK(cudaSetDevice(0));
    for (int r = 0; r < 4; ++r)
      t.insert_or_assign(d.n, d.k, d.v, d.s, st, false);
    CUDA_CHECK(cudaStreamSynchronize(st));
  };
  std::thread first(writer, std::ref(a), streams[0]),
      second(writer, std::ref(b), streams[1]);
  first.join();
  second.join();
  // All keys now exist; assign_scores in LFU mode must add every increment.
  auto refresh = [&](Batch& d, cudaStream_t st) {
    CUDA_CHECK(cudaSetDevice(0));
    for (int r = 0; r < 4; ++r) fused_scores(t, d.n, d.k, d.s, st, false);
    CUDA_CHECK(cudaStreamSynchronize(st));
  };
  std::thread third(refresh, std::ref(a), streams[0]),
      fourth(refresh, std::ref(b), streams[1]);
  third.join();
  fourth.join();
  Batch e(128);
  size_t count = 0;
  export_unique(t, e, count);
  ASSERT_EQ(count, 8u);
  for (size_t i = 0; i < count; ++i) {
    ASSERT_GE(e.hk[i], 1u);
    ASSERT_LE(e.hk[i], 8u);
    EXPECT_EQ(e.hs[i], expected[e.hk[i] - 1]);
    for (size_t j = 0; j < 32; ++j)
      EXPECT_EQ(e.hv[i * 32 + j], V(e.hk[i] * 32 + j));
  }
  for (auto st : streams) CUDA_CHECK(cudaStreamDestroy(st));
}
