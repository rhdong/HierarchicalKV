#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <random>
#include <thread>
#include <unordered_set>
#include <vector>
#include "merlin_hashtable.cuh"
using K = uint64_t;
using V = float;
using S = uint64_t;
using TableOptions = nv::merlin::HashTableOptions;
using EvictStrategy = nv::merlin::EvictStrategy;
TEST(MerlinHashTableTest, RepeatedKeyHasOneSlotAfterEviction) {
  using Table = nv::merlin::HashTable<K, V, S, EvictStrategy::kLru>;
  TableOptions options;
  constexpr size_t slots = 8192;
  constexpr size_t width = 32;
  options.init_capacity = options.max_capacity = slots;
  options.max_bucket_size = 128;
  options.dim = width;
  options.max_hbm_for_vectors = slots * width * sizeof(V);
  Table table;
  table.init(options);

  // Force evictions, then submit each new key twice alongside other keys
  // that compete for victims. Each pair carries identical values so the
  // test does not depend on writer order or the choice of victim.
  K* keys;
  V* values;
  S* scores;
  CUDA_CHECK(cudaMalloc(&keys, slots * sizeof(K)));
  CUDA_CHECK(cudaMalloc(&values, slots * width * sizeof(V)));
  CUDA_CHECK(cudaMalloc(&scores, slots * sizeof(S)));
  std::vector<K> host_keys(slots);
  std::vector<V> host_values(slots * width);
  for (size_t round = 0; round <= 8; ++round) {
    const K first = 1 + round * slots;
    for (size_t i = 0; i < slots; ++i) {
      host_keys[i] = first + (round == 0 ? i : i / 2);
      for (size_t j = 0; j < width; ++j) {
        host_values[i * width + j] = static_cast<V>(host_keys[i] * width + j);
      }
    }
    CUDA_CHECK(cudaMemcpy(keys, host_keys.data(), slots * sizeof(K),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(values, host_values.data(), slots * width * sizeof(V),
                          cudaMemcpyHostToDevice));
    table.insert_or_assign(slots, keys, values, nullptr, 0, round == 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto count = table.export_batch(slots, 0, keys, values, scores, 0);
    EXPECT_EQ(count, table.size(0));
    EXPECT_GT(count, 0u);
    EXPECT_LE(count, slots);
    if (HasFailure()) break;
    CUDA_CHECK(cudaMemcpy(host_keys.data(), keys, slots * sizeof(K),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(host_values.data(), values, slots * width * sizeof(V),
                          cudaMemcpyDeviceToHost));
    std::unordered_set<K> resident(host_keys.begin(),
                                   host_keys.begin() + count);
    EXPECT_EQ(resident.size(), count) << "round " << round;
    if (HasFailure()) break;
    for (size_t i = 0; i < count; ++i) {
      for (size_t j = 0; j < width; ++j) {
        EXPECT_EQ(host_values[i * width + j],
                  static_cast<V>(host_keys[i] * width + j));
      }
    }
  }
  CUDA_CHECK(cudaFree(keys));
  CUDA_CHECK(cudaFree(values));
  CUDA_CHECK(cudaFree(scores));
}

template <int Strategy>
void check_repeated_keys_with_reserved_tail() {
  constexpr size_t slots = 128;
  constexpr size_t width = 32;
  // A partial warp at tile sizes 4 and 8, with reserved keys among live tiles.
  constexpr size_t n = 4099;
  nv::merlin::HashTable<K, V, S, Strategy> table;
  TableOptions options;
  options.init_capacity = options.max_capacity = slots;
  options.max_bucket_size = slots;
  options.dim = width;
  options.max_hbm_for_vectors = slots * width * sizeof(V);
  table.init(options);
  std::vector<K> host_keys(n, 1);
  std::vector<S> host_scores(n);
  std::vector<V> host_values(n * width);
  S expected_sum = 0;
  for (size_t i = 0; i < n; ++i) {
    if (i % 7 == 0) host_keys[i] = nv::merlin::EMPTY_KEY_CPU;
    host_scores[i] = i + 1;
    if (host_keys[i] == 1) expected_sum += host_scores[i];
    for (size_t j = 0; j < width; ++j) {
      const S version = Strategy == EvictStrategy::kLfu ? 1 : host_scores[i];
      host_values[i * width + j] = static_cast<V>(version * width + j);
    }
  }
  K* keys;
  V* values;
  S* scores;
  bool* found;
  CUDA_CHECK(cudaMalloc(&keys, n * sizeof(K)));
  CUDA_CHECK(cudaMalloc(&values, n * width * sizeof(V)));
  CUDA_CHECK(cudaMalloc(&scores, n * sizeof(S)));
  CUDA_CHECK(cudaMalloc(&found, sizeof(bool)));
  CUDA_CHECK(cudaMemcpy(keys, host_keys.data(), n * sizeof(K),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(values, host_values.data(), n * width * sizeof(V),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(scores, host_scores.data(), n * sizeof(S),
                        cudaMemcpyHostToDevice));
  table.insert_or_assign(n, keys, values, scores, 0, false);
  const K query = 1;
  CUDA_CHECK(cudaMemcpy(keys, &query, sizeof(K), cudaMemcpyHostToDevice));
  table.find(1, keys, values, found, scores, 0);
  bool present = false;
  S score = 0;
  CUDA_CHECK(cudaMemcpy(&present, found, sizeof(bool), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&score, scores, sizeof(S), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(host_values.data(), values, width * sizeof(V),
                        cudaMemcpyDeviceToHost));
  EXPECT_TRUE(present);
  EXPECT_EQ(table.size(0), 1u);
  if constexpr (Strategy == EvictStrategy::kLfu) {
    EXPECT_EQ(score, expected_sum);
  } else {
    EXPECT_GE(score, 1u);
    EXPECT_LE(score, n);
    EXPECT_NE((score - 1) % 7, 0u);
  }
  for (size_t j = 0; j < width; ++j) {
    const S version = Strategy == EvictStrategy::kLfu ? 1 : score;
    EXPECT_EQ(host_values[j], static_cast<V>(version * width + j));
  }
  CUDA_CHECK(cudaFree(keys));
  CUDA_CHECK(cudaFree(values));
  CUDA_CHECK(cudaFree(scores));
  CUDA_CHECK(cudaFree(found));
}

TEST(MerlinHashTableTest, RepeatedKeysKeepLfuIncrementsWithReservedTail) {
  check_repeated_keys_with_reserved_tail<EvictStrategy::kLfu>();
}

TEST(MerlinHashTableTest, RepeatedKeysKeepValueAndScoreWithReservedTail) {
  check_repeated_keys_with_reserved_tail<EvictStrategy::kCustomized>();
}
