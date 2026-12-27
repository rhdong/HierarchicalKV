// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Single-process, single-stream regression matrix using public HKV APIs.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "merlin_hashtable.cuh"

namespace {
using Key = uint64_t;
using Table = nv::merlin::HashTable<Key, float, uint64_t>;
constexpr int kCapacity = 1 << 20, kBatch = 1 << 16, kNew = 1024;
constexpr int kSteps = 7, kRequests = kSteps * kBatch, kWindows = 3;
constexpr int kThreads = 256;
enum Op { Find, AssignScores, Upsert };
constexpr const char* kNames[] = {"find", "assign_scores", "insert_or_assign"};

void require(bool cond, const std::string& message) {
  if (!cond) throw std::runtime_error(message);
}

template <typename T>
struct Buffer {
  T* p;
  explicit Buffer(size_t count) {
    CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
  }
  ~Buffer() { cudaFree(p); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};

struct Trace {
  std::vector<Key> keys;
  int distinct = 0;
  uint64_t fingerprint = 14695981039346656037ULL;
};

// Reserve space for every miss before launching any arm. This controls the
// starting occupancy and ensures no eviction is needed at any load factor.
std::vector<Key> domain(int count) {
  std::vector<int> occupancy(kCapacity / 128);
  std::vector<Key> keys;
  for (Key key = 1; int(keys.size()) < count + kSteps * kNew; ++key) {
    auto b = (nv::merlin::Murmur3HashHost(key) % kCapacity) / 128;
    if (occupancy[b] == 128) continue;
    ++occupancy[b];
    keys.push_back(key);
  }
  return keys;
}

Trace generate(unsigned seed, const std::vector<Key>& pool, int count,
               bool zipf, bool unique) {
  std::mt19937_64 rng(seed);
  std::vector<double> weights(count, 1.0);
  if (zipf)
    for (int i = 0; i < count; ++i) weights[i] = std::pow(i + 1., -0.9);
  std::discrete_distribution<int> draw(weights.begin(), weights.end());
  std::vector<int> seen(count, -1);
  Trace t;
  t.keys.reserve(kRequests);
  for (int step = 0; step < kSteps; ++step) {
    int distinct = 0;
    while (int(t.keys.size()) < (step + 1) * kBatch - kNew) {
      int i = draw(rng);
      if (seen[i] == step && unique) continue;
      distinct += seen[i] != step;
      seen[i] = step;
      t.keys.push_back(pool[i]);
    }
    require((distinct == kBatch - kNew) == unique, "invalid duplicate mode");
    t.distinct += distinct + kNew;
    const auto first = pool.begin() + count + step * kNew;
    t.keys.insert(t.keys.end(), first, first + kNew);
    std::shuffle(t.keys.end() - kBatch, t.keys.end(), rng);
  }
  auto record = [&](Key k) {
    t.fingerprint = (t.fingerprint ^ k) * 1099511628211ULL;
  };
  for (Key k : pool) record(k);
  for (Key k : t.keys) record(k);
  return t;
}

__device__ float value(Key key, int lane, bool updated) {
  const float x = float(1 + ((131 * key + lane) & 0xffffffu));
  return updated ? -x : x;
}

__global__ void fill(int n, const Key* keys, int dim, float* values,
                     bool updated) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n * dim) values[i] = value(keys[i / dim], i % dim, updated);
}

// Compare all hits, all lanes and all miss flags. Repeated requests for the
// same key carry identical data, so no deterministic winner is required.
__global__ void check(const Key* keys, Key last_resident, int dim, Op op,
                      const bool* found, const float* rows,
                      const uint64_t* scores, const uint64_t* before,
                      unsigned* errors) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= kRequests) return;
  bool hit = op == Upsert || keys[i] <= last_resident;
  if (found[i] != hit) atomicAdd(errors, 1u);
  if (!hit || !found[i]) return;
  if (scores && (!scores[i] || (before && scores[i] <= before[i])))
    atomicAdd(errors + 1, 1u);
  for (int j = 0; j < dim; ++j)
    if (rows[i * dim + j] != value(keys[i], j, op == Upsert)) {
      atomicAdd(errors + 2, 1u);
      break;
    }
}

void run(unsigned seed, int dim, cudaStream_t stream) {
  Table table;
  nv::merlin::HashTableOptions options;
  options.init_capacity = options.max_capacity = kCapacity;
  options.dim = dim;
  options.max_hbm_for_vectors = size_t(kCapacity) * dim * sizeof(float);
  table.init(options);
  require(table.capacity() == kCapacity && table.max_bucket_size() == 128,
          "table layout changed");
  Buffer<Key> residents(kCapacity), keys(kRequests);
  Buffer<float> base(kCapacity * dim), input(kRequests * dim),
      out(kRequests * dim);
  Buffer<bool> found(kRequests);
  Buffer<uint64_t> before(kRequests), after(kRequests);
  Buffer<unsigned> errors(3);
  auto sync = [&] { CUDA_CHECK(cudaStreamSynchronize(stream)); };

  for (int lf : {25, 50, 90}) {
    int count = kCapacity * lf / 100;
    const auto pool = domain(count);
    CUDA_CHECK(cudaMemcpyAsync(residents.p, pool.data(), count * sizeof(Key),
                               cudaMemcpyHostToDevice, stream));
    fill<<<(count * dim + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        count, residents.p, dim, base.p, false);
    CUDA_CHECK(cudaGetLastError());
    for (bool zipf : {false, true}) {
      for (bool unique : {true, false}) {
        const auto trace = generate(seed, pool, count, zipf, unique);
        CUDA_CHECK(cudaMemcpyAsync(keys.p, trace.keys.data(),
                                   kRequests * sizeof(Key),
                                   cudaMemcpyHostToDevice, stream));
        fill<<<kRequests * dim / kThreads, kThreads, 0, stream>>>(
            kRequests, keys.p, dim, input.p, true);
        CUDA_CHECK(cudaGetLastError());

        auto verify = [&](Op op, const uint64_t* scores, const uint64_t* old) {
          CUDA_CHECK(
              cudaMemsetAsync(errors.p, 0, 3 * sizeof(unsigned), stream));
          check<<<kRequests / kThreads, kThreads, 0, stream>>>(
              keys.p, pool[count - 1], dim, op, found.p, out.p, scores, old,
              errors.p);
          CUDA_CHECK(cudaGetLastError());
          unsigned bad[3];
          CUDA_CHECK(cudaMemcpyAsync(bad, errors.p, sizeof(bad),
                                     cudaMemcpyDeviceToHost, stream));
          sync();
          if (bad[0] || bad[1] || bad[2]) {
            std::fprintf(stderr, "mask=%u score=%u vector=%u\n", bad[0], bad[1],
                         bad[2]);
            throw std::runtime_error("validation failed");
          }
        };
        std::array<std::array<double, kWindows>, 3> us{};
        for (int window = 0; window < kWindows; ++window) {
          table.clear(stream);
          table.insert_or_assign(count, residents.p, base.p, nullptr, stream);
          sync();
          require(table.size(stream) == size_t(count), "prefill size mismatch");
          for (Op op : {Find, AssignScores, Upsert}) {
            if (dim == 16 && op != Upsert) continue;
            std::fprintf(stderr, "d=%d lf=%d zipf=%d unique=%d window=%d %s\n",
                         dim, lf, zipf, unique, window, kNames[op]);
            // Warm only existing keys. The timed calls each see fresh misses.
            for (int i = 0; i < kSteps; ++i) {
              if (op == Find)
                table.find(kBatch, keys.p, out.p, found.p, nullptr, stream);
              else if (op == AssignScores)
                table.assign_scores(kBatch, keys.p, nullptr, stream, unique);
              else
                table.insert_or_assign(kBatch, residents.p, base.p, nullptr,
                                       stream, unique);
            }
            CUDA_CHECK(cudaMemsetAsync(before.p, 0,
                                       kRequests * sizeof(uint64_t), stream));
            table.find(kRequests, keys.p, out.p, found.p, before.p, stream);
            verify(Find, before.p, nullptr);
            CUDA_CHECK(cudaMemsetAsync(
                out.p, 0, kRequests * dim * sizeof(float), stream));
            sync();
            const auto start = std::chrono::steady_clock::now();
            for (int step = 0; step < kSteps; ++step) {
              int i = step * kBatch;
              if (op == Find)
                table.find(kBatch, keys.p + i, out.p + i * dim, found.p + i,
                           nullptr, stream);
              else if (op == AssignScores)
                table.assign_scores(kBatch, keys.p + i, nullptr, stream,
                                    unique);
              else
                table.insert_or_assign(kBatch, keys.p + i, input.p + i * dim,
                                       nullptr, stream, unique);
            }
            sync();
            us[op][window] = std::chrono::duration<double, std::micro>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
            const int expected = count + (op == Upsert ? kSteps * kNew : 0);
            require(table.size(stream) == size_t(expected),
                    "final size mismatch");
            if (op == Find) {
              verify(Find, nullptr, nullptr);
            } else {
              CUDA_CHECK(cudaMemsetAsync(after.p, 0,
                                         kRequests * sizeof(uint64_t), stream));
              table.find(kRequests, keys.p, out.p, found.p, after.p, stream);
              verify(op, after.p, before.p);
            }
          }
        }
        for (Op op : {Find, AssignScores, Upsert}) {
          if (dim == 16 && op != Upsert) continue;
          std::printf("%u,%s,%d,%d,%s,%s,%d,%d,%d,%d,%llu,%.6f,%.6f,%.6f\n",
                      seed, kNames[op], dim, lf, zipf ? "zipf" : "uniform",
                      unique ? "unique" : "nonunique", count, kRequests,
                      trace.distinct, kSteps * kNew,
                      static_cast<unsigned long long>(trace.fingerprint),
                      us[op][0], us[op][1], us[op][2]);
          std::fflush(stdout);
        }
      }
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 2, "usage: regression SEED");
    const auto seed = std::stoul(argv[1]);
    require(seed <= UINT32_MAX, "invalid seed");
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    std::puts(
        "seed,op,dim,load_pct,distribution,mode,initial_keys,requests,distinct,"
        "misses,fingerprint,us0,us1,us2");
    for (int dim : {32, 64, 128, 16}) run(seed, dim, stream);
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::fprintf(stderr, "PASS 120 cells\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
