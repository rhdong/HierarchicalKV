// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Reuse exactly the original input generator, payload and verification kernels.
#define main default_regression_driver_main
#include "default_regression.cu"
#undef main

namespace {
constexpr int kBucketBits = 13;
static_assert((1 << kBucketBits) * 128 == kCapacity);

__global__ void home_bucket(int n, const Key* keys, int* buckets) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    buckets[i] = (nv::merlin::Murmur3HashDevice(keys[i]) % kCapacity) / 128;
}

// One warp at the start of a bucket run gathers all rows of that run. HKV
// retains its own per-key insertion algorithm, including victim selection.
__global__ void gather_buckets(int n, int words, const int* bucket,
                               const int* pos, const Key* keys,
                               const float4* values, Key* ordered,
                               float4* packed) {
  const int first = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (first >= n || (first && bucket[first - 1] == bucket[first])) return;
  const int lane = threadIdx.x % 32;
  const int col = lane % words;
  for (int i = first + lane / words; i < n && bucket[i] == bucket[first];
       i += 32 / words) {
    const int src = pos[i];
    if (!col) ordered[i] = keys[src];
    packed[i * words + col] = values[src * words + col];
  }
}

struct Pack {
  Buffer<Key> sorted{kBatch}, distinct{kBatch}, ordered{kBatch};
  Buffer<int> index{kBatch}, sorted_index{kBatch}, selected{kBatch};
  Buffer<int> count{1}, bucket{kBatch}, grouped{kBatch}, position{kBatch};
  Buffer<float> packed;
  cudaStream_t stream;
  Buffer<unsigned char> workspace;
  size_t bytes = 0;

  size_t required() {
    size_t a = 0, b = 0, c = 0;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, a, ordered.p, sorted.p,
                                               index.p, sorted_index.p, kBatch,
                                               0, 64, stream));
    CUDA_CHECK(cub::DeviceSelect::UniqueByKey(
        nullptr, b, sorted.p, sorted_index.p, distinct.p, selected.p, count.p,
        kBatch, stream));
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, c, bucket.p, grouped.p,
                                               selected.p, position.p, kBatch,
                                               0, kBucketBits, stream));
    return std::max({a, b, c});
  }

  Pack(cudaStream_t s, int dim)
      : packed(kBatch * dim), stream(s), workspace(required()) {
    bytes = required();
    std::vector<int> ids(kBatch);
    std::iota(ids.begin(), ids.end(), 0);
    CUDA_CHECK(cudaMemcpy(index.p, ids.data(), kBatch * sizeof(int),
                          cudaMemcpyHostToDevice));
  }

  int prepare(const Key* keys, const float* values, int dim) {
    size_t size = bytes;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        workspace.p, size, keys, sorted.p, index.p, sorted_index.p, kBatch, 0,
        64, stream));
    size = bytes;
    CUDA_CHECK(cub::DeviceSelect::UniqueByKey(
        workspace.p, size, sorted.p, sorted_index.p, distinct.p, selected.p,
        count.p, kBatch, stream));
    int n;
    // The public API needs the number of unique rows on the host.
    CUDA_CHECK(cudaMemcpyAsync(&n, count.p, sizeof(int), cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(n > 0 && n <= kBatch, "invalid unique count");
    home_bucket<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        n, distinct.p, bucket.p);
    CUDA_CHECK(cudaGetLastError());
    size = bytes;
    CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        workspace.p, size, bucket.p, grouped.p, selected.p, position.p, n, 0,
        kBucketBits, stream));
    gather_buckets<<<(n * 32 + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        n, dim / 4, grouped.p, position.p, keys,
        reinterpret_cast<const float4*>(values), ordered.p,
        reinterpret_cast<float4*>(packed.p));
    CUDA_CHECK(cudaGetLastError());
    return n;
  }
};

void upserts(unsigned seed, int dim, cudaStream_t stream, bool sort) {
  require(dim == 16 || dim == 32 || dim == 64 || dim == 128,
          "invalid dimension");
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
  Pack pack(stream, dim);

  auto apply = [&](const Key* k, const float* v) {
    if (!sort) {
      table.insert_or_assign(kBatch, k, v, nullptr, stream, false);
      return kBatch;
    }
    const int n = pack.prepare(k, v, dim);
    table.insert_or_assign(n, pack.ordered.p, pack.packed.p, nullptr, stream,
                           true);
    return n;
  };
  for (int lf : {25, 50, 90}) {
    const int count = kCapacity * lf / 100;
    auto pool = domain(count);
    CUDA_CHECK(cudaMemcpyAsync(residents.p, pool.data(), count * sizeof(Key),
                               cudaMemcpyHostToDevice, stream));
    fill<<<(count * dim + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        count, residents.p, dim, base.p, false);
    CUDA_CHECK(cudaGetLastError());

    auto verify = [&](Op op, uint64_t* scores, const uint64_t* prior) {
      CUDA_CHECK(
          cudaMemsetAsync(scores, 0, kRequests * sizeof(uint64_t), stream));
      CUDA_CHECK(
          cudaMemsetAsync(out.p, 0, kRequests * dim * sizeof(float), stream));
      table.find(kRequests, keys.p, out.p, found.p, scores, stream);
      CUDA_CHECK(cudaMemsetAsync(errors.p, 0, 3 * sizeof(unsigned), stream));
      check<<<kRequests / kThreads, kThreads, 0, stream>>>(
          keys.p, pool[count - 1], dim, op, found.p, out.p, scores, prior,
          errors.p);
      CUDA_CHECK(cudaGetLastError());
      unsigned bad[3];
      CUDA_CHECK(cudaMemcpyAsync(bad, errors.p, sizeof(bad),
                                 cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      if (bad[0] || bad[1] || bad[2]) {
        std::fprintf(stderr, "mask=%u score=%u vector=%u\n", bad[0], bad[1],
                     bad[2]);
        throw std::runtime_error("validation failed");
      }
    };

    for (bool zipf : {false, true}) {
      const auto trace = generate(seed, pool, count, zipf, false);
      CUDA_CHECK(cudaMemcpyAsync(keys.p, trace.keys.data(),
                                 kRequests * sizeof(Key),
                                 cudaMemcpyHostToDevice, stream));
      fill<<<kRequests * dim / kThreads, kThreads, 0, stream>>>(
          kRequests, keys.p, dim, input.p, true);
      CUDA_CHECK(cudaGetLastError());
      std::array<double, kWindows> us{};
      for (int window = 0; window < kWindows; ++window) {
        std::fprintf(stderr, "d=%d lf=%d zipf=%d window=%d sorted=%d\n", dim,
                     lf, zipf, window, sort);
        table.clear(stream);
        table.insert_or_assign(count, residents.p, base.p, nullptr, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        require(table.size(stream) == size_t(count), "prefill size mismatch");
        for (int i = 0; i < kSteps; ++i) apply(residents.p, base.p);
        verify(Find, before.p, nullptr);
        CUDA_CHECK(
            cudaMemsetAsync(out.p, 0, kRequests * dim * sizeof(float), stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        int selected = 0;
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < kRequests; i += kBatch)
          selected += apply(keys.p + i, input.p + i * dim);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        us[window] = std::chrono::duration<double, std::micro>(
                         std::chrono::steady_clock::now() - start)
                         .count();
        require(selected == (sort ? trace.distinct : kRequests),
                "wrong batch counts");
        require(table.size(stream) == size_t(count + kSteps * kNew),
                "final size mismatch");
        verify(Upsert, after.p, before.p);
      }
      std::printf(
          "%u,insert_or_assign,%d,%d,%s,nonunique,%d,%d,%d,%d,%llu,%.6f,%.6f,%."
          "6f\n",
          seed, dim, lf, zipf ? "zipf" : "uniform", count, kRequests,
          trace.distinct, kSteps * kNew,
          static_cast<unsigned long long>(trace.fingerprint), us[0], us[1],
          us[2]);
      std::fflush(stdout);
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 3, "usage: sorted SEED fallback|sorted");
    const auto seed = std::stoul(argv[1]);
    const std::string mode = argv[2];
    require(seed <= UINT32_MAX && (mode == "fallback" || mode == "sorted"),
            "invalid argument");
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    std::puts(
        "seed,op,dim,load_pct,distribution,mode,initial_keys,requests,distinct,"
        "misses,fingerprint,us0,us1,us2");
    for (int dim : {32, 64, 128, 16})
      upserts(seed, dim, stream, mode == "sorted");
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::fprintf(stderr, "PASS 24 cells %s\n", argv[2]);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
