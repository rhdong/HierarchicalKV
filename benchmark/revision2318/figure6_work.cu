// Figure 6 work accounting. Build once per backend. The measured boundary
// covers GPU lookup and, where needed, a separate full-value gather.
// No CPU adapter, correctness check or prefill is inside the event intervals.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>
#if KIND == 0
#include <warpcore/single_value_hash_table.cuh>
#elif KIND == 1
#include <bght/bcht.hpp>
#elif KIND == 2
#include <bght/p2bht.hpp>
#elif KIND == 3
#include <cuco/static_map.cuh>
#elif KIND == 4
#include "merlin_hashtable.cuh"
#else
#error unknown backend
#endif
using K = uint64_t;
constexpr size_t C = 128UL << 20, B = 1UL << 20, D = 32;
constexpr K first_key = KIND == 4 ? 0 : 1;
struct alignas(16) Row {
  float v[D];
};
void ck(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template <typename T>
T* buffer(size_t n) {
  T* p;
  ck(cudaMalloc(&p, n * sizeof(T)));
  return p;
}
__device__ float component(K id, int j) {
  return j == 0   ? float((id & 65535) + 1)
         : j == 1 ? float(id >> 16)
                  : float((id & 65535) + j + 1);
}
#if KIND == 1 || KIND == 2
using Pair = bght::pair<K, K>;
#elif KIND == 3
using Pair = cuco::pair<K, K>;
#else
struct Pair {
  K a, b;
};
#endif
__global__ void fill(K* keys, Row* values, Pair* pairs, K offset, size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  K id = offset + i;
  keys[i] = id + first_key;
  if (pairs) pairs[i] = Pair{id + first_key, id};
  for (int j = 0; j < D; j++) values[i].v[j] = component(id, j);
}
__global__ void gather(const K* indices, const Row* values, Row* out,
                       size_t rows) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  K row = indices[i / D];
  out[i / D].v[i % D] = row < rows ? values[row].v[i % D] : 0;
}
__global__ void audit(const K* keys, const K* indices, const Row* out,
                      const bool* mask, unsigned long long* result) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const K id = keys[i] - first_key;
#if KIND == 0
  bool hit = out[i].v[0] != 0;
#elif KIND == 4
  bool hit = mask[i];
#else
  bool hit = indices[i] != ~K(0);
  if (hit && indices[i] != id) atomicAdd(result + 1, 1ULL);
#endif
  if (hit) {
    for (int j = 0; j < D; j++)
      if (out[i].v[j] != component(id, j)) {
        atomicAdd(result + 1, 1ULL);
        break;
      }
  }
  int count = __popc(__ballot_sync(0xffffffff, hit));
  if ((threadIdx.x & 31) == 0 && count)
    atomicAdd(result, (unsigned long long)count);
}
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  int level = std::stoi(argv[1]);
  int seed = std::stoi(argv[2]);
  if (level < 25 || level > 100) return 2;
  const float lf = level / 100.f;
  const size_t rows = size_t(C * lf),
               requested = size_t(ceil(double(rows) / lf));
  constexpr size_t chunk = KIND == 4 ? B : 4 * B;
  K* keys = buffer<K>(chunk);
  K* indices = buffer<K>(B);
  bool* mask = buffer<bool>(B);
  Row* out = buffer<Row>(B);
  Row* values = buffer<Row>(KIND == 0 || KIND == 4 ? chunk : rows);
  Pair* pairs = KIND >= 1 && KIND <= 3 ? buffer<Pair>(chunk) : nullptr;
  size_t slots = requested;
#if KIND == 0
  warpcore::SingleValueHashTable<K, Row> table(requested);
  slots = table.capacity();
#elif KIND == 1
  bght::bcht<K, K> table(requested, ~K(0), ~K(0));
#elif KIND == 2
  bght::p2bht<K, K> table(requested, ~K(0), ~K(0));
#elif KIND == 3
  cuco::static_map<K, K> table(requested, cuco::empty_key<K>{~K(0)},
                               cuco::empty_value<K>{~K(0)});
  slots = table.capacity();
#else
  nv::merlin::HashTableOptions options;
  options.init_capacity = options.max_capacity = C;
  options.dim = D;
  options.max_hbm_for_vectors = 16UL << 30;
  nv::merlin::HashTable<K, float, K, nv::merlin::EvictStrategy::kLru,
                        nv::merlin::Sm80>
      table;
  table.init(options);
  slots = C;
#endif
#if KIND == 1 || KIND == 2
  constexpr size_t bucket = decltype(table)::bucket_size;
  slots = ((requested + bucket - 1) / bucket) * bucket;
#endif
  auto* counters = buffer<unsigned long long>(2);
  auto insert = [&](size_t off, size_t n) {
    fill<<<(n + 255) / 256, 256>>>(keys, values + (pairs ? off : 0), pairs, off,
                                   n);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
#if KIND == 0
    table.insert(keys, values, n, 0);
#elif KIND == 4
    table.insert_or_assign(n, keys, reinterpret_cast<float*>(values), nullptr,
                           0, true);
#else
    table.insert(pairs, pairs + n);
#endif
    ck(cudaDeviceSynchronize());
  };
  auto lookup = [&]() {
#if KIND == 0
    table.retrieve(keys, B, out, 0);
#elif KIND == 4
    table.find(B, keys, reinterpret_cast<float*>(out), mask, nullptr, 0);
#else
    table.find(keys, keys + B, indices);
#endif
  };
  auto materialize = [&]() {
#if KIND >= 1 && KIND <= 3
    gather<<<B * D / 256, 256>>>(indices, values, out, rows);
    ck(cudaGetLastError());
#endif
  };
  auto count = [&]() {
    ck(cudaMemset(counters, 0, 2 * sizeof(*counters)));
    audit<<<B / 256, 256>>>(keys, indices, out, mask, counters);
    unsigned long long h[2];
    ck(cudaMemcpy(h, counters, sizeof(h), cudaMemcpyDeviceToHost));
    if (h[1]) throw std::runtime_error("unexpected index or value");
    return h[0];
  };
  for (size_t i = 0; i < rows - B; i += chunk)
    insert(i, std::min(chunk, rows - B - i));
  auto pre = table.size();
  ck(cudaDeviceSynchronize());
  insert(rows - B, B);
  auto post = table.size();
  ck(cudaDeviceSynchronize());
  printf("STATE,%d,%d,%d,%zu,%zu,%zu,%zu\n", KIND, level, seed, slots, rows,
         size_t(pre), size_t(post));
  fflush(stdout);
  ck(cudaMemset(out, 0, B * sizeof(Row)));
  lookup();
  materialize();
  ck(cudaDeviceSynchronize());
  auto back = count();
  printf("LAST,%llu\n", back);
  fflush(stdout);
  std::vector<K> query(B);
  std::mt19937_64 engine(seed);
  std::uniform_int_distribution<K> distribution(0, rows - 1);
  K hash = 0;
  for (auto& key : query) {
    K v = distribution(engine);
    hash = hash * 1099511628211ULL + v;
    key = v + first_key;
  }
  ck(cudaMemcpy(keys, query.data(), B * sizeof(K), cudaMemcpyHostToDevice));
  cudaEvent_t a, b, c;
  ck(cudaEventCreate(&a));
  ck(cudaEventCreate(&b));
  ck(cudaEventCreate(&c));
  for (int k = 0; k < 8; k++) {
    ck(cudaMemset(out, 0, B * sizeof(Row)));
    ck(cudaDeviceSynchronize());
    ck(cudaEventRecord(a));
    lookup();
    ck(cudaEventRecord(b));
    materialize();
    ck(cudaEventRecord(c));
    ck(cudaEventSynchronize(c));
    float t, g;
    ck(cudaEventElapsedTime(&t, a, b));
    ck(cudaEventElapsedTime(&g, b, c));
    auto hit = count();
    if (k >= 3)
      printf("FIND,%d,%llu,%llu,%.9g,%.9g\n", k, (unsigned long long)hash, hit,
             t, pairs ? g : 0.f);
  }
  ck(cudaEventDestroy(a));
  ck(cudaEventDestroy(b));
  ck(cudaEventDestroy(c));
  ck(cudaFree(counters));
  ck(cudaFree(keys));
  ck(cudaFree(indices));
  ck(cudaFree(mask));
  ck(cudaFree(out));
  ck(cudaFree(values));
  if (pairs) ck(cudaFree(pairs));
}
