// Public API diagnostic. A bounded predecessor delays a real lookup and its
// unlock. Concurrent assigns target disjoint keys. No timing claims.
#include <atomic>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>
#include "merlin_hashtable.cuh"

using namespace nv::merlin;
using Key = uint64_t;
constexpr int dim = 32;
__global__ void finite_predecessor(unsigned long long ticks) {
  unsigned long long begin, now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(begin));
  do {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  } while (now - begin < ticks);
}

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) return 2;
  bool one_block = argc == 4 && std::string(argv[3]) == "single";
  if (argc == 4 && !one_block) return 2;
  int n = std::stoi(argv[1]), ms = std::stoi(argv[2]);
  if (n < 1 || n > 128 || ms < 0 || ms > 1000) return 2;
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  if (std::string(prop.name) != "NVIDIA H100 NVL") return 2;
  HashTableOptions o;
  o.init_capacity = o.max_capacity = 65536;
  o.max_bucket_size = 128;
  o.dim = dim;
  o.api_lock = true;
  o.max_hbm_for_vectors = o.init_capacity * dim * sizeof(float);
  HashTable<Key, float, Key, EvictStrategy::kLru> table;
  table.init(o);
  int low, high;
  CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&low, &high));
  cudaStream_t read;
  CUDA_CHECK(cudaStreamCreateWithPriority(&read, cudaStreamNonBlocking, low));
  cudaEvent_t predecessor, released;
  CUDA_CHECK(cudaEventCreate(&predecessor));
  CUDA_CHECK(cudaEventCreate(&released));
  std::vector<Key> keys(n);
  std::vector<float> old(n * dim), updated(n * dim), result(n * dim);
  std::vector<unsigned char> mask(n);
  for (int i = 0; i < n; i++) keys[i] = i + 1;
  for (int i = 0; i < n * dim; i++) {
    old[i] = i + 1;
    updated[i] = i + 10001;
  }
  Key* dk;
  float *dv, *out;
  bool* found;
  CUDA_CHECK(cudaMalloc(&dk, n * sizeof(Key)));
  CUDA_CHECK(cudaMalloc(&dv, n * dim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&out, n * dim * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&found, n));
  CUDA_CHECK(
      cudaMemcpy(dk, keys.data(), n * sizeof(Key), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dv, old.data(), n * dim * sizeof(float),
                        cudaMemcpyHostToDevice));
  table.insert_or_assign(n, dk, dv, nullptr, read);
  table.find(n, dk, out, found, nullptr, read);
  CUDA_CHECK(cudaStreamSynchronize(read));
  CUDA_CHECK(cudaMemcpy(dv, updated.data(), n * dim * sizeof(float),
                        cudaMemcpyHostToDevice));
  std::atomic<int> ready{0}, entered{0}, complete{0};
  std::atomic<bool> go{false};
  std::vector<std::thread> threads;
  for (int i = 0; i < n; i++)
    threads.emplace_back([&, i] {
      cudaStream_t s;
      CUDA_CHECK(cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, high));
      get_lock_stream();
      ready++;
      while (!go.load()) std::this_thread::yield();
      entered++;
      table.assign(1, dk + i, dv + i * dim, nullptr, s, true);
      CUDA_CHECK(cudaStreamSynchronize(s));
      complete++;
      CUDA_CHECK(cudaStreamDestroy(s));
    });
  while (ready.load() < n) std::this_thread::yield();
  int active = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active, finite_predecessor, 1024, 0));
  int blocks = one_block ? 1 : active * prop.multiProcessorCount;
  if (ms) {
    finite_predecessor<<<blocks, 1024, 0, read>>>(ms * 1000000ULL);
    CUDA_CHECK(cudaGetLastError());
  }
  CUDA_CHECK(cudaEventRecord(predecessor, read));
  table.find(n, dk, out, found, nullptr, read);
  CUDA_CHECK(cudaEventRecord(released, read));
  auto status = cudaEventQuery(released);
  if (status != cudaErrorNotReady) CUDA_CHECK(status);
  std::fprintf(stderr, "find returned release_event=%s\n",
               cudaGetErrorName(status));
  auto before_go = cudaEventQuery(predecessor);
  if (before_go != cudaErrorNotReady) CUDA_CHECK(before_go);
  std::fprintf(stderr, "before_go predecessor=%s blocks=%d\n",
               cudaGetErrorName(before_go), ms ? blocks : 0);
  go = true;
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  std::fprintf(stderr,
               "at100ms entered=%d completed=%d predecessor=%s release=%s\n",
               entered.load(), complete.load(),
               cudaGetErrorName(cudaEventQuery(predecessor)),
               cudaGetErrorName(cudaEventQuery(released)));
  for (auto& t : threads) t.join();
  CUDA_CHECK(cudaEventSynchronize(released));
  auto verify = [&](const std::vector<float>& expected) {
    CUDA_CHECK(cudaMemcpy(mask.data(), found, n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(result.data(), out, n * dim * sizeof(float),
                          cudaMemcpyDeviceToHost));
    for (auto b : mask)
      if (!b) throw std::runtime_error("missing key");
    if (result != expected) throw std::runtime_error("incorrect generation");
  };
  verify(old);
  table.find(n, dk, out, found, nullptr, read);
  CUDA_CHECK(cudaStreamSynchronize(read));
  verify(updated);
  std::cout << "{\"workers\":" << n << ",\"completed\":" << complete.load()
            << ",\"predecessor_ms_per_block\":" << ms
            << ",\"sm_count\":" << prop.multiProcessorCount
            << ",\"theoretical_blocks_per_sm\":" << active
            << ",\"release_pending_at_find_return\":"
            << (status == cudaErrorNotReady ? "true" : "false")
            << ",\"full_values_before_after\":true,\"independent_N\":1}"
            << std::endl;
  CUDA_CHECK(cudaEventDestroy(predecessor));
  CUDA_CHECK(cudaEventDestroy(released));
  CUDA_CHECK(cudaStreamDestroy(read));
  CUDA_CHECK(cudaFree(dk));
  CUDA_CHECK(cudaFree(dv));
  CUDA_CHECK(cudaFree(out));
  CUDA_CHECK(cudaFree(found));
}
