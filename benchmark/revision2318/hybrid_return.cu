// Full values from an actually populated table larger than physical GPU HBM.
// This is a scaling/correctness probe, not a same-size pure-HBM speed
// comparison.
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>
#include "merlin_hashtable.cuh"

using namespace nv::merlin;
using K = uint64_t;
using V = float;
using S = uint64_t;
constexpr size_t CAP = size_t(1) << 27, DIM = 192, BATCH = 65536;
constexpr size_t HBM_VALUES = size_t(32) << 30;

struct Accounting : DefaultAllocator {
  std::map<void*, std::pair<MemoryType, size_t>> live;
  size_t bytes[4] = {}, peak[4] = {};
  void track(MemoryType type, void* p, size_t n) {
    live[p] = {type, n};
    bytes[type] += n;
    peak[type] = std::max(peak[type], bytes[type]);
  }
  void forget(void* p) {
    auto i = live.find(p);
    if (i == live.end()) return;
    bytes[i->second.first] -= i->second.second;
    live.erase(i);
  }
  void alloc(MemoryType t, void** p, size_t n,
             unsigned f = cudaHostAllocDefault) override {
    DefaultAllocator::alloc(t, p, n, f);
    track(t, *p, n);
  }
  void alloc_async(MemoryType t, void** p, size_t n, cudaStream_t s) override {
    DefaultAllocator::alloc_async(t, p, n, s);
    track(t, *p, n);
  }
  void free(MemoryType t, void* p) override {
    forget(p);
    DefaultAllocator::free(t, p);
  }
  void free_async(MemoryType t, void* p, cudaStream_t s) override {
    forget(p);
    DefaultAllocator::free_async(t, p, s);
  }
};

__global__ void make_payload(K* keys, V* values, K first, size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  K key = first + i;
  keys[i] = key;
  values[i * DIM] = V(key & 65535);
  values[i * DIM + 1] = V(key >> 16);
  for (size_t j = 2; j < DIM; ++j)
    values[i * DIM + j] = V((key & 65535) + j * 2 + 17);
}

void check(const std::vector<K>& keys, const std::vector<V>& values, size_t n) {
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < DIM; ++j) {
      V expected = j == 0   ? V(keys[i] & 65535)
                   : j == 1 ? V(keys[i] >> 16)
                            : V((keys[i] & 65535) + j * 2 + 17);
      if (values[i * DIM + j] != expected)
        throw std::runtime_error("full vector mismatch");
    }
}

int main() {
  try {
    cudaDeviceProp props;
    CUDA_CHECK(cudaGetDeviceProperties(&props, 0));
    if (std::string(props.name) != "NVIDIA H100 NVL") return 3;
    size_t available_kb = 0;
    std::ifstream meminfo("/proc/meminfo");
    std::string line;
    while (std::getline(meminfo, line))
      if (line.rfind("MemAvailable:", 0) == 0)
        available_kb = std::stoull(line.substr(13));
    if (available_kb * 1024 < (size_t(76) << 30)) {
      std::cerr << "INSUFFICIENT_HOST_MEMORY_FOR_96GiB_PROBE\n";
      return 77;
    }
    Accounting accounting;
    HashTableOptions options;
    options.init_capacity = options.max_capacity = CAP;
    options.dim = DIM;
    options.max_hbm_for_vectors = HBM_VALUES;
    options.max_bucket_size = 128;
    options.num_of_buckets_per_alloc = 4096;
    options.api_lock = true;
    HashTable<K, V, S, EvictStrategy::kLru> table;
    table.init(options, &accounting);
    if (accounting.bytes[Pinned] == 0)
      throw std::runtime_error("no actual pinned tier");
    for (const auto& entry : accounting.live) {
      if (entry.second.first != Device && entry.second.first != Pinned)
        continue;
      cudaPointerAttributes attrs;
      CUDA_CHECK(cudaPointerGetAttributes(&attrs, entry.first));
      if ((entry.second.first == Device &&
           attrs.type != cudaMemoryTypeDevice) ||
          (entry.second.first == Pinned && attrs.type != cudaMemoryTypeHost))
        throw std::runtime_error("table allocation placement mismatch");
    }
    K* keys;
    V* values;
    V** pointers;
    bool* found;
    CUDA_CHECK(cudaMalloc(&keys, BATCH * sizeof(K)));
    CUDA_CHECK(cudaMalloc(&values, BATCH * DIM * sizeof(V)));
    CUDA_CHECK(cudaMalloc(&pointers, BATCH * sizeof(V*)));
    CUDA_CHECK(cudaMalloc(&found, BATCH));
    for (K first = 0; first < CAP + CAP / 4; first += BATCH) {
      make_payload<<<(BATCH + 255) / 256, 256>>>(keys, values, first, BATCH);
      table.insert_or_assign(BATCH, keys, values, nullptr, 0, true);
      CUDA_CHECK(cudaDeviceSynchronize());
      if ((first / BATCH) % 128 == 0)
        std::cerr << "populated_requests=" << first + BATCH << "\n";
    }
    size_t occupancy = table.size(0);
    size_t actual_value_bytes = occupancy * DIM * sizeof(V);
    if (actual_value_bytes <= props.totalGlobalMem)
      throw std::runtime_error("actual resident values do not exceed GPU HBM");
    std::vector<K> host_keys(BATCH);
    std::vector<V> output(BATCH * DIM);
    std::vector<V*> host_pointers(BATCH);
    std::vector<unsigned char> host_found(BATCH);
    size_t sampled_host_total = 0;
    for (size_t offset : {size_t(0), CAP / 2, CAP - BATCH}) {
      size_t count =
          table.export_batch(BATCH, offset, keys, values, nullptr, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      if (!count) throw std::runtime_error("empty sampled region");
      CUDA_CHECK(cudaMemcpy(host_keys.data(), keys, count * sizeof(K),
                            cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(output.data(), values, count * DIM * sizeof(V),
                            cudaMemcpyDeviceToHost));
      check(host_keys, output, count);
      table.find(count, keys, pointers, found, nullptr, 0, true);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(host_pointers.data(), pointers, count * sizeof(V*),
                            cudaMemcpyDeviceToHost));
      size_t sampled_host = 0, sampled_device = 0;
      for (size_t i = 0; i < count; i += std::max(size_t(1), count / 32)) {
        cudaPointerAttributes attrs;
        CUDA_CHECK(cudaPointerGetAttributes(&attrs, host_pointers[i]));
        sampled_host += attrs.type == cudaMemoryTypeHost;
        sampled_device += attrs.type == cudaMemoryTypeDevice;
      }
      sampled_host_total += sampled_host;
      auto start = std::chrono::steady_clock::now();
      table.find(count, keys, values, found, nullptr, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(output.data(), values, count * DIM * sizeof(V),
                            cudaMemcpyDeviceToHost));
      CUDA_CHECK(
          cudaMemcpy(host_found.data(), found, count, cudaMemcpyDeviceToHost));
      double service_s = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - start)
                             .count();
      for (size_t i = 0; i < count; ++i)
        if (!host_found[i])
          throw std::runtime_error("quiescent sampled key lost");
      check(host_keys, output, count);
      std::cout
          << "{\"phase\":\"hybrid_full_return\",\"independent_N\":1,\"dim\":"
          << DIM << ",\"occupancy\":" << occupancy
          << ",\"actual_value_bytes\":" << actual_value_bytes
          << ",\"physical_gpu_hbm_bytes\":" << props.totalGlobalMem
          << ",\"table_device_requested_bytes\":" << accounting.bytes[Device]
          << ",\"table_pinned_requested_bytes\":" << accounting.bytes[Pinned]
          << ",\"offset\":" << offset << ",\"returned_vectors\":" << count
          << ",\"sampled_host_pointers\":" << sampled_host
          << ",\"sampled_device_pointers\":" << sampled_device
          << ",\"full_cpu_return_s\":" << service_s
          << ",\"same_size_hbm_speed_comparison\":false,\"correct\":true}\n";
    }
    if (!sampled_host_total)
      throw std::runtime_error("no sampled host-tier return");
    CUDA_CHECK(cudaFree(keys));
    CUDA_CHECK(cudaFree(values));
    CUDA_CHECK(cudaFree(pointers));
    CUDA_CHECK(cudaFree(found));
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 2;
  }
}
