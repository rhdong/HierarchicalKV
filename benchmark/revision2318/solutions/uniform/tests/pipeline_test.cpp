#include <cuda_runtime.h>
#include <dlfcn.h>
#include <unistd.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
using K = uint64_t;
using S = uint64_t;
void ck(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void require(bool b, const char* s) {
  if (!b) throw std::runtime_error(s);
}
template <class T>
T sym(void* h, const char* n) {
  auto p = dlsym(h, n);
  if (!p) throw std::runtime_error(n);
  return reinterpret_cast<T>(p);
}
struct State {
  std::vector<K> keys;
  std::map<K, S> scores;
};
struct Buffer {
  size_t n;
  S scalar;
  bool verify_prepared = false;
  K* keys;
  S* scores;
  float *values, *host;
  bool* found;
  std::vector<K> input;
  Buffer(std::vector<K> k, S score) : n(k.size()), scalar(score), input(k) {
    ck(cudaMalloc(&keys, n * 8));
    ck(cudaMalloc(&scores, n * 8));
    ck(cudaMalloc(&values, n * 128));
    ck(cudaMalloc(&found, n));
    ck(cudaMallocHost(&host, n * 128));
    std::vector<S> s(n, score);
    ck(cudaMemcpy(keys, k.data(), n * 8, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(scores, s.data(), n * 8, cudaMemcpyHostToDevice));
    ck(cudaMemset(values, 0xee, n * 128));
    ck(cudaMemset(found, 0x55, n));
    std::memset(host, 0xdd, n * 128);
    ck(cudaDeviceSynchronize());
  }
  ~Buffer() {
    cudaFree(keys);
    cudaFree(scores);
    cudaFree(values);
    cudaFree(found);
    cudaFreeHost(host);
  }
  void check(const std::vector<uint32_t>& gold, const State& before) {
    // Check the CPU return before issuing any CUDA call that could hide an
    // early return.
    for (size_t i = 0; i < n; ++i)
      require(std::memcmp(host + i * 32, gold.data() + input[i] * 32, 128) == 0,
              "full return bit mismatch or incomplete D2H");
    if (verify_prepared) {
      std::vector<S> actual(n);
      ck(cudaMemcpy(actual.data(), scores, n * 8, cudaMemcpyDeviceToHost));
      require(std::all_of(actual.begin(), actual.end(),
                          [&](S x) { return x == scalar; }),
              "incomplete prepared per-request score array");
    }
    std::vector<unsigned char> f(n);
    ck(cudaMemcpy(f.data(), found, n, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; ++i)
      require(f[i] == unsigned(std::binary_search(before.keys.begin(),
                                                  before.keys.end(), input[i])),
              "pre-call mask mismatch");
  }
};
struct Engine {
  bool huge;
  void *lib, *cache;
  std::string path;
  size_t cap;
  using HK = int (*)(void*, size_t, K*, const float*, float*, bool*, const S*,
                     float*);
  using HC = int (*)(void*, size_t, K*, const float*, float*, bool*, S*, S,
                     float*);
  using HG = int (*)(void*, size_t, const long long*, const float*, float*,
                     bool*, float*);
  using HM = int (*)(void*, size_t*, K**, S**);
  using GM = int (*)(void*, size_t*, long long**);
  HC constant = nullptr;
  bool constant_mode = false;
  HK hkv = nullptr;
  HG ctr = nullptr;
  HM hm = nullptr;
  GM gm = nullptr;
  void (*destroy)(void*);
  const char* (*error)();
  Engine(bool h) : huge(h), cap(h ? 256 : 128) {
    const char* p =
        std::getenv(h ? "HUGECTR_PIPELINE_LIBRARY" : "HKV_PIPELINE_LIBRARY");
    require(p, "missing pipeline library");
    path = p;
    lib = dlopen(p, RTLD_NOW | RTLD_LOCAL);
    if (!lib) throw std::runtime_error(dlerror());
    if (h) {
      cache = sym<void* (*)(size_t)>(lib, "huge_overlap_create")(cap);
      destroy = sym<void (*)(void*)>(lib, "huge_overlap_delete");
      ctr = sym<HG>(lib, "huge_readthrough_return");
      gm = sym<GM>(lib, "huge_metadata_host");
      error = sym<const char* (*)()>(lib, "huge_error");
    } else {
      cache = sym<void* (*)(size_t)>(lib, "epoch_overlap_create")(cap);
      destroy = sym<void (*)(void*)>(lib, "epoch_overlap_delete");
      hkv = sym<HK>(lib, "epoch_readthrough_return");
      hm = sym<HM>(lib, "epoch_metadata_host");
      error = sym<const char* (*)()>(lib, "hkv_error");
      constant_mode = std::getenv("HKV_CONSTANT_MODE") != nullptr;
      if (constant_mode)
        constant = sym<HC>(lib, "epoch_readthrough_constant_return");
    }
    require(cache, "cache creation failed");
  }
  ~Engine() {
    destroy(cache); /* Keep modules loaded through CUDA runtime shutdown. */
  }
  void run(Buffer& b, const float* backing) {
    if (constant_mode) {
      ck(cudaMemset(b.scores, 0xad, b.n * 8));
      ck(cudaDeviceSynchronize());
    }
    int e = constant_mode ? constant(cache, b.n, b.keys, backing, b.values,
                                     b.found, b.scores, b.scalar, b.host)
            : huge ? ctr(cache, b.n, reinterpret_cast<const long long*>(b.keys),
                         backing, b.values, b.found, b.host)
                   : hkv(cache, b.n, b.keys, backing, b.values, b.found,
                         b.scores, b.host);
    if (e) throw std::runtime_error(error());
    b.verify_prepared = constant_mode;
  }
  State dump() {
    State s;
    size_t n = 0;
    if (huge) {
      long long* k = nullptr;
      require(gm(cache, &n, &k) == 0, "HugeCTR dump failed");
      for (size_t i = 0; i < n; ++i) s.keys.push_back(K(k[i]));
    } else {
      K* k = nullptr;
      S* v = nullptr;
      require(hm(cache, &n, &k, &v) == 0, "HKV dump failed");
      for (size_t i = 0; i < n; ++i) {
        s.keys.push_back(k[i]);
        s.scores[k[i]] = v[i];
      }
    }
    require(n > 0 && n <= cap, "invalid occupancy");
    std::sort(s.keys.begin(), s.keys.end());
    require(std::adjacent_find(s.keys.begin(), s.keys.end()) == s.keys.end(),
            "duplicate resident key");
    return s;
  }
};
void exercise(bool huge, unsigned seed, void* helper) {
  Engine e(huge);
  constexpr size_t vocab = 4096;
  std::vector<uint32_t> gold(vocab * 32);
  for (size_t k = 0; k < vocab; ++k)
    for (size_t j = 0; j < 32; ++j) {
      uint32_t b;
      float v = float(k * 32 + j);
      std::memcpy(&b, &v, 4);
      switch (j % 8) {
        case 1:
          b = 0x80000000u;
          break;
        case 2:
          b = 0x7fc00000u | uint32_t(k + 1);
          break;
        case 3:
          b = 0x7f800000u;
          break;
        case 4:
          b = 0xff800000u;
          break;
        case 5:
          b = 1 + uint32_t(k);
          break;
        case 6:
          b = 0x80800000u | uint32_t(k);
          break;
      }
      gold[k * 32 + j] = b;
    }
  float* backing = nullptr;
  ck(cudaMallocManaged(&backing, gold.size() * 4));
  std::memcpy(backing, gold.data(), gold.size() * 4);
  auto prefetch = sym<int (*)(void*, size_t)>(helper, "hkv_backing_to_cpu");
  require(prefetch(backing, gold.size() * 4) == 0, "CPU prefetch failed");
  std::vector<K> warm(128);
  for (size_t i = 0; i < warm.size(); ++i) warm[i] = i;
  Buffer w(warm, 1);
  e.run(w, backing);
  for (size_t i = 0; i < w.n; ++i)
    require(std::memcmp(w.host + i * 32, gold.data() + i * 32, 128) == 0,
            "warm bit mismatch");
  State state = e.dump();
  if (!huge) {
    require(state.keys.size() == 128, "HKV warm occupancy");
    for (auto x : state.scores)
      require(x.second == 1, "warm exact score mismatch");
  }
  std::mt19937 rng(seed);
  uint64_t signature = 1469598103934665603ull;
  for (size_t n : {size_t(1), size_t(3), size_t(31), size_t(33), size_t(129),
                   size_t(4099)}) {
    State before = state;
    size_t span = std::min(size_t(64), before.keys.size() / 2 + 1);
    std::vector<K> a(n), b(n);
    for (size_t i = 0; i < n; ++i) {
      a[i] = before.keys[rng() % span];
      b[i] = before.keys[(rng() % span + span / 2) % before.keys.size()];
      signature = (signature ^ a[i]) * 1099511628211ull;
      signature = (signature ^ b[i]) * 1099511628211ull;
    }
    Buffer x(a, 2), y(b, 3);
    std::exception_ptr failure[2];
    auto worker = [&](int i, Buffer& v) {
      try {
        ck(cudaSetDevice(0));
        e.run(v, backing);
        v.check(gold, before);
      } catch (...) {
        failure[i] = std::current_exception();
      }
    };
    std::thread t(worker, 0, std::ref(x)), u(worker, 1, std::ref(y));
    t.join();
    u.join();
    for (auto f : failure)
      if (f) std::rethrow_exception(f);
    state = e.dump();
    require(state.keys == before.keys, "hit-only resident set changed");
    if (!huge) {
      auto ab = before.scores, ba = before.scores;
      for (K k : a) ab[k] = 2;
      for (K k : b) ab[k] = 3;
      for (K k : b) ba[k] = 3;
      for (K k : a) ba[k] = 2;
      require(state.scores == ab || state.scores == ba,
              "non-serial/torn score state");
    }
  }
  std::vector<bool> ever(vocab);
  for (K k : warm) ever[k] = true;
  std::vector<S> last(vocab);
  if (!huge)
    for (auto p : state.scores) last[p.first] = p.second;
  for (unsigned round = 0; round < 4; ++round) {
    std::vector<K> keys(4099);
    for (auto& k : keys) {
      k = rng() % vocab;
      signature = (signature ^ k) * 1099511628211ull;
    }
    Buffer b(keys, 4 + round);
    State before = state;
    require(prefetch(backing, gold.size() * 4) == 0, "CPU prefetch failed");
    e.run(b, backing);
    b.check(gold, before);
    for (K k : keys) {
      last[k] = 4 + round;
      ever[k] = true;
    }
    state = e.dump();
    for (K k : state.keys)
      require(k < vocab && ever[k], "unrequested/out-of-bounds resident key");
    if (!huge)
      for (auto p : state.scores)
        require(p.second == last[p.first], "exact resident score mismatch");
  }
  ck(cudaFree(backing));
  std::cout << "{\"engine\":\"" << (huge ? "hugectr" : "hkv")
            << "\",\"seed\":" << seed << ",\"signature\":" << signature
            << ",\"concurrent_shapes\":6,\"mixed_miss_batches\":4,\"full_"
               "bitwise_returns\":true,\"masks\":true,\"resident_unique\":true,"
               "\"score_oracle\":"
            << (huge ? "false" : "true") << "}" << std::endl;
}
std::string device_uuid(const cudaUUID_t& value) {
  std::ostringstream out;
  out << std::hex << std::setfill('0');
  for (size_t i = 0; i < 16; ++i) {
    if (i == 4 || i == 6 || i == 8 || i == 10) out << '-';
    out << std::setw(2) << unsigned(static_cast<unsigned char>(value.bytes[i]));
  }
  return out.str();
}
int main(int argc, char** argv) {
  try {
    require(argc == 2, "seed argument required");
    unsigned seed = std::stoul(argv[1]);
    require(seed >= 42 && seed <= 46, "invalid test seed");
    ck(cudaSetDevice(0));
    cudaDeviceProp p{};
    ck(cudaGetDeviceProperties(&p, 0));
    require(std::string(p.name) == "NVIDIA H100 NVL", "wrong GPU class");
    const char* name = std::getenv("HKV_PIPELINE_LIBRARY");
    require(name, "missing HKV library");
    void* helper = dlopen(name, RTLD_NOW | RTLD_LOCAL);
    require(helper, "helper load failed");
    exercise(false, seed, helper);
    exercise(true, seed, helper);
    ck(cudaDeviceSynchronize());
    std::cout << "{\"pass\":true,\"seed\":" << seed << ",\"pid\":" << getpid()
              << ",\"cc\":" << p.major << p.minor << ",\"gpu_uuid\":\""
              << device_uuid(p.uuid) << "\"}" << std::endl;
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "PIPELINE_TEST_FAIL " << e.what() << std::endl;
    return 1;
  }
}
