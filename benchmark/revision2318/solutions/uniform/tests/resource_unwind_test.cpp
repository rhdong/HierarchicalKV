// CPU-only CUDA fault model. resource_adapters.inc contains the complete,
// unmodified struct definitions extracted from the actual adapter sources.
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
enum class Kind { Device, Pinned, Stream, Event };
std::map<void*, Kind> live;
int fail_step = 0, attempts = 0, acquired = 0, released = 0;
int cleanup_status = 0, invalid_release = 0;
int epoch_live = 0, epoch_created = 0, epoch_destroyed = 0;
int cache_live = 0, cache_created = 0, cache_destroyed = 0;
struct InjectedFailure : std::runtime_error {
  int step;
  explicit InjectedFailure(int value)
      : std::runtime_error("original failure " + std::to_string(value)),
        step(value) {}
};
void check(int status) {
  if (status) throw InjectedFailure(status);
}
int acquire(void** output, Kind kind) {
  ++attempts;
  if (attempts == fail_step) return fail_step;
  *output = new char;
  live.emplace(*output, kind);
  ++acquired;
  return 0;
}
int release(void* value, Kind kind) {
  if (!value) return cleanup_status;
  auto it = live.find(value);
  if (it == live.end() || it->second != kind) {
    ++invalid_release;
    return 92;
  }
  delete static_cast<char*>(value);
  live.erase(it);
  ++released;
  return cleanup_status;
}
}  // namespace

#define CUDA_CHECK(value) check(value)
using cudaStream_t = void*;
using cudaEvent_t = void*;
constexpr unsigned cudaStreamNonBlocking = 1;
constexpr unsigned cudaEventDisableTiming = 2;
int cudaStreamCreateWithFlags(cudaStream_t* value, unsigned flags) {
  require(flags == cudaStreamNonBlocking, "wrong stream flags");
  return acquire(value, Kind::Stream);
}
int cudaEventCreateWithFlags(cudaEvent_t* value, unsigned flags) {
  require(flags == cudaEventDisableTiming, "wrong event flags");
  return acquire(value, Kind::Event);
}
int cudaStreamDestroy(cudaStream_t value) {
  return release(value, Kind::Stream);
}
int cudaEventDestroy(cudaEvent_t value) { return release(value, Kind::Event); }
template <class T>
int cudaMalloc(T** value, size_t bytes) {
  require(bytes > 0, "empty allocation");
  void* memory = nullptr;
  int status = acquire(&memory, Kind::Device);
  if (!status) *value = static_cast<T*>(memory);
  return status;
}
int cudaFree(void* value) { return release(value, Kind::Device); }
int cudaFreeHost(void* value) { return release(value, Kind::Pinned); }
constexpr unsigned cudaHostAllocMapped = 4;
int cudaHostGetDevicePointer(void** output, void* host, unsigned flags) {
  require(flags == 0 && live.at(host) == Kind::Pinned, "invalid host mapping");
  ++attempts;
  if (attempts == fail_step) return fail_step;
  *output = host;
  return 0;
}

// These dependencies model allocator ownership and automatic member unwind,
// not native cache behavior. The actual EpochCache definition is extracted.
using K = uint64_t;
using S = uint64_t;
using V = float;
enum MemoryType { Device, Pinned };
struct CountAllocator {
  size_t current[2] = {};
  std::map<void*, std::pair<MemoryType, size_t>> owned;
  void alloc(MemoryType kind, void** pointer, size_t bytes,
             unsigned flags = 0) {
    require(bytes > 0 && (kind != Pinned || flags == cudaHostAllocMapped),
            "invalid audit allocation");
    check(acquire(pointer, kind == Pinned ? Kind::Pinned : Kind::Device));
    owned.emplace(*pointer, std::make_pair(kind, bytes));
    current[kind] += bytes;
  }
  void free(MemoryType kind, void* pointer) {
    auto found = owned.find(pointer);
    require(found != owned.end() && found->second.first == kind,
            "allocator release mismatch");
    current[kind] -= found->second.second;
    owned.erase(found);
    check(release(pointer, kind == Pinned ? Kind::Pinned : Kind::Device));
  }
};
struct HashTableOptions {
  size_t init_capacity = 0, max_capacity = 0, dim = 0;
  size_t max_bucket_size = 0, max_hbm_for_vectors = 0;
  int table_mode = 0;
  bool api_lock = false;
};
struct EvictStrategy {
  static constexpr int kCustomized = 1;
};
struct TableMode {
  static constexpr int kMemory = 1, kThroughput = 2;
};
template <class, class, class, int>
struct HashTable {
  size_t cap = 0;
  HashTable() {
    ++epoch_live;
    ++epoch_created;
  }
  ~HashTable() {
    --epoch_live;
    ++epoch_destroyed;
  }
  void init(const HashTableOptions& options, CountAllocator*) {
    cap = options.init_capacity;
    require(cap == 256 && options.max_capacity == cap && options.dim == 32 &&
                options.max_bucket_size == 128 && options.api_lock,
            "epoch cache setup changed");
  }
  size_t capacity() const { return cap; }
};
#define MERLIN_CHECK(condition, message) require(condition, message)
struct Huge {
  Huge(size_t sets, size_t dim) {
    require(sets == 4 && dim == 32, "native cache geometry changed");
    ++cache_live;
    ++cache_created;
  }
  ~Huge() {
    --cache_live;
    ++cache_destroyed;
  }
};

#include "resource_adapters.inc"

template <class Adapter>
int exercise(const char* name, int steps, int epoch_objects,
             int cache_objects) {
  int scenarios = 0;
  for (int cleanup_result : {0, 91}) {
    for (int failure = 0; failure <= steps; ++failure) {
      require(live.empty(), "unclean test start");
      fail_step = failure;
      attempts = acquired = released = invalid_release = 0;
      epoch_live = epoch_created = epoch_destroyed = 0;
      cache_live = cache_created = cache_destroyed = 0;
      cleanup_status = cleanup_result;
      bool caught = false;
      try {
        std::unique_ptr<Adapter> adapter(new Adapter(256));
        require(failure == 0, "requested construction failure was skipped");
        require(live.size() == size_t(steps), "successful acquisition changed");
      } catch (const InjectedFailure& error) {
        caught = true;
        require(error.step == failure, "original exception was replaced");
        require(std::string(error.what()) ==
                    "original failure " + std::to_string(failure),
                "original exception message changed");
      }
      require(caught == (failure != 0), "wrong success/failure route");
      require(attempts == (failure ? failure : steps),
              "wrong acquisition route");
      require(live.empty(), "leaked owned resources");
      require(acquired == released, "resource release count mismatch");
      require(invalid_release == 0, "invalid/double release");
      require(epoch_live == 0 && epoch_created == epoch_objects &&
                  epoch_destroyed == epoch_objects,
              "epoch base failed to unwind exactly once");
      require(cache_live == 0 && cache_created == cache_objects &&
                  cache_destroyed == cache_objects,
              "native cache member failed to unwind exactly once");
      ++scenarios;
    }
  }
  std::cout << "{\"adapter\":\"" << name << "\",\"scenarios\":" << scenarios
            << ",\"pass\":true}" << std::endl;
  return scenarios;
}
void reset_scenario() {
  require(live.empty(), "unclean test start");
  fail_step = attempts = acquired = released = invalid_release =
      cleanup_status = 0;
  epoch_live = epoch_created = epoch_destroyed = 0;
  cache_live = cache_created = cache_destroyed = 0;
}
void check_finished() {
  require(live.empty(), "leaked owned resources");
  require(acquired == released && invalid_release == 0,
          "invalid/double/missing resource release");
  require(epoch_live == 0 && epoch_created == epoch_destroyed &&
              cache_live == 0 && cache_created == cache_destroyed,
          "incomplete automatic member unwind");
}
template <class Call>
void expect_failure(int failure, Call call) {
  bool caught = false;
  try {
    call();
  } catch (const InjectedFailure& error) {
    caught = true;
    require(error.step == failure &&
                std::string(error.what()) ==
                    "original failure " + std::to_string(failure),
            "original exception was replaced");
  }
  require(caught == (failure != 0), "wrong transactional failure route");
}
int exercise_reserve() {
  int scenarios = 0;
  for (bool populated : {false, true}) {
    for (int cleanup_result : {0, 91}) {
      for (int failure = 0; failure <= 3; ++failure) {
        reset_scenario();
        {
          HugeService service(256);
          if (populated) {
            service.reserve(8);
            *reinterpret_cast<char*>(service.missing_keys) = 11;
            *reinterpret_cast<char*>(service.missing_indices) = 22;
            *reinterpret_cast<char*>(service.missing_values) = 33;
          }
          auto* old_keys = service.missing_keys;
          auto* old_indices = service.missing_indices;
          auto* old_values = service.missing_values;
          size_t old_maximum = service.maximum_request;
          auto before = live;
          attempts = 0;
          fail_step = failure;
          cleanup_status = cleanup_result;
          expect_failure(failure, [&] { service.reserve(16); });
          require(attempts == (failure ? failure : 3),
                  "wrong reserve allocation route");
          if (failure) {
            require(live == before, "leaked reserve resources");
            require(service.missing_keys == old_keys &&
                        service.missing_indices == old_indices &&
                        service.missing_values == old_values &&
                        service.maximum_request == old_maximum,
                    "reserve rollback changed previous state");
            if (populated)
              require(*reinterpret_cast<char*>(old_keys) == 11 &&
                          *reinterpret_cast<char*>(old_indices) == 22 &&
                          *reinterpret_cast<char*>(old_values) == 33,
                      "reserve rollback changed previous contents");
            int prior_attempts = attempts;
            service.reserve(old_maximum);
            require(attempts == prior_attempts && live == before,
                    "reserve reuse after failure performed work");
            fail_step = 0;
            cleanup_status = 0;
            service.reserve(16);
          }
          require(service.maximum_request == 16 && live.size() == 5 &&
                      service.missing_keys && service.missing_indices &&
                      service.missing_values,
                  "reserve growth did not commit complete new state");
          if (populated)
            require(service.missing_keys != old_keys &&
                        service.missing_indices != old_indices &&
                        service.missing_values != old_values,
                    "reserve growth freed old storage before acquiring "
                    "replacements");
          auto stable = live;
          auto* keys = service.missing_keys;
          auto* indices = service.missing_indices;
          auto* values = service.missing_values;
          int prior_attempts = attempts, prior_releases = released;
          fail_step = attempts + 1;
          service.reserve(16);
          service.reserve(1);
          require(live == stable && attempts == prior_attempts &&
                      released == prior_releases &&
                      service.maximum_request == 16 &&
                      service.missing_keys == keys &&
                      service.missing_indices == indices &&
                      service.missing_values == values,
                  "successful reserve reuse performed work");
          cleanup_status = 0;
        }
        check_finished();
        ++scenarios;
      }
    }
  }
  return scenarios;
}
int exercise_audit() {
  int scenarios = 0;
  for (int cleanup_result : {0, 91}) {
    for (int failure = 0; failure <= 5; ++failure) {
      reset_scenario();
      {
        EpochCache cache(256);
        fail_step = failure;
        cleanup_status = cleanup_result;
        expect_failure(failure, [&] { cache.prepare_audit(); });
        require(attempts == (failure ? failure : 5),
                "wrong audit acquisition/mapping route");
        if (failure) {
          require(!cache.audit_keys && !cache.audit_scores &&
                      !cache.audit_count && !cache.audit_device_keys &&
                      !cache.audit_device_scores,
                  "audit failure published partial state");
          require(live.empty() && cache.alloc.owned.empty() &&
                      cache.alloc.current[Device] == 0 &&
                      cache.alloc.current[Pinned] == 0,
                  "leaked audit resources");
          fail_step = attempts = 0;
          cleanup_status = 0;
          cache.prepare_audit();
          require(attempts == 5, "audit retry skipped incomplete preparation");
        }
        require(
            cache.audit_keys && cache.audit_scores && cache.audit_count &&
                cache.audit_device_keys == cache.audit_keys &&
                cache.audit_device_scores == cache.audit_scores &&
                live.size() == 3 && cache.alloc.owned.size() == 3 &&
                cache.alloc.current[Device] == sizeof(unsigned long long) &&
                cache.alloc.current[Pinned] == 256 * (sizeof(K) + sizeof(S)),
            "audit setup did not publish complete mapped state");
        auto stable = live;
        auto* keys = cache.audit_keys;
        auto* scores = cache.audit_scores;
        auto* count = cache.audit_count;
        int prior_attempts = attempts, prior_releases = released;
        fail_step = attempts + 1;
        cache.prepare_audit();
        require(live == stable && attempts == prior_attempts &&
                    released == prior_releases && cache.audit_keys == keys &&
                    cache.audit_scores == scores &&
                    cache.audit_count == count &&
                    cache.audit_device_keys == keys &&
                    cache.audit_device_scores == scores,
                "completed audit setup repeated acquisition/mapping");
        cleanup_status = 0;
      }
      check_finished();
      ++scenarios;
    }
  }
  return scenarios;
}
int main() {
  try {
    int count = exercise<OverlapEpochCache>("hkv", 2, 1, 0);
    count += exercise<HugeService>("hugectr_serial", 2, 0, 1);
    count += exercise<OverlapHugeService>("hugectr_overlap", 4, 0, 1);
    require(count == 22, "wrong constructor scenario count");
    count += exercise_reserve();
    count += exercise_audit();
    require(count == 50, "wrong total resource scenario count");
    std::cout << "{\"pass\":true,\"scenarios\":" << count << "}" << std::endl;
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "RESOURCE_UNWIND_FAIL " << error.what() << std::endl;
    return 1;
  }
}
