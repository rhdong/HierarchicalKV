// Adapted from concurrency_benchmark.cc.cu in c7917583.
// Each process measures a single mix. Build both with and without USE_RW_LOCK.
// Use the original four batches in rotation. Repair only repeated keys within
// write calls to satisfy the unique_key contract. Do all validation after
// timing.
#include <assert.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>
#include "benchmark_util.cuh"
#include "merlin_hashtable.cuh"

using K = uint64_t;
using V = float;
using S = uint64_t;
using EvictStrategy = nv::merlin::EvictStrategy;
using TableOptions = nv::merlin::HashTableOptions;
using HKVTable =
    nv::merlin::HashTable<K, V, S, EvictStrategy::kLru, nv::merlin::Sm80>;

/* ---- experiment knobs (Exp #3e, paper §5.4) ----
 * Paper specifies dim=16, 64K keys/batch, 200 batches/thread,
 * lambda=0.75 (see s5-evaluation.tex line 282).
 */
static constexpr int BATCHES_PER_THREAD = 200;
static size_t BATCH_SIZE;
static uint64_t seed;
static constexpr size_t DIM = 16;                             // paper-spec dim
static constexpr size_t INIT_CAPACITY = 128UL * 1024 * 1024;  // 128M
static constexpr size_t HBM_GB = 16;
static constexpr float LOAD_FACTOR = 0.75f;
static constexpr float EPSILON = 0.001f;

/* ---- operation types ---- */
enum OpType { OP_FIND = 0, OP_ASSIGN = 1, OP_INSERT = 2 };

struct WorkloadMix {
  const char* name;
  int find_threads;
  int assign_threads;
  int insert_threads;
};

/* ---- per-thread result ---- */
struct ThreadResult {
  OpType op;
  size_t total_keys;
  double elapsed_s;
  size_t repairs = 0;
  uint64_t fingerprint = 14695981039346656037ULL;
  double samples[BATCHES_PER_THREAD]{};
  unsigned long long checked = 0, hits = 0;
};

/* ---- barrier for synchronized start ---- */
struct Barrier {
  std::mutex mtx;
  std::condition_variable cv;
  int count;
  int target;
  bool released;

  explicit Barrier(int n) : count(0), target(n), released(false) {}

  void arrive_and_wait() {
    std::unique_lock<std::mutex> lk(mtx);
    count++;
    if (count >= target) {
      released = true;
      cv.notify_all();
    } else {
      cv.wait(lk, [this] { return released; });
    }
  }
};

// Encode key and writer into every value without adding work to measured calls.
__device__ float component(K key, unsigned writer, int d) {
  return d == 0   ? float(key & 65535)
         : d == 1 ? float(key >> 16)
         : d == 2 ? float(writer)
                  : float((key & 65535) + writer * 256 + d);
}
__global__ void populate_values(size_t n, const K* keys, V* values,
                                unsigned writer) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    for (int j = 0; j < DIM; ++j)
      values[i * DIM + j] = component(keys[i], writer, j);
}
__global__ void check_values(size_t n, const K* keys, const V* values,
                             const bool* found, const V* reference,
                             unsigned long long* counts) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  bool active = i < n && found[i];
  bool bad = i < n && !active && reference;
  if (active) {
    const V* v = values + i * DIM;
    unsigned w = __float2uint_rz(v[2]);
    if (w > 80) bad = true;
    for (int j = 0; j < DIM; ++j)
      if (v[j] != component(keys[i], w, j) ||
          (reference && v[j] != reference[i * DIM + j]))
        bad = true;
  }
  int h = __popc(__ballot_sync(0xffffffffu, active));
  if ((threadIdx.x & 31) == 0 && h) atomicAdd(counts, (unsigned long long)h);
  if (bad) atomicAdd(counts + 1, 1ULL);
}
void audit_final(HKVTable& table) {
  K* keys;
  V *reference, *returned;
  bool* found;
  unsigned long long* counts;
  CUDA_CHECK(cudaMalloc(&keys, INIT_CAPACITY * sizeof(K)));
  CUDA_CHECK(cudaMalloc(&reference, INIT_CAPACITY * DIM * sizeof(V)));
  CUDA_CHECK(cudaMalloc(&returned, INIT_CAPACITY * DIM * sizeof(V)));
  CUDA_CHECK(cudaMalloc(&found, INIT_CAPACITY));
  CUDA_CHECK(cudaMalloc(&counts, 2 * sizeof(*counts)));
  CUDA_CHECK(cudaMemset(counts, 0, 2 * sizeof(*counts)));
  size_t n = table.export_batch(INIT_CAPACITY, 0, keys, reference, nullptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  if (n != table.size(0) || n < INIT_CAPACITY * 0.74)
    throw std::runtime_error("resident count mismatch");
  constexpr size_t chunk = 1 << 20;
  for (size_t i = 0; i < n; i += chunk) {
    size_t m = std::min(chunk, n - i);
    table.find(m, keys + i, returned + i * DIM, found + i, nullptr, 0);
    check_values<<<(m + 255) / 256, 256>>>(m, keys + i, returned + i * DIM,
                                           found + i, reference + i * DIM,
                                           counts);
  }
  unsigned long long host[2];
  CUDA_CHECK(cudaMemcpy(host, counts, sizeof(host), cudaMemcpyDeviceToHost));
  if (host[0] != n || host[1])
    throw std::runtime_error("quiescent audit failed");
  printf("STATE,%zu,%llu,%llu\n", n, host[0], host[1]);
  CUDA_CHECK(cudaFree(keys));
  CUDA_CHECK(cudaFree(reference));
  CUDA_CHECK(cudaFree(returned));
  CUDA_CHECK(cudaFree(found));
  CUDA_CHECK(cudaFree(counts));
}
/* ---- populate table to target load factor ---- */
void populate_table(std::shared_ptr<HKVTable>& table, cudaStream_t stream) {
  const size_t pop_batch = 1024 * 1024;
  K* h_keys;
  S* h_scores;

  CUDA_CHECK(cudaMallocHost(&h_keys, pop_batch * sizeof(K)));
  CUDA_CHECK(cudaMallocHost(&h_scores, pop_batch * sizeof(S)));

  K* d_keys;
  V* d_vectors;
  CUDA_CHECK(cudaMalloc(&d_keys, pop_batch * sizeof(K)));
  CUDA_CHECK(cudaMalloc(&d_vectors, pop_batch * sizeof(V) * DIM));
  CUDA_CHECK(cudaMemset(d_vectors, 1, pop_batch * sizeof(V) * DIM));

  uint64_t target = static_cast<uint64_t>(INIT_CAPACITY * LOAD_FACTOR);
  uint64_t inserted = 0;
  K start = 0;
  int epoch = 0;

  while (inserted < target) {
    uint64_t batch = std::min(pop_batch, target - inserted);
    benchmark::create_continuous_keys<K, S>(h_keys, h_scores, batch, start);
    CUDA_CHECK(
        cudaMemcpy(d_keys, h_keys, batch * sizeof(K), cudaMemcpyHostToDevice));
    table->set_global_epoch(epoch++);
    populate_values<<<(batch + 255) / 256, 256, 0, stream>>>(batch, d_keys,
                                                             d_vectors, 0);
    table->insert_or_assign(batch, d_keys, d_vectors, nullptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    start += batch;
    inserted += batch;
  }

  /* fine-tune load factor */
  float real_lf = table->load_factor(stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  while (LOAD_FACTOR - real_lf > EPSILON) {
    int64_t append =
        static_cast<int64_t>((LOAD_FACTOR - real_lf) * INIT_CAPACITY);
    if (append <= 0) break;
    append = std::min(static_cast<int64_t>(pop_batch), append);
    benchmark::create_continuous_keys<K, S>(h_keys, h_scores, append, start);
    CUDA_CHECK(
        cudaMemcpy(d_keys, h_keys, append * sizeof(K), cudaMemcpyHostToDevice));
    populate_values<<<(append + 255) / 256, 256, 0, stream>>>(append, d_keys,
                                                              d_vectors, 0);
    table->insert_or_assign(append, d_keys, d_vectors, nullptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    start += append;
    real_lf = table->load_factor(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  fprintf(stderr, "  Populated: size=%zu, load_factor=%.4f\n",
          table->size(stream), real_lf);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  CUDA_CHECK(cudaFreeHost(h_keys));
  CUDA_CHECK(cudaFreeHost(h_scores));
  CUDA_CHECK(cudaFree(d_keys));
  CUDA_CHECK(cudaFree(d_vectors));
}

/* ---- worker thread function ----
 *
 * Design: Each thread pre-allocates a small pool of GPU buffers
 * (BUFFER_POOL_SIZE slots) and pre-copies random keys into them.
 * During the timed region, threads rotate through the pool via
 * modular indexing. Since keys are random, reuse across pool slots
 * is fine for throughput measurement — this avoids OOM when
 * batches * batch_size * dim is large.
 */
static constexpr int BUFFER_POOL_SIZE = 4;

void worker_thread(HKVTable* table, OpType op, int batches, size_t batch_size,
                   size_t dim, uint64_t key_range, uint64_t insert_start,
                   int thread_id, Barrier* barrier, Barrier* finished,
                   ThreadResult* result) {
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));

  /* Allocate a small pool of device buffers */
  const int pool = std::min(BUFFER_POOL_SIZE, batches);
  std::vector<K*> d_keys_vec(pool);
  std::vector<V*> d_vectors_vec(pool);
  std::vector<bool*> d_found_vec(pool);

  for (int b = 0; b < pool; b++) {
    CUDA_CHECK(cudaMalloc(&d_keys_vec[b], batch_size * sizeof(K)));
    CUDA_CHECK(cudaMalloc(&d_vectors_vec[b], batch_size * sizeof(V) * dim));
    CUDA_CHECK(cudaMemset(d_vectors_vec[b], 1, batch_size * sizeof(V) * dim));
    if (op == OP_FIND) {
      CUDA_CHECK(cudaMalloc(&d_found_vec[b], batch_size * sizeof(bool)));
    }
  }

  /* Pre-generate and upload keys for pool slots */
  K* h_keys;
  CUDA_CHECK(cudaMallocHost(&h_keys, batch_size * sizeof(K)));
  std::mt19937_64 rng(seed + thread_id), repair(0xDEADBEEF + seed + thread_id);
  std::vector<uint64_t> seen((key_range + 63) / 64);
  std::uniform_int_distribution<K> exist_dist(0, key_range - 1);
  K insert_key_base =
      insert_start + static_cast<K>(thread_id) * batches * batch_size;

  for (int b = 0; b < pool; b++) {
    switch (op) {
      case OP_FIND:
      case OP_ASSIGN: {
        for (size_t i = 0; i < batch_size; i++) {
          h_keys[i] = exist_dist(rng);
        }
        break;
      }
      case OP_INSERT: {
        for (size_t i = 0; i < batch_size / 2; i++) {
          h_keys[i] = exist_dist(rng);
        }
        for (size_t i = batch_size / 2; i < batch_size; i++) {
          h_keys[i] = insert_key_base++;
        }
        break;
      }
    }
    if (op != OP_FIND) {
      std::fill(seen.begin(), seen.end(), 0);
      size_t m = op == OP_INSERT ? batch_size / 2 : batch_size;
      for (size_t i = 0; i < m; ++i) {
        auto& k = h_keys[i];
        while (seen[k >> 6] & (1ULL << (k & 63))) {
          k = exist_dist(repair);
          ++result->repairs;
        }
        seen[k >> 6] |= 1ULL << (k & 63);
      }
    }
    for (size_t i = 0; i < batch_size; ++i)
      result->fingerprint =
          (result->fingerprint ^ h_keys[i]) * 1099511628211ULL;
    CUDA_CHECK(cudaMemcpy(d_keys_vec[b], h_keys, batch_size * sizeof(K),
                          cudaMemcpyHostToDevice));
  }
  if (op != OP_FIND)
    for (int b = 0; b < pool; ++b)
      populate_values<<<(batch_size + 255) / 256, 256, 0, stream>>>(
          batch_size, d_keys_vec[b], d_vectors_vec[b],
          1 + thread_id * pool + b);
  CUDA_CHECK(cudaFreeHost(h_keys));
  CUDA_CHECK(cudaDeviceSynchronize());

  /* Wait for all threads to be ready */
  barrier->arrive_and_wait();

  auto t_start = std::chrono::high_resolution_clock::now();

  size_t total_keys = 0;
  for (int b = 0; b < batches; b++) {
    int slot = b % pool;
    auto begin = std::chrono::steady_clock::now();
    switch (op) {
      case OP_FIND: {
        table->find(batch_size, d_keys_vec[slot], d_vectors_vec[slot],
                    d_found_vec[slot], nullptr, stream);
        break;
      }
      case OP_ASSIGN: {
        table->assign(batch_size, d_keys_vec[slot], d_vectors_vec[slot],
                      nullptr, stream);
        break;
      }
      case OP_INSERT: {
        table->insert_or_assign(batch_size, d_keys_vec[slot],
                                d_vectors_vec[slot], nullptr, stream);
        break;
      }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    result->samples[b] = std::chrono::duration<double, std::micro>(
                             std::chrono::steady_clock::now() - begin)
                             .count();
    total_keys += batch_size;
  }

  auto t_end = std::chrono::high_resolution_clock::now();
  double elapsed = std::chrono::duration<double>(t_end - t_start).count();

  result->op = op;
  result->total_keys = total_keys;
  result->elapsed_s = elapsed;

  finished->arrive_and_wait();
  if (op == OP_FIND) {
    unsigned long long *counts, host[2];
    CUDA_CHECK(cudaMalloc(&counts, sizeof(host)));
    CUDA_CHECK(cudaMemsetAsync(counts, 0, sizeof(host), stream));
    for (int b = 0; b < pool; ++b) {
      check_values<<<(batch_size + 255) / 256, 256, 0, stream>>>(
          batch_size, d_keys_vec[b], d_vectors_vec[b], d_found_vec[b], nullptr,
          counts);
      result->checked += batch_size;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(host, counts, sizeof(host), cudaMemcpyDeviceToHost));
    if (host[1] || !host[0]) throw std::runtime_error("invalid read buffer");
    result->hits = host[0];
    CUDA_CHECK(cudaFree(counts));
  }
  /* Cleanup */
  for (int b = 0; b < pool; b++) {
    CUDA_CHECK(cudaFree(d_keys_vec[b]));
    CUDA_CHECK(cudaFree(d_vectors_vec[b]));
    if (op == OP_FIND) {
      CUDA_CHECK(cudaFree(d_found_vec[b]));
    }
  }
  CUDA_CHECK(cudaStreamDestroy(stream));
}

/* ---- run one workload mix ---- */
void run_workload(const char* mode_name, const WorkloadMix& mix) {
  fprintf(stderr, "\n=== Workload: %s (%s) ===\n", mix.name, mode_name);
  fprintf(stderr, "  Threads: %d find, %d assign, %d insert\n",
          mix.find_threads, mix.assign_threads, mix.insert_threads);

  int total_threads =
      mix.find_threads + mix.assign_threads + mix.insert_threads;

  /* Create and populate table */
  TableOptions options;
  options.init_capacity = INIT_CAPACITY;
  options.max_capacity = INIT_CAPACITY;
  options.dim = DIM;
  options.max_hbm_for_vectors = nv::merlin::GB(HBM_GB);
  options.api_lock = true; /* CRITICAL: enable API-level locking */

  auto table = std::make_shared<HKVTable>();
  table->init(options);

  cudaStream_t init_stream;
  CUDA_CHECK(cudaStreamCreate(&init_stream));
  populate_table(table, init_stream);

  uint64_t key_range = static_cast<uint64_t>(INIT_CAPACITY * LOAD_FACTOR);
  uint64_t insert_start = key_range + 1;

  /* Warmup: trigger kernel selection */
  {
    K* d_keys_w;
    V* d_vectors_w;
    bool* d_found_w;
    size_t warmup_n = 1;
    CUDA_CHECK(cudaMalloc(&d_keys_w, warmup_n * sizeof(K)));
    CUDA_CHECK(cudaMalloc(&d_vectors_w, warmup_n * sizeof(V) * DIM));
    CUDA_CHECK(cudaMalloc(&d_found_w, warmup_n * sizeof(bool)));
    CUDA_CHECK(cudaMemset(d_keys_w, 0, warmup_n * sizeof(K)));
    CUDA_CHECK(cudaMemset(d_vectors_w, 0, warmup_n * sizeof(V) * DIM));

    populate_values<<<1, 1, 0, init_stream>>>(1, d_keys_w, d_vectors_w, 0);
    for (int i = 0; i < 5; i++) {
      table->find(warmup_n, d_keys_w, d_vectors_w, d_found_w, nullptr,
                  init_stream);
      CUDA_CHECK(cudaStreamSynchronize(init_stream));
      table->assign(warmup_n, d_keys_w, d_vectors_w, nullptr, init_stream);
      CUDA_CHECK(cudaStreamSynchronize(init_stream));
      table->insert_or_assign(warmup_n, d_keys_w, d_vectors_w, nullptr,
                              init_stream);
      CUDA_CHECK(cudaStreamSynchronize(init_stream));
    }
    CUDA_CHECK(cudaFree(d_keys_w));
    CUDA_CHECK(cudaFree(d_vectors_w));
    CUDA_CHECK(cudaFree(d_found_w));
  }
  CUDA_CHECK(cudaStreamDestroy(init_stream));

  /* Prepare threads */
  std::vector<std::thread> threads;
  std::vector<ThreadResult> results(total_threads);
  Barrier barrier(total_threads), finished(total_threads);

  int tid = 0;
  for (int i = 0; i < mix.find_threads; i++, tid++) {
    threads.emplace_back(worker_thread, table.get(), OP_FIND,
                         BATCHES_PER_THREAD, BATCH_SIZE, DIM, key_range,
                         insert_start, tid, &barrier, &finished, &results[tid]);
  }
  for (int i = 0; i < mix.assign_threads; i++, tid++) {
    threads.emplace_back(worker_thread, table.get(), OP_ASSIGN,
                         BATCHES_PER_THREAD, BATCH_SIZE, DIM, key_range,
                         insert_start, tid, &barrier, &finished, &results[tid]);
  }
  for (int i = 0; i < mix.insert_threads; i++, tid++) {
    threads.emplace_back(worker_thread, table.get(), OP_INSERT,
                         BATCHES_PER_THREAD, BATCH_SIZE, DIM, key_range,
                         insert_start, tid, &barrier, &finished, &results[tid]);
  }

  /* Wall clock from main thread perspective */
  auto wall_start = std::chrono::high_resolution_clock::now();

  for (auto& t : threads) {
    t.join();
  }

  auto wall_end = std::chrono::high_resolution_clock::now();
  double wall_time =
      std::chrono::duration<double>(wall_end - wall_start).count();

  /* Compute aggregate results */
  size_t total_ops = 0;
  size_t find_ops = 0, assign_ops = 0, insert_ops = 0;

  for (int i = 0; i < total_threads; i++) {
    total_ops += results[i].total_keys;
    switch (results[i].op) {
      case OP_FIND:
        find_ops += results[i].total_keys;
        break;
      case OP_ASSIGN:
        assign_ops += results[i].total_keys;
        break;
      case OP_INSERT:
        insert_ops += results[i].total_keys;
        break;
    }
  }

  double max_thread_time = 0;
  for (int i = 0; i < total_threads; i++) {
    max_thread_time = std::max(max_thread_time, results[i].elapsed_s);
  }

  double agg_throughput = total_ops / max_thread_time / 1e9;
  double find_tput = (find_ops > 0) ? find_ops / max_thread_time / 1e9 : 0.0;
  double assign_tput =
      (assign_ops > 0) ? assign_ops / max_thread_time / 1e9 : 0.0;
  double insert_tput =
      (insert_ops > 0) ? insert_ops / max_thread_time / 1e9 : 0.0;

  fprintf(stderr,
          "  Wall time: %.3f s, Total ops: %zu, Throughput: %.4f B-KV/s\n",
          max_thread_time, total_ops, agg_throughput);
  fprintf(stderr, "  Per-role: find=%.4f, assign=%.4f, insert=%.4f B-KV/s\n",
          find_tput, assign_tput, insert_tput);

  audit_final(*table);
  for (size_t i = 0; i < results.size(); ++i) {
    auto& r = results[i];
    printf("WORKER,%zu,%d,%.9f,%zu,%llu,%llu,%llu", i, int(r.op), r.elapsed_s,
           r.repairs, (unsigned long long)r.fingerprint, r.checked, r.hits);
    for (double x : r.samples) printf(",%.6f", x);
    puts("");
  }
  /* CSV output to stdout */
  printf("%s,%s,%d,%zu,%.6f,%.6f,%zu,%.6f,%zu,%.6f,%zu,%.6f\n", mode_name,
         mix.name, total_threads, total_ops, max_thread_time, agg_throughput,
         find_ops, find_tput, assign_ops, assign_tput, insert_ops, insert_tput);
  fflush(stdout);
}

int main(int argc, char** argv) {
  if (argc != 5) return 2;
  BATCH_SIZE = std::stoull(argv[1]);
  int n = std::stoi(argv[2]);
  std::string mix = argv[3];
  seed = std::stoull(argv[4]);
  if (BATCH_SIZE != 65536 && BATCH_SIZE != 1048576) return 2;
  WorkloadMix m{mix.c_str(), 0, 0, 0};
  if (mix == "only" && (n == 1 || n == 10))
    m.assign_threads = n;
  else if ((n == 10 || n == 20) &&
           (mix == "read" || mix == "update" || mix == "insert")) {
    m.find_threads = (mix == "read" ? 8 : 4) * (n / 10);
    m.insert_threads = (mix == "insert" ? 4 : 1) * (n / 10);
    m.assign_threads = n - m.find_threads - m.insert_threads;
  } else
    return 2;
  CUDA_CHECK(cudaSetDevice(0));
#ifdef USE_RW_LOCK
  run_workload("rw", m);
#else
  run_workload("triple", m);
#endif
}
