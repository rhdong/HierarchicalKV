// Mixed find, assign and insert_or_assign on the same table.
// Pass batch size, worker count, dominant role and batches per worker.
// A read checks returned hit values outside the per-call latency timer.

#include <assert.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <shared_mutex>
#include <stdexcept>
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

__global__ void payload(const K* keys, V* values, size_t n, size_t dim,
                        int generation) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    K k = keys[i];
    values[i * dim] = float(k & 65535);
    values[i * dim + 1] = float(k >> 16);
    values[i * dim + 2] = float(generation);
    for (size_t j = 3; j < dim; j++)
      values[i * dim + j] =
          float(k & 65535) + float(j) + float(generation * 256);
  }
}
/* ---- experiment knobs (Exp #3e, paper §5.4) ----
 * Paper specifies dim=16, 64K keys/batch, 200 batches/thread,
 * lambda=0.75 (see s5-evaluation.tex line 282).
 */
static int BATCHES_PER_THREAD = 1024;
static bool USE_RW = false;
static uint64_t RUN_SEED = 42;
static std::shared_mutex role_mutex;
static size_t BATCH_SIZE = 64UL * 1024;     // 64K keys per batch
static constexpr size_t DIM = 16;           // paper-spec dim
static size_t INIT_CAPACITY = 1024 * 1024;  // 1 Mi slots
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
  std::vector<double> batch_us;
  size_t hits = 0, checked = 0, errors = 0;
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
    payload<<<(batch + 255) / 256, 256, 0, stream>>>(d_keys, d_vectors, batch,
                                                     DIM, 0);
    table->set_global_epoch(epoch++);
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
    payload<<<(append + 255) / 256, 256, 0, stream>>>(d_keys, d_vectors, append,
                                                      DIM, 0);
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

  std::vector<std::vector<K>> host_keys(pool, std::vector<K>(batch_size));
  /* Pre-generate and upload keys for pool slots; unique within each call. */
  K* h_keys;
  CUDA_CHECK(cudaMallocHost(&h_keys, batch_size * sizeof(K)));
  std::mt19937_64 rng(42 + thread_id);
  std::uniform_int_distribution<K> exist_dist(0, key_range - 1);
  K insert_key_base = insert_start + static_cast<K>(thread_id) *
                                         (batches + BUFFER_POOL_SIZE) *
                                         batch_size;

  for (int b = 0; b < pool; b++) {
    switch (op) {
      case OP_FIND:
      case OP_ASSIGN: {
        for (size_t i = 0; i < batch_size; i++) {
          h_keys[i] = (RUN_SEED * 104729 + static_cast<K>(thread_id) * 65537 +
                       b * batch_size + i) %
                      key_range;
        }
        break;
      }
      case OP_INSERT: {
        for (size_t i = 0; i < batch_size / 2; i++) {
          h_keys[i] = (RUN_SEED * 104729 + static_cast<K>(thread_id) * 65537 +
                       b * batch_size + i) %
                      key_range;
        }
        for (size_t i = batch_size / 2; i < batch_size; i++) {
          h_keys[i] = insert_key_base++;
        }
        break;
      }
    }
    std::copy(h_keys, h_keys + batch_size, host_keys[b].begin());
    CUDA_CHECK(cudaMemcpy(d_keys_vec[b], h_keys, batch_size * sizeof(K),
                          cudaMemcpyHostToDevice));
  }
  CUDA_CHECK(cudaFreeHost(h_keys));
  CUDA_CHECK(cudaDeviceSynchronize());

  unsigned char* read_found = nullptr;
  V* read_values = nullptr;
  if (op == OP_FIND) {
    CUDA_CHECK(cudaMallocHost(&read_found, batch_size));
    CUDA_CHECK(cudaMallocHost(&read_values, batch_size * dim * sizeof(V)));
  }
  /* Every allocation finishes before the measured workers are released. */
  barrier->arrive_and_wait();
  auto t_start = std::chrono::high_resolution_clock::now();

  size_t total_keys = 0;
  for (int b = 0; b < batches; b++) {
    int slot = b % pool;
    if (op == OP_INSERT) {
      auto& ks = host_keys[slot];
      for (size_t i = 0; i < batch_size; i++) ks[i] = insert_key_base++;
      CUDA_CHECK(cudaMemcpyAsync(d_keys_vec[slot], ks.data(),
                                 batch_size * sizeof(K), cudaMemcpyHostToDevice,
                                 stream));
    }
    if (op != OP_FIND)
      payload<<<(batch_size + 255) / 256, 256, 0, stream>>>(
          d_keys_vec[slot], d_vectors_vec[slot], batch_size, dim,
          1 + thread_id * batches + b);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto call_start = std::chrono::steady_clock::now();
    std::shared_lock<std::shared_mutex> read_lock(role_mutex, std::defer_lock);
    std::unique_lock<std::shared_mutex> write_lock(role_mutex, std::defer_lock);
    if (USE_RW) {
      if (op == OP_FIND)
        read_lock.lock();
      else
        write_lock.lock();
    }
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
    if (read_lock.owns_lock()) read_lock.unlock();
    if (write_lock.owns_lock()) write_lock.unlock();
    auto call_end = std::chrono::steady_clock::now();
    result->batch_us.push_back(
        std::chrono::duration<double, std::micro>(call_end - call_start)
            .count());
    if (op == OP_FIND) {
      CUDA_CHECK(cudaMemcpyAsync(read_found, d_found_vec[slot], batch_size,
                                 cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(read_values, d_vectors_vec[slot],
                                 batch_size * dim * sizeof(V),
                                 cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      for (size_t i = 0; i < batch_size; i++) {
        result->checked++;
        result->hits += read_found[i];
        if (!read_found[i]) continue;
        K k = host_keys[slot][i];
        V g = read_values[i * dim + 2];
        if (read_values[i * dim] != V(k & 65535) ||
            read_values[i * dim + 1] != V(k >> 16) || g < 0 ||
            g != std::floor(g))
          result->errors++;
        for (size_t j = 3; j < dim; j++)
          if (read_values[i * dim + j] != V(k & 65535) + V(j) + g * 256)
            result->errors++;
      }
    }
    total_keys += batch_size;
    if ((b + 1) % 256 == 0)
      fprintf(stderr, "progress op=%d tid=%d completed_batches=%d\n", int(op),
              thread_id, b + 1);
  }

  auto t_end = std::chrono::high_resolution_clock::now();
  double elapsed = std::chrono::duration<double>(t_end - t_start).count();

  result->op = op;
  result->total_keys = total_keys;
  result->elapsed_s = elapsed;
  // cudaFree can synchronize across streams; no worker may free while another
  // worker still records call latencies. All full-output checks remain enabled.
  finished->arrive_and_wait();
  if (read_found) CUDA_CHECK(cudaFreeHost(read_found));
  if (read_values) CUDA_CHECK(cudaFreeHost(read_values));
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
  options.max_hbm_for_vectors = INIT_CAPACITY * DIM * sizeof(V);
  options.api_lock =
      !USE_RW;  // R/W arm serializes mutations through stream completion.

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

    for (int i = 0; i < 5; i++) {
      table->find(warmup_n, d_keys_w, d_vectors_w, d_found_w, nullptr,
                  init_stream);
      CUDA_CHECK(cudaStreamSynchronize(init_stream));
      payload<<<1, 256, 0, init_stream>>>(d_keys_w, d_vectors_w, warmup_n, DIM,
                                          0);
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
  Barrier barrier(total_threads);
  Barrier finished(total_threads);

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

  // At quiescence, every exported resident must be findable with the same full
  // vector. Eviction prevents this from proving retention of every old insert.
  K* qk;
  V* qv;
  S* qs;
  bool* qf;
  CUDA_CHECK(cudaMalloc(&qk, INIT_CAPACITY * sizeof(K)));
  CUDA_CHECK(cudaMalloc(&qv, INIT_CAPACITY * DIM * sizeof(V)));
  CUDA_CHECK(cudaMalloc(&qs, INIT_CAPACITY * sizeof(S)));
  CUDA_CHECK(cudaMalloc(&qf, INIT_CAPACITY));
  size_t resident = table->export_batch(INIT_CAPACITY, 0, qk, qv, qs, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<K> resident_keys(resident);
  std::vector<V> snapshot(resident * DIM), returned(resident * DIM);
  std::vector<unsigned char> found(resident);
  CUDA_CHECK(cudaMemcpy(resident_keys.data(), qk, resident * sizeof(K),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(snapshot.data(), qv, snapshot.size() * sizeof(V),
                        cudaMemcpyDeviceToHost));
  std::unordered_set<K> unique(resident_keys.begin(), resident_keys.end());
  if (unique.size() != resident || resident != table->size(0))
    throw std::runtime_error("quiescent membership/count mismatch");
  table->find(resident, qk, qv, qf, nullptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(returned.data(), qv, returned.size() * sizeof(V),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(found.data(), qf, resident, cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < resident; ++i) {
    if (!found[i]) throw std::runtime_error("quiescent resident lost");
    V g = snapshot[i * DIM + 2];
    if (g < 0 || g != std::floor(g) ||
        snapshot[i * DIM] != V(resident_keys[i] & 65535) ||
        snapshot[i * DIM + 1] != V(resident_keys[i] >> 16))
      throw std::runtime_error("quiescent invalid identity");
    for (size_t j = 0; j < DIM; ++j)
      if (snapshot[i * DIM + j] != returned[i * DIM + j] ||
          (j >= 3 && snapshot[i * DIM + j] !=
                         V(resident_keys[i] & 65535) + V(j) + g * 256))
        throw std::runtime_error("quiescent torn or inconsistent vector");
  }
  CUDA_CHECK(cudaFree(qk));
  CUDA_CHECK(cudaFree(qv));
  CUDA_CHECK(cudaFree(qs));
  CUDA_CHECK(cudaFree(qf));
  fprintf(
      stderr,
      "QUIESCENT resident=%zu complete_vectors=PASS; every worker completed\n",
      resident);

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

  std::vector<double> read_latencies;
  size_t checked = 0, hits = 0, errors = 0;
  for (auto& r : results) {
    if (r.op == OP_FIND)
      read_latencies.insert(read_latencies.end(), r.batch_us.begin(),
                            r.batch_us.end());
    checked += r.checked;
    hits += r.hits;
    errors += r.errors;
  }
  std::sort(read_latencies.begin(), read_latencies.end());
  auto quantile = [&](double q) {
    return read_latencies.empty()
               ? std::nan("")
               : read_latencies[std::min(
                     read_latencies.size() - 1,
                     size_t(std::ceil(q * read_latencies.size())) - 1)];
  };
  printf(
      "AE2,%s,%s,batch=%zu,threads=%d,read_p50_us=%.3f,read_p95_us=%.3f,read_"
      "p99_us=%.3f,read_"
      "batches=%zu,checked_full_return=%zu,hits_full_return=%zu,errors=%zu,"
      "capacity=%zu,occupancy=%zu,independent_N=1\n",
      mode_name, mix.name, BATCH_SIZE, total_threads, quantile(.5),
      quantile(.95), quantile(.99), read_latencies.size(), checked, hits,
      errors, INIT_CAPACITY, table->size(0));
  fflush(stdout);
  if (errors) throw std::runtime_error("read values mismatch");
  // Preserve individual observations and worker grouping for quantile audits.
  // This output is after both the service timer and the quiescent audit.
  for (size_t tid = 0; tid < results.size(); ++tid) {
    const auto& r = results[tid];
    printf("LATENCY_US,tid=%zu,role=%d,worker_s=%.9f,samples=", tid, int(r.op),
           r.elapsed_s);
    for (size_t i = 0; i < r.batch_us.size(); ++i)
      printf("%s%.6f", i ? ";" : "", r.batch_us[i]);
    printf("\n");
  }
  /* CSV output to stdout */
  printf("%s,%s,%d,%zu,%.6f,%.6f,%zu,%.6f,%zu,%.6f,%zu,%.6f\n", mode_name,
         mix.name, total_threads, total_ops, max_thread_time, agg_throughput,
         find_ops, find_tput, assign_ops, assign_tput, insert_ops, insert_tput);
  fflush(stdout);
}

int main(int argc, char** argv) {
  if (argc != 7) {
    std::cerr << "usage: ae2 <batch> <threads> "
                 "<read|update|insert|paper_read|paper_update|paper_insert|"
                 "read_only|update_only|insert_only> "
                 "<batches> <triple|rw> <seed>\n";
    return 1;
  }
  USE_RW = std::string(argv[5]) == "rw";
  if (!USE_RW && std::string(argv[5]) != "triple") return 5;
  RUN_SEED = std::stoull(argv[6]);
  BATCH_SIZE = std::stoull(argv[1]);
  int n = std::stoi(argv[2]);
  std::string mix = argv[3];
  BATCHES_PER_THREAD = std::stoi(argv[4]);
  if (n < 1 || BATCH_SIZE == 0 || BATCH_SIZE > 1024 * 1024 ||
      BATCHES_PER_THREAD < 4)
    return 2;
  // Keep the historical grid unchanged. Large batches need a larger table so
  // each resident-key call still contains distinct keys at the same load.
  INIT_CAPACITY = std::max(INIT_CAPACITY, BATCH_SIZE * 4);
  cudaDeviceProp props;
  CUDA_CHECK(cudaGetDeviceProperties(&props, 0));
  if (std::string(props.name) != "NVIDIA H100 NVL") return 3;
  int unit = n / 4;
  WorkloadMix m{argv[3], unit, unit, unit};
  if (mix == "read_only" || mix == "update_only" || mix == "insert_only") {
    m.find_threads = mix == "read_only" ? n : 0;
    m.assign_threads = mix == "update_only" ? n : 0;
    m.insert_threads = mix == "insert_only" ? n : 0;
  } else if (mix == "paper_read" || mix == "paper_update" ||
             mix == "paper_insert") {
    if (n % 10 != 0) return 2;
    int scale = n / 10;
    m.find_threads = (mix == "paper_read" ? 8 : 4) * scale;
    m.assign_threads = (mix == "paper_update" ? 5
                        : mix == "paper_read" ? 1
                                              : 2) *
                       scale;
    m.insert_threads = (mix == "paper_insert" ? 4 : 1) * scale;
  } else if (n < 4 || n % 4 != 0) {
    return 2;
  } else if (mix == "read")
    m.find_threads = 2 * unit;
  else if (mix == "update")
    m.assign_threads = 2 * unit;
  else if (mix == "insert")
    m.insert_threads = 2 * unit;
  else
    return 4;
  std::cerr << "AE2 formal driver; role locking as recorded; no epoch mutation "
               "during workers; "
               "unique per-call keys; read p99 includes API lock+kernel+sync. "
               "All read returns checked outside per-call timing; key and "
               "coherent generation encoded across vector. Insertion keys are "
               "fresh each batch. Hard process timeout external.\n";
  std::cerr
      << "lock=" << (USE_RW ? "rw" : "triple") << " seed=" << RUN_SEED
      << " fixed role ratio; same per-worker work; quiescent audit enabled\n";
  std::cerr
      << "validation=caller-stream pinned async; cleanup after all worker "
         "timers; not pooled with earlier default-stream validation\n";
  run_workload(USE_RW ? "rw" : "triple_group", m);
  CUDA_CHECK(cudaDeviceSynchronize());
  return 0;
}
