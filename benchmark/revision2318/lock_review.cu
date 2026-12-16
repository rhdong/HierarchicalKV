// Lock-only diagnostics for host admission, stream release, and bounded GPU
// saturation. Completion under these schedules is not a deadlock-free proof.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "merlin/group_lock.cuh"

using Clock = std::chrono::steady_clock;
using nv::merlin::group_shared_mutex;

__global__ void bounded_work(unsigned long long ticks,
                             bool touch_shared = false) {
  extern __shared__ unsigned char scratch[];
  if (threadIdx.x == 0) {
    if (touch_shared) scratch[0] = 0;
    unsigned long long start, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    do {
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (now - start < ticks);
  }
}

struct Sample {
  double acquire_us, release_host_us, completion_us;
  float work_ms, release_span_ms;
};

int main(int argc, char** argv) {
  try {
    if (argc != 7) {
      std::cerr
          << "usage: lock_review <workers> <calls> "
             "<none|read|update|exclusive|mixed|queued_release> <work_us> "
             "<saturation_ms> <priority_flip>\n";
      return 2;
    }
    int workers = std::stoi(argv[1]), calls = std::stoi(argv[2]);
    std::string mode = argv[3];
    int work_us = std::stoi(argv[4]), saturation_ms = std::stoi(argv[5]);
    int flip = std::stoi(argv[6]);
    if (workers < 1 || workers > 128 || calls < 1 || work_us < 0 ||
        saturation_ms < 0 || saturation_ms > 2000)
      throw std::runtime_error("invalid bounded diagnostic parameters");
    if (mode != "none" && mode != "read" && mode != "update" &&
        mode != "exclusive" && mode != "mixed" && mode != "queued_release")
      throw std::runtime_error("invalid role");
    if (mode == "queued_release" && !saturation_ms)
      throw std::runtime_error("queued release needs bounded predecessor work");
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (std::string(prop.name) != "NVIDIA H100 NVL")
      throw std::runtime_error("H100 NVL required");
    int low, high;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&low, &high));
    group_shared_mutex mutex;
    std::atomic<int> ready{0};
    std::atomic<int> entered{0}, completed_calls{0};
    std::atomic<bool> go{false};
    std::vector<std::vector<Sample>> results(workers);
    std::vector<std::thread> threads;
    for (int id = 0; id < workers; ++id) {
      threads.emplace_back([&, id] {
        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking,
                                                (id + flip) % 2 ? high : low));
        nv::merlin::get_lock_stream();
        cudaEvent_t e[4];
        for (auto& event : e) CUDA_CHECK(cudaEventCreate(&event));
        results[id].reserve(calls);
        int role = mode == "mixed"                                  ? id % 3
                   : (mode == "update" || mode == "queued_release") ? 1
                   : mode == "exclusive"                            ? 2
                                                                    : 0;
        ready.fetch_add(1);
        while (!go.load()) std::this_thread::yield();
        for (int step = 0; step < calls; ++step) {
          auto start = Clock::now();
          if (mode == "queued_release") entered.fetch_add(1);
          if (mode != "none") {
            if (role == 0) mutex.lock_read();
            if (role == 1) mutex.lock_update();
            if (role == 2) mutex.lock_update_read();
          }
          auto acquired = Clock::now();
          CUDA_CHECK(cudaEventRecord(e[0], stream));
          if (work_us)
            bounded_work<<<1, 32, 0, stream>>>(
                static_cast<unsigned long long>(work_us) * 1000);
          CUDA_CHECK(cudaEventRecord(e[1], stream));
          CUDA_CHECK(cudaEventRecord(e[2], stream));
          auto release_start = Clock::now();
          if (mode != "none") {
            if (role == 0) mutex.unlock_read(stream);
            if (role == 1) mutex.unlock_update(stream);
            if (role == 2) mutex.unlock_update_read(stream);
          }
          auto release_end = Clock::now();
          CUDA_CHECK(cudaEventRecord(e[3], stream));
          CUDA_CHECK(cudaEventSynchronize(e[3]));
          auto completed = Clock::now();
          float work_ms, release_ms;
          CUDA_CHECK(cudaEventElapsedTime(&work_ms, e[0], e[1]));
          CUDA_CHECK(cudaEventElapsedTime(&release_ms, e[2], e[3]));
          auto us = [](auto a, auto b) {
            return std::chrono::duration<double, std::micro>(b - a).count();
          };
          results[id].push_back({us(start, acquired),
                                 us(release_start, release_end),
                                 us(start, completed), work_ms, release_ms});
          completed_calls.fetch_add(1);
        }
        for (auto event : e) CUDA_CHECK(cudaEventDestroy(event));
        CUDA_CHECK(cudaStreamDestroy(stream));
      });
    }
    while (ready.load() != workers) std::this_thread::yield();
    cudaStream_t background;
    CUDA_CHECK(cudaStreamCreateWithPriority(&background, cudaStreamNonBlocking,
                                            flip ? high : low));
    cudaEvent_t predecessor_done, release_done;
    CUDA_CHECK(cudaEventCreate(&predecessor_done));
    CUDA_CHECK(cudaEventCreate(&release_done));
    if (mode == "queued_release") mutex.lock_read();
    int blocks_per_sm = 0;
    if (saturation_ms) {
      int shared = prop.sharedMemPerBlockOptin;
      CUDA_CHECK(cudaFuncSetAttribute(
          bounded_work, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
      CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &blocks_per_sm, bounded_work, 32, shared));
      bounded_work<<<prop.multiProcessorCount * blocks_per_sm, 32, shared,
                     background>>>(
          static_cast<unsigned long long>(saturation_ms) * 1000000, true);
      CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaEventRecord(predecessor_done, background));
    if (mode == "queued_release") mutex.unlock_read(background);
    CUDA_CHECK(cudaEventRecord(release_done, background));
    std::thread observer;
    if (mode == "queued_release") {
      std::cerr << "phase=read_unlock_queued_behind_bounded_work; host read "
                   "counter released; new updater acquires next\n"
                << std::flush;
      observer = std::thread([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(3000));
        auto before = cudaEventQuery(predecessor_done);
        auto after = cudaEventQuery(release_done);
        std::cerr << "phase=queued_release_observation entered="
                  << entered.load() << " completed=" << completed_calls.load()
                  << " predecessor_event=" << int(before)
                  << " predecessor_status=" << cudaGetErrorName(before)
                  << " release_event=" << int(after)
                  << " release_status=" << cudaGetErrorName(after) << '\n'
                  << std::flush;
      });
    }
    auto start = Clock::now();
    go.store(true);
    for (auto& thread : threads) thread.join();
    if (observer.joinable()) observer.join();
    CUDA_CHECK(cudaStreamSynchronize(background));
    CUDA_CHECK(cudaStreamDestroy(background));
    CUDA_CHECK(cudaEventDestroy(predecessor_done));
    CUDA_CHECK(cudaEventDestroy(release_done));
    CUDA_CHECK(cudaDeviceSynchronize());
    if (mutex.read_count() != 0 || mutex.update_count() != 0)
      throw std::runtime_error("nonzero device counter at quiescence");
    double elapsed =
        std::chrono::duration<double>(Clock::now() - start).count();
    std::cout << std::setprecision(12)
              << "{\"phase\":\"lock_only_schedule_diagnostic\",\"workers\":"
              << workers << ",\"calls_per_worker\":" << calls << ",\"mode\":\""
              << mode << "\",\"work_us\":" << work_us
              << ",\"saturation_ms\":" << saturation_ms
              << ",\"priority_flip\":" << flip
              << ",\"saturation_blocks_per_sm\":" << blocks_per_sm
              << ",\"wall_s\":" << elapsed
              << ",\"independent_N\":1,\"quiescent_counters_zero\":true,"
                 "\"unconditional_progress_proven\":false,\"samples\":[";
    bool first = true;
    for (int id = 0; id < workers; ++id)
      for (const auto& s : results[id]) {
        if (!first) std::cout << ',';
        first = false;
        std::cout << '[' << id << ',' << s.acquire_us << ','
                  << s.release_host_us << ',' << s.completion_us << ','
                  << s.work_ms << ',' << s.release_span_ms << ']';
      }
    std::cout << "],\"columns\":[\"worker\",\"host_acquire_us\","
                 "\"host_release_enqueue_us\",\"call_to_device_release_us\","
                 "\"work_stream_span_ms\",\"release_stream_span_ms\"],"
                 "\"spans_include_host_submission_gaps\":true}"
              << std::endl;
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
