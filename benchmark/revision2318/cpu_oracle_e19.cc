#include <cassert>
#include <iostream>
#include <map>
#include <set>
#include <unordered_set>
#include <vector>
#include "zipf_e19_original.hpp"

// Contiguous unique segments preserve every request and per-key ordering.
// They do not promise a global order for distinct keys executed in one kernel.
std::vector<std::vector<K>> segments(const std::vector<K>& keys) {
  std::vector<std::vector<K>> out(1);
  std::set<K> seen;
  for (K k : keys) {
    if (seen.count(k)) {
      out.emplace_back();
      seen.clear();
    }
    out.back().push_back(k);
    seen.insert(k);
  }
  return out;
}

int main() {
  const std::vector<K> trace{1, 2, 1, 3, 1, 2, 4, 1, 4, 2};
  auto parts = segments(trace);
  std::vector<K> flattened;
  std::map<K, size_t> lfu, latest, ref_lfu, ref_latest;
  size_t tick = 0;
  for (auto& batch : parts) {
    assert(std::set<K>(batch.begin(), batch.end()).size() == batch.size());
    for (K k : batch) {
      flattened.push_back(k);
      lfu[k]++;
      latest[k] = ++tick;
    }
  }
  tick = 0;
  for (K k : trace) {
    ref_lfu[k]++;
    ref_latest[k] = ++tick;
  }
  assert(flattened == trace && lfu == ref_lfu && latest == ref_latest);
  assert(lfu[1] == 4 && latest[1] == 8);
  std::set<K> global_unique(trace.begin(), trace.end());
  assert(global_unique.size() !=
         trace.size());  // Negative control: loses LFU/order.
  // Exact sequential full-cache oracle, explicit caller counter, capacity=2.
  std::map<K, size_t> cache;
  tick = 0;
  for (K k : trace) {
    cache[k] = ++tick;
    if (cache.size() > 2) {
      auto victim = std::min_element(
          cache.begin(), cache.end(),
          [](auto& a, auto& b) { return a.second < b.second; });
      cache.erase(victim);
    }
  }
  assert(cache.size() == 2 && cache.count(2) && cache.count(4));
  std::cout << "{\"check\":\"ordered_segments_lfu_counter_negative_dedup\","
               "\"pass\":true,\"requests\":"
            << trace.size() << ",\"segments\":" << parts.size() << "}\n";
  // Direct original E17/E19 generator; original range, batch and alpha values.
  // Each seed is a separate generated trace, not an independent GPU run.
  constexpr size_t n = 1024 * 1024, range = 10ULL * 128 * 1024 * 1024;
  for (double alpha : {0.50, 0.75, 0.99, 1.25}) {
    ZipfianGenerator zipf(range, alpha, 42);
    std::unordered_set<K> unique;
    size_t maximum = 0;
    std::map<K, size_t> hot;
    for (size_t i = 0; i < n; i++) {
      K k = zipf.next();
      assert(k < range);
      unique.insert(k);
      if (k < 16) maximum = std::max(maximum, ++hot[k]);
    }
    std::cout << "{\"check\":\"original_zipf_batch\",\"alpha\":" << alpha
              << ",\"seed\":42,\"requests\":" << n
              << ",\"unique\":" << unique.size()
              << ",\"duplicates\":" << n - unique.size()
              << ",\"max_hot16_count\":" << maximum
              << ",\"independent_trace_N\":1}\n";
    assert(unique.size() < n);
  }
}
