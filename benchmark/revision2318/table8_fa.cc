// Fully associative last-write reference for Table 8.
// Scan the frozen insertion stream backwards. The first C distinct keys
// encountered are precisely the C most recently written keys.
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#include "zipf_e19_original.hpp"

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const double alpha = std::stod(argv[1]);
  if (alpha != 0.50 && alpha != 0.75 && alpha != 0.99 && alpha != 1.25)
    return 2;
  constexpr size_t capacity = size_t(128) << 20, batch = 1UL << 20,
                   universe = 10 * capacity;
  std::vector<uint32_t> writes(5 * capacity);
  std::vector<uint64_t> bitmap(universe / 64);
  ZipfianGenerator stream(universe, alpha, 42), query(universe, alpha, 12345);
  uint64_t digest = 0, qhash = 0;
  for (auto& key : writes) {
    key = stream.next();
    digest = digest * 1099511628211ULL + key;
  }
  size_t unique = 0;
  auto put = [&](size_t key) {
    uint64_t mask = 1ULL << (key & 63);
    auto& word = bitmap[key >> 6];
    unique += !(word & mask);
    word |= mask;
  };
  for (auto it = writes.rbegin(); it != writes.rend() && unique < capacity;
       ++it)
    put(*it);
  size_t from_prefill = capacity - unique;
  for (size_t i = capacity; i && unique < capacity;) put(--i);
  if (unique != capacity) throw std::runtime_error("incomplete reference");
  size_t hits = 0;
  for (int r = 0; r < 5; r++) {
    size_t h = 0;
    for (size_t j = 0; j < batch; j++) {
      auto key = query.next();
      qhash = qhash * 1099511628211ULL + key;
      h += (bitmap[key >> 6] >> (key & 63)) & 1;
    }
    printf("READ,%d,%zu,%zu\n", r, h, batch);
    hits += h;
  }
  printf("FA,%.2f,%zu,%zu,%zu,%zu,%llu,%llu\n", alpha, unique, from_prefill,
         hits, 5 * batch, (unsigned long long)digest,
         (unsigned long long)qhash);
}
