// AE3 CPU comparator. Match gpu_pilot.cu's serial sequence, then vary only read
// semantics.
#include <cassert>
#include <cstdio>
#include <iostream>
#include <list>
#include <set>
#include <unordered_map>
#include <vector>
#include "zipf_original.hpp"
constexpr size_t C = 256;
struct LRU {
  std::list<K> order;
  std::unordered_map<K, std::list<K>::iterator> where;
  bool access(K k, bool touch, bool fill) {
    auto i = where.find(k);
    bool hit = i != where.end();
    if (hit && touch) order.splice(order.begin(), order, i->second);
    if (!hit && fill) {
      if (order.size() == C) {
        where.erase(order.back());
        order.pop_back();
      }
      order.push_front(k);
      where[k] = order.begin();
    }
    return hit;
  }
};
int main() {
  std::vector<K> writes;
  ZipfianGenerator z(C * 10, .99, 42), query(C * 10, .99, 12345);
  for (K k = 0; k < C; ++k) writes.push_back(k);
  for (size_t j = 0; j < C * 5; ++j) writes.push_back(z.next());
  std::set<K> top;
  for (auto i = writes.rbegin(); i != writes.rend() && top.size() < C; ++i)
    top.insert(*i);
  LRU frozen, touched, demand;
  for (K k : writes) {
    frozen.access(k, true, true);
    touched.access(k, true, true);
    demand.access(k, true, true);
  }
  assert(frozen.where.size() == C && top.size() == C);
  for (auto k : top) assert(frozen.where.count(k));
  size_t hits = 0, readHits = 0, demandHits = 0;
  // Independent slow last-touch implementation for read-through validation.
  std::vector<K> recency(frozen.order.begin(), frozen.order.end());
  for (int j = 0; j < 2048; ++j) {
    K k = query.next();
    bool hit = frozen.access(k, false, false);
    assert(hit == bool(top.count(k)));
    hits += hit;
    readHits += touched.access(k, true, false);
    bool got = demand.access(k, true, true);
    auto old = std::find(recency.begin(), recency.end(), k);
    assert(got == (old != recency.end()));
    if (got)
      recency.erase(old);
    else
      recency.pop_back();
    recency.insert(recency.begin(), k);
    demandHits += got;
  }
  assert(hits == readHits);
  assert(std::equal(recency.begin(), recency.end(), demand.order.begin(),
                    demand.order.end()));
  std::cout << "{\"independent_traces\":1,\"capacity\":256,\"universe\":2560,"
               "\"writes\":"
            << writes.size() << ",\"distinct_written\":"
            << std::set<K>(writes.begin(), writes.end()).size()
            << ",\"write_seed\":42,\"query_seed\":12345,\"queries\":2048,"
               "\"snapshot_hits\":"
            << hits << ",\"touch_without_fill_hits\":" << readHits
            << ",\"read_through_hits\":" << demandHits
            << ",\"topC\":" << top.size() << ",\"validated\":true}\n";
}
