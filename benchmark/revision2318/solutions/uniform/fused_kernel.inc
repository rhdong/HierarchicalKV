// Duplicate-safe, read existing values and apply exactly one score update
// per hit. No insertion or admission happens in this phase.
template <class K, class V, class S, int Strategy, uint32_t TILE_SIZE = 4,
          bool ConstantScore = false, bool FetchMisses = false>
__global__ void fused_find_assign_kernel(Bucket<K, V, S>* buckets,
                                         size_t buckets_num, const K* keys,
                                         V* values, bool* founds,
                                         const S* scores, S epoch, size_t dim,
                                         size_t N, HkvFastBucketDiv div,
                                         S* prepared_scores, S constant_score,
                                         const V* backing) {
  auto g = cg::tiled_partition<TILE_SIZE>(cg::this_thread_block());
  using F = ScoreFunctor<K, V, S, Strategy>;
  for (size_t t = size_t(blockIdx.x) * blockDim.x + threadIdx.x; t < N;
       t += size_t(blockDim.x) * gridDim.x) {
    if constexpr (ConstantScore) {
      if (t < N / TILE_SIZE) prepared_scores[t] = constant_score;
    }
    size_t idx = t / TILE_SIZE;
    K key = keys[idx];
    bool done = IS_RESERVED_KEY<K>(key);
    if (g.thread_rank() == 0) founds[idx] = false;
    uint64_t h = static_cast<uint64_t>(K(Murmur3HashDevice(key)));
    auto* bucket = buckets + div.remainder57(h >> 7);
    size_t start = h & uint64_t(124);
    size_t remaining = N - (t & ~size_t(31));
    unsigned mask =
        remaining < 32 ? 0xffffffffu >> (32 - remaining) : 0xffffffffu;
    do {
      if (!done) {
        int pos = -1, owner = -1;
        auto result = try_find_and_lock_for_update<K, V, S, TILE_SIZE, true>(
            g, bucket, key, start, pos, owner, size_t(128));
        if (result == OccupyResult::REFUSED) {
          if constexpr (FetchMisses)
            copy_vector<V, TILE_SIZE>(g, backing + size_t(key) * dim,
                                      values + idx * dim, dim);
          done = true;
        } else if (result == OccupyResult::DUPLICATE) {
          g.sync();  // Share the key acquire with payload-reading lanes.
          if (g.thread_rank() == unsigned(owner)) {
            if constexpr (ConstantScore)
              F::update(bucket, pos, prepared_scores, idx, constant_score,
                        false);
            else
              F::update_without_missed(bucket, pos, scores, idx, epoch);
            bucket->keys(pos)->store(key, cuda::std::memory_order_release);
          }
          // The enclosing exclusive API phase excludes every value writer and
          // inserter; within this kernel only scores change. Values stay
          // immutable while the short score lock is released before the
          // potentially long load.
          g.sync();
          copy_vector<V, TILE_SIZE>(g, bucket->vectors + size_t(pos) * dim,
                                    values + idx * dim, dim);
          g.sync();
          if (g.thread_rank() == 0) founds[idx] = true;
          done = true;
        }
      }
    } while (__any_sync(mask, !done));
  }
}
