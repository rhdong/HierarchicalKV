// Duplicate-safe fused score refresh and value read, HBM/128-slot layout.
void find_and_assign_scores(const size_type n, const key_type* keys,
                            value_type* values, bool* founds,
                            const score_type* scores = nullptr,
                            cudaStream_t stream = 0, bool unique_key = false) {
  (void)unique_key;  // Always use the duplicate-safe implementation.
  if (n == 0) return;
  MERLIN_CHECK(
      !is_memory_mode() && is_fast_mode() && options_.max_bucket_size == 128,
      "find_and_assign_scores requires HBM and 128-slot buckets");
  check_evict_strategy(scores);
  // Read vectors and update scores in one phase: exclude every external
  // mutator while values are read, including assign_values updaters.
  std::unique_ptr<insert_unique_lock> lock_ptr;
  if (options_.api_lock)
    lock_ptr = std::make_unique<insert_unique_lock>(mutex_, stream);
  constexpr uint32_t TS = 32;
  size_t threads = n * TS;
  int block = ((options_.block_size + 31) / 32) * 32;
  HkvFastBucketDiv div(table_->buckets_num);
  fused_find_assign_kernel<key_type, value_type, score_type, evict_strategy, TS>
      <<<SAFE_GET_GRID_SIZE(threads, block), block, 0, stream>>>(
          table_->buckets, table_->buckets_num, keys, values, founds, scores,
          global_epoch_, options_.dim, threads, div, nullptr, score_type(0),
          nullptr);
  CudaCheckError();
}

void find_and_assign_scores_constant(const size_type n, const key_type* keys,
                                     value_type* values, bool* founds,
                                     score_type constant_score,
                                     score_type* prepared_scores,
                                     cudaStream_t stream = 0,
                                     bool unique_key = false) {
  (void)unique_key;  // Always use the duplicate-safe implementation.
  if (n == 0) return;
  MERLIN_CHECK(
      !is_memory_mode() && is_fast_mode() && options_.max_bucket_size == 128,
      "find_and_assign_scores requires HBM and 128-slot buckets");
  MERLIN_CHECK(evict_strategy == EvictStrategy::kCustomized,
               "constant broadcast requires customized epoch scores");
  check_evict_strategy(prepared_scores);
  // Read vectors and update scores in one phase: exclude every external
  // mutator while values are read, including assign_values updaters.
  std::unique_ptr<insert_unique_lock> lock_ptr;
  if (options_.api_lock)
    lock_ptr = std::make_unique<insert_unique_lock>(mutex_, stream);
  constexpr uint32_t TS = 32;
  size_t threads = n * TS;
  int block = ((options_.block_size + 31) / 32) * 32;
  HkvFastBucketDiv div(table_->buckets_num);
  fused_find_assign_kernel<key_type, value_type, score_type, evict_strategy, TS,
                           true>
      <<<SAFE_GET_GRID_SIZE(threads, block), block, 0, stream>>>(
          table_->buckets, table_->buckets_num, keys, values, founds, nullptr,
          global_epoch_, options_.dim, threads, div, prepared_scores,
          constant_score, nullptr);
  CudaCheckError();
}

void readthrough_and_assign_scores_constant(
    const size_type n, const key_type* keys, const value_type* backing,
    value_type* values, bool* founds, score_type constant_score,
    score_type* prepared_scores, cudaStream_t stream = 0,
    bool unique_key = false) {
  (void)unique_key;  // Always use the duplicate-safe implementation.
  if (n == 0) return;
  MERLIN_CHECK(
      !is_memory_mode() && is_fast_mode() && options_.max_bucket_size == 128,
      "find_and_assign_scores requires HBM and 128-slot buckets");
  MERLIN_CHECK(evict_strategy == EvictStrategy::kCustomized,
               "constant broadcast requires customized epoch scores");
  check_evict_strategy(prepared_scores);
  // Read vectors and update scores in one phase: exclude every external
  // mutator while values are read, including assign_values updaters.
  std::unique_ptr<insert_unique_lock> lock_ptr;
  if (options_.api_lock)
    lock_ptr = std::make_unique<insert_unique_lock>(mutex_, stream);
  constexpr uint32_t TS = 32;
  size_t threads = n * TS;
  int block = ((options_.block_size + 31) / 32) * 32;
  HkvFastBucketDiv div(table_->buckets_num);
  fused_find_assign_kernel<key_type, value_type, score_type, evict_strategy, TS,
                           true, true>
      <<<SAFE_GET_GRID_SIZE(threads, block), block, 0, stream>>>(
          table_->buckets, table_->buckets_num, keys, values, founds, nullptr,
          global_epoch_, options_.dim, threads, div, prepared_scores,
          constant_score, backing);
  CudaCheckError();
}
