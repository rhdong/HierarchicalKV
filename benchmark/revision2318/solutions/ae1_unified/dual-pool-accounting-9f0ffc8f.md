# Dual observer-pool source applicability for core 9f0ffc8f
Core: 9f0ffc8f8d0e08cde5bc9cd5f58a5989ead645ec (PR #263 head 1fdc5d3a plus the non-unique upsert dedup 9e4a79db/9f0ffc8f).
Previous reviewed core: 89ae69c1b0ea5de1e369113499f89f22c5f422fb (dual-pool-accounting-final.md, SHA256 687372dc61466c5d48beefdf770b1e831000c7ba7c3c705e26f0cd7f1101bc86).
Scope: only the dual/dual-pinned service of epoch_bridge.cu (MEMORY_MODE, unique_key=true, api_lock=true, low-load options off). Runtime attribution remains required per process.
Byte-identical with 89ae69c1: dual_bucket_lookup.cuh, dual_bucket_upsert.cuh, allocator.cuh, memory_pool.cuh, group_lock.cuh (hashes in dual-pool-9f0ffc8f-source-identity.json).
merlin_hashtable.cuh changed. Each change on or near the dual service path:
- insert_or_assign:1270 queues a pooled dedup workspace (get_workspace at :1274) only if `!is_memory_mode() && is_fast_mode() && dedup_upsert_batch(n, unique_key)`. MEMORY_MODE fails the first term, and dual passes unique_key=true, so the dual call never requests it. The default-constructed StaticWorkspace (memory_pool.cuh:210, :281) holds pool_=nullptr; its destructor returns nothing.
- insert_or_assign:1288 MEMORY_MODE branch is unchanged: DualSelector launch, then return, before any load-factor sampling or workspace use. The capacity loop at :1253 still short-circuits on reach_max_capacity_.
- find:2570 MEMORY_MODE branch still launches the dual selector and returns before the changed low-load lookup code; both low-load options stay false (moved, defaults unchanged).
- init: initialize_low_load_metadata (:2477) returns early with the options off; on failure init now releases storage (no service effect).
- size() (:3634) is unchanged: the observer still requests the CUB reduction workspace through dev_mem_pool, the source attributed by the original review.
core_kernels.cuh changed: create_table now sizes bucket state with resize_bucket_state (:332). For dual tables need_claims (:340) is false, so it requests the same buckets_num*sizeof(int) through allocator.alloc(Device) (cudaMalloc, counted by CountAllocator), as before. No async pool request.
types.cuh moves upsert_claims from Bucket to Table; dual tables leave it null.
Conclusion: the dual service still makes no CUDA default-pool request; the original source attribution and the <=32 MiB observer condition apply to this SHA.
Every real dual process must still record setup=0, first-service-before-audit=0 and first-audit growth in (0, 32 MiB]; all numerical, return, score, resident and budget assertions remain. This note grants no qualification or N=5 admission.
