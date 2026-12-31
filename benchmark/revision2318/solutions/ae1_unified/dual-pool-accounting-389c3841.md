# Dual observer-pool source applicability for core 389c3841
Core: 389c38414b8563b728fcc04d0fc55fd91faf15ed (9f0ffc8f plus the public fused read API 17a03854/e020b392/389c3841, branch hkv/ae1-fused-read-20261230).
Previous reviewed core: 9f0ffc8f8d0e08cde5bc9cd5f58a5989ead645ec (dual-pool-accounting-9f0ffc8f.md, SHA256 ec50e98753a39e5f2111029a49026e25ffe3fcff96bac9171286d73fe8ab43a1).
Scope: only the dual/dual-pinned service of epoch_bridge.cu (MEMORY_MODE, unique_key=true, api_lock=true, low-load options off). Runtime attribution remains required per process.
`git diff 9f0ffc8f 389c3841` adds lines only (no line removed or edited) in five files:
- include/merlin_hashtable.cuh: one inserted hunk after line 2982 (end of the assign_scores family), 211 lines: four public find_and_assign_scores[_constant] overloads, `static constexpr kMissHandlerTile`, and the private find_and_assign_scores_impl. No data member is added. Lines 1-2982 and every later line are byte-identical, shifted by 211; size() moves from :3634 to :3845 unchanged.
- include/merlin/core_kernels.cuh: one added `#include "core_kernels/find_and_assign_scores.cuh"`.
- include/merlin/core_kernels/find_and_assign_scores.cuh (new): kernels and launcher used only by find_and_assign_scores_impl; no allocation.
- CMakeLists.txt and tests/find_and_assign_scores_test.cc.cu: build/test only, not in the extracted include tree.
The dual service (epoch_bridge.cu) calls none of the new methods. insert_or_assign (:1184), find (:2552), and size() bodies are byte-identical to 9f0ffc8f, so every finding of dual-pool-accounting-9f0ffc8f.md carries over.
Byte-identical with 9f0ffc8f: dual_bucket_lookup.cuh, dual_bucket_upsert.cuh, allocator.cuh, memory_pool.cuh, group_lock.cuh, types.cuh (hashes in dual-pool-389c3841-source-identity.json).
Conclusion: the dual service still makes no CUDA default-pool request; the original source attribution and the <=32 MiB observer condition apply to this SHA.
Every real dual process must still record setup=0, first-service-before-audit=0 and first-audit growth in (0, 32 MiB]; all numerical, return, score, resident and budget assertions remain. This note grants no qualification or N=5 admission.
