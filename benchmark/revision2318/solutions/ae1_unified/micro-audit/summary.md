# Independent post-event lookup audit — source draft, runtime N=0
Files: audited-lookup.cu, build.sh, measure.sh, source-manifest.json; original perf/lookup.cu, original ELFs, product89ae and AE1 driver are unchanged.
Original main/request/prefill/seed prefix through all event destruction is byte-identical after removing the two explicitly recorded CPU-only hit-save additions; original GPU audit is byte-identical.
The only event-loop change saves the eight existing returned hit counts in host storage; no new loop GPU copy, lookup, conditioning or event call is added.
Only after all eight intervals/events: for_each exports actual resident keys into a postCount-sized GPU allocation with bounded writes/overflow flag and exportCount==post verification.
CPU sorting checks uniqueness and original inserted-key range; binary search of that independently observed set supplies every query's expected mask and hit count.
Final complete mask/out are copied after timing; every FP32 component is checked by bits against the original component formula, with every miss requiring original positive-zero bits.
All eight saved hit counts must equal the independent expectation; LAST is checked against the actual resident intersection with the last inserted B keys, then POST_AUDIT JSON is emitted.
Parser binds POST_AUDIT schema/source SHA, geometry/seed/hash, post/export counts, guarded export, B mask rows, B×D value components, all eight counts, LAST and explicit completed bit/mask checks; failure produces no ranking.
All25% target HKV/true-cucco arms require rows=cap/4, pre=rows−B, post=rows, LAST=B and every FIND hit=B; the fixed true-cucco ELF/audit is unchanged and needs no POST marker.
75% HKV permits valid eviction only through its real snapshot reference; paired same-input HKV pre/post cardinalities must match, without requiring identical retained key sets.
New outputs are perf-audited and results/lowload-audited[-build]; old ELF paths are never overwritten. The original92 cells/modes/seed rotation/PID-UUID/hash/timeout plan remains.
Source manifest binds original/new SHA, original GPU-audit SHA and equal original/normalized timed-prefix SHA; the compiled audit tag is checked against the new source SHA.
Only shell/embedded-Python syntax and source-prefix checks were performed; C++ compilation, independent review, synthetic/actual functional rejection and GPU qualification remain pending.
No active actor3830178 was touched; future micro timing remains held until the parent's full-native gate passes, with fresh processes and no old result counted as new N.
