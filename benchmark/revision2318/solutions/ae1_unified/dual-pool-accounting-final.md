# Final candidate dual observer-pool source applicability
Final source: 89ae69c1b0ea5de1e369113499f89f22c5f422fb; runtime attribution remains pending.
Original full source audit: dual-pool-accounting-review.md SHA256 19dc3011df028648b94694d732517f3ab113d79c2d203dc28a1419d95bfc27ef.
Final-vs-c6 git diff contains only the ordinary single-bucket pipeline copy-width selector and its low-load test.
The selected MEMORY_MODE service returns through its separate dual selectors before that pipeline branch.
All six service/allocator/lock/pool headers are byte-identical; exact hashes are in dual-pool-final-source-identity.json.
The new host selector only combines row bytes and output-address low bits; it performs no allocations, workspace calls, or observer operations.
The existing source attribution and <=32MiB observer-pool condition therefore apply to this final SHA.
The unchanged private C++ bridges and native Torch allocator/device0 gate remain mandatory.
Every real dual process must still show setup=0, first-service-before-audit=0, then first-audit growth in (0,32MiB].
All prior numerical, return, score, resident and budget assertions remain; no pool observation or AE1 result is claimed here.
Only runtime data can grant final qualification or N5 admission.
