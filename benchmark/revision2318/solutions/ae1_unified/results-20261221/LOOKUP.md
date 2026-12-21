# Independent low-load lookup result

All 92 processes passed the original audits: 72 regression processes with N=3
per configuration, and 20 target processes with N=5 per arm. The target uses
DIM32, capacity 134217728 and load 0.25. Each process averages five timed windows
after three warmups; those windows are not independent samples.

The metric is GPU-event milliseconds per 1048576 queries, including lookup and
the required full-value gather. Setup, zeroing, audit and D2H are excluded;
this is a different boundary from the AE1 complete service.

| Target arm, independent N=5 | Mean lookup + gather ms | Paired throughput / pre-cuCo HKV | Paired throughput / native cuco |
| --- | ---: | ---: | ---: |
| HKV baseline `1bc7657b` | 0.327880 | 1.000000 | 0.710446 |
| Core `89ae69c1`, default flags | 0.328029 | 0.999543 | 0.710122 |
| Core `89ae69c1`, find + metadata | 0.136000 | 2.410886 | 1.712805 |
| Frozen native cuco | 0.232941 | 1.407566 | 1.000000 |

All five optimized target processes report actual `META=1` with 8388608 bytes;
all target arms have the original capacity and 33554432 post-insertion rows,
and all target FIND/LAST checks cover every query. The native cuco ELF remains
unchanged; its hash and the audited HKV source hash are in
[provenance.json](provenance.json). This micro baseline is `1bc7657b`, distinct
from the AE1 fixed-service baseline `c149d942`.

[lookup-groups.csv](lookup-groups.csv) retains all 28 groups, including DIM8/16/
32/64 and loads 0.25/0.75. The lowest observed regression ratio is 0.995148 at
DIM64/load 0.25, N=3; no universal no-regression claim follows from these samples.
[lookup-processes.csv](lookup-processes.csv) retains all 92 per-process timing,
seed, metadata, hit and audit records; original process/GPU identities remain
in the verified archive. At load 0.75 there are genuine misses, and the complete
resident-set mask/value oracle is required rather than an all-hit assumption.

This result supports the tested optional ordinary-find path, not an attribution
of Uniform C8 service gains to that path. Full-library qualification remains
false, and all original sanitizer failures/timeouts remain recorded.
