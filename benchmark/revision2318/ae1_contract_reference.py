"""CPU quality controls for the exact AE1 logical requests; no GPU speed claim.

Batch LRU refreshes all pre-existing hits before admitting misses, with one
timestamp per batch and first-occurrence order as a deterministic tie breaker.
Serial LRU updates after every occurrence. These fully associative references
define explicit service semantics, not the native caches' set/hash geometry.
"""
import argparse
import hashlib
import json
from collections import OrderedDict

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("workload", choices=["uniform", "zipf", "shift"])
    p.add_argument("seed", type=int)
    a = p.parse_args()
    steps, tables, batch, vocab, capacity = 128, 26, 64, 4096, 6656
    rng = np.random.default_rng(a.seed)
    local = rng.integers(vocab, size=(steps, tables, batch), dtype=np.int64)
    if a.workload != "uniform":
        weights = np.arange(1, vocab + 1, dtype=np.float64) ** -0.99
        local = rng.choice(vocab, size=local.shape, p=weights / weights.sum())
        if a.workload == "shift":
            local[steps // 2:] = (local[steps // 2:] + vocab // 2) % vocab
    traces = local + np.arange(tables)[None, :, None] * vocab
    batch_cache, serial_cache = OrderedDict(), OrderedDict()
    counts = dict(batch_precall_misses=0, serial_precall_misses=0,
                  serial_access_misses=0, batch_evictions=0, serial_evictions=0)
    for epoch, raw in enumerate(traces, 1):
        keys = [int(k) for k in raw.reshape(-1)]
        before = set(batch_cache)
        counts["batch_precall_misses"] += sum(k not in before for k in keys)
        counts["serial_precall_misses"] += sum(k not in serial_cache for k in keys)
        unique = list(dict.fromkeys(keys))
        for key in unique:
            if key in before:
                batch_cache[key] = epoch
                batch_cache.move_to_end(key)
        for key in unique:
            if key in before:
                continue
            if len(batch_cache) == capacity:
                # Current-batch hits cannot be evicted by an equal-score miss.
                if batch_cache[next(iter(batch_cache))] == epoch:
                    continue
                batch_cache.popitem(last=False)
                counts["batch_evictions"] += 1
            batch_cache[key] = epoch
        for key in keys:
            if key in serial_cache:
                serial_cache.move_to_end(key)
            else:
                counts["serial_access_misses"] += 1
                if len(serial_cache) == capacity:
                    serial_cache.popitem(last=False)
                    counts["serial_evictions"] += 1
                serial_cache[key] = None
        assert len(batch_cache) <= capacity and len(serial_cache) <= capacity
    print(json.dumps(dict(
        workload=a.workload, seed=a.seed, capacity=capacity,
        requests=int(traces.size), trace_sha256=hashlib.sha256(traces.tobytes()).hexdigest(),
        independent_trace_N=1, additional_independent_gpu_runs=0,
        batch_occupancy=len(batch_cache), serial_occupancy=len(serial_cache),
        timing_comparable_to_gpu=False, **counts,
    )))


if __name__ == "__main__":
    main()
