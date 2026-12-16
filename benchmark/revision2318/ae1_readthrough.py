"""Native TBE and HKV read-through with the exact same kind of UVM backing.

Each fresh process allocates both caches; one is inactive. This mirrors persistent
allocation overhead, not a claim about optimal standalone product provisioning.
Residual associativity, batch hit-refresh ordering and transient native allocation
accounting are explicit. No fair speed ranking is admitted by this driver alone.
"""

import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import os
import pathlib
import resource
import sys
import time

import numpy as np
import torch

from native_adapter.config import ExperimentConfig
from native_adapter.embedding_config import create_criteo_torchrec_tables


def digest(path):
    value = hashlib.sha256()
    with pathlib.Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["hkv", "tbe"])
    parser.add_argument("workload", choices=["uniform", "zipf", "shift"])
    parser.add_argument("seed", type=int)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--dedup", action="store_true", help="Deduplicate HKV batch on GPU before service, and expand complete returns")
    parser.add_argument("--diagnostic-phases", action="store_true", help="Synchronize and log native stages; never use these times for ranking")
    parser.add_argument("--audit-duplicates", action="store_true",
                        help="Verify all exported keys, values and hit masks outside service timing")
    args = parser.parse_args()
    assert not args.audit_duplicates or args.arm == "hkv"
    assert not args.diagnostic_phases or args.arm == "hkv"
    print("phase=imports_done", file=sys.stderr, flush=True)
    assert torch.cuda.get_device_name(0) == "NVIDIA H100 NVL"
    torch.set_num_threads(1)
    torch.cuda.init()
    tables, vocab, rows, dim, batch = 26, 4096, 256, 32, 64
    n = tables * batch
    rng = np.random.default_rng(args.seed)
    local = rng.integers(vocab, size=(args.steps, tables, batch), dtype=np.int64)
    if args.workload != "uniform":
        weights = np.arange(1, vocab + 1, dtype=np.float64) ** -0.99
        local = rng.choice(vocab, size=local.shape, p=weights / weights.sum())
        if args.workload == "shift":
            local[args.steps // 2 :] = (local[args.steps // 2 :] + vocab // 2) % vocab
    traces = local + np.arange(tables)[None, :, None] * vocab
    trace_hash = hashlib.sha256(traces.tobytes()).hexdigest()
    cfg = ExperimentConfig(
        backend="torchrec", embedding_dim=dim, vocab_sizes=[vocab] * tables,
        gpu_ratio=rows / vocab, optimizer="exact_sgd", batch_size=batch,
        eviction="lru",
    )
    native = create_criteo_torchrec_tables(cfg, torch.device("cuda"))
    assert native.lxu_cache_state.numel() == tables * rows
    backing = native.weights_uvm
    assert backing.numel() == tables * vocab * dim
    for t, weight in enumerate(native.split_embedding_weights()):
        assert weight.data_ptr() == backing.data_ptr() + t * vocab * dim * 4
        expected = torch.arange(t * vocab * dim, (t + 1) * vocab * dim).float()
        weight.copy_(expected.reshape(vocab, dim))
    path = pathlib.Path("libhkv2318.so").resolve()
    lib = ctypes.CDLL(str(path))
    ptr, size = ctypes.c_void_p, ctypes.c_size_t
    for name, types, ret in [
        ("hkv_create", [size], ptr),
        ("hkv_readthrough", [ptr, size, ptr, ptr, ptr, ptr, ctypes.c_bool], ctypes.c_int),
        ("hkv_readthrough_diagnostic", [ptr, size, ptr, ptr, ptr, ptr, ctypes.c_bool], ctypes.c_int),
        ("hkv_backing_to_cpu", [ptr, size], ctypes.c_int),
        ("hkv_managed_info", [ptr], ctypes.c_int),
        ("hkv_bytes", [ptr], size), ("hkv_peak_bytes", [ptr], size),
        ("hkv_size", [ptr], size), ("hkv_delete", [ptr], None),
        ("hkv_export", [ptr, size, ptr, ptr, ptr], size),
        ("hkv_error", [], ctypes.c_char_p),
    ]:
        getattr(lib, name).argtypes = types
        getattr(lib, name).restype = ret
    cache = lib.hkv_create(tables * rows)
    assert cache, lib.hkv_error()
    assert lib.hkv_managed_info(backing.data_ptr()) == 3, "managed backing required"
    values = torch.empty((n, dim), device="cuda")
    found = torch.empty(n, dtype=torch.bool, device="cuda")
    ek = torch.empty(tables * rows, dtype=torch.int64, device="cuda")
    ev = torch.empty((tables * rows, dim), device="cuda")
    es = torch.empty_like(ek)
    offsets = torch.arange(n + 1, dtype=torch.int64, device="cuda")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    print("phase=ready", file=sys.stderr, flush=True)
    stats, prior, evictions = [], set(), 0
    with torch.no_grad():
        for step, raw in enumerate(traces):
            cpu_keys = torch.from_numpy(raw.reshape(-1).copy())
            keys = cpu_keys.cuda()
            native_keys = (cpu_keys % vocab).cuda()
            # Both arms begin with cold CPU-resident native UVM backing. The
            # reset is outside lookup service time and separately reported.
            reset_start = time.perf_counter()
            assert lib.hkv_backing_to_cpu(backing.data_ptr(), backing.numel() * 4) == 0
            reset_s = time.perf_counter() - reset_start
            before = set(native.lxu_cache_state.cpu().flatten().tolist()) - {-1}
            torch.cuda.synchronize()
            print(f"phase=service_begin step={step}", file=sys.stderr, flush=True)
            start = time.perf_counter()
            if args.arm == "tbe":
                result = native(native_keys, offsets).cpu()
            else:
                active_keys = keys
                if args.dedup:
                    active_keys, inverse = torch.unique(keys, sorted=True, return_inverse=True)
                service = lib.hkv_readthrough_diagnostic if args.diagnostic_phases else lib.hkv_readthrough
                assert service(
                    cache, active_keys.numel(), active_keys.data_ptr(), backing.data_ptr(),
                    values.data_ptr(), found.data_ptr(), args.dedup,
                ) == 0, lib.hkv_error()
                if args.dedup:
                    result = values[:active_keys.numel()].index_select(0, inverse).cpu()
                    found_for_request = found[:active_keys.numel()].index_select(0, inverse)
                else:
                    result = values.cpu()
                    found_for_request = found
            torch.cuda.synchronize()
            service_s = time.perf_counter() - start
            print(f"phase=service_end step={step}", file=sys.stderr, flush=True)
            expected = cpu_keys[:, None] * dim + torch.arange(dim)[None, :]
            assert torch.equal(result, expected.float()), "complete output mismatch"
            if args.arm == "tbe":
                after = set(native.lxu_cache_state.cpu().flatten().tolist()) - {-1}
                misses = sum(int(k) not in before for k in cpu_keys)
                evictions += len(before - after)
            else:
                misses = int((~found_for_request).sum())
                count = lib.hkv_export(cache, ek.numel(), ek.data_ptr(), ev.data_ptr(), es.data_ptr())
                after = set(ek[:count].cpu().tolist())
                if args.audit_duplicates:
                    print(f"phase=audit step={step} exported={count} distinct={len(after)}",
                          file=sys.stderr, flush=True)
                    assert count == len(after) == lib.hkv_size(cache), "duplicate or missing resident"
                    assert torch.equal(found_for_request.cpu(), torch.tensor(
                        [int(k) in prior for k in cpu_keys])), "pre-call hit mask mismatch"
                    resident = ek[:count].cpu()
                    assert ((resident >= 0) & (resident < tables * vocab)).all()
                    assert torch.equal(ev[:count].cpu(), (resident[:, None] * dim +
                                       torch.arange(dim)[None, :]).float()), "incorrect exported value"
                evictions += len(prior - after)
                prior = after
            stats.append(dict(step=step, requests=n, pre_call_misses=misses,
                              occupancy=len(after), service_s=service_s,
                              backing_reset_s=reset_s, correct=True))
    assert evictions > 0 and sum(s["pre_call_misses"] for s in stats) > 0
    service_phase_peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    print("phase=hash_objects", file=sys.stderr, flush=True)
    loaded = {}
    for line in pathlib.Path("/proc/self/maps").read_text().splitlines():
        fields = line.split()
        if len(fields) >= 6:
            filename = fields[-1]
            if filename.startswith("/") and any(x in filename for x in ("fbgemm", "libhkv2318", "libcudart")):
                if filename not in loaded and pathlib.Path(filename).is_file():
                    loaded[filename] = digest(filename)
                    print("phase=hashed_object name=" + pathlib.Path(filename).name, file=sys.stderr, flush=True)
    output = dict(
        process_id=os.getpid(), phase="AE1_common_uvm_readthrough", arm=args.arm, workload=args.workload,
        diagnostic_stage_synchronization=args.diagnostic_phases,
        duplicate_audit=args.audit_duplicates,
        seed=args.seed, independent_N=1, trace_sha256=trace_hash, gpu_batch_dedup=args.dedup,
        requests=args.steps * n, cache_rows=tables * rows,
        cache_payload_bytes=tables * rows * dim * 4,
        backing_bytes=backing.numel() * 4, backing_type="native TBE managed UVM",
        backing_reset="CPU prefetch before every batch; reset excluded from service",
        mirrored_allocations="native TBE and HKV cache allocated in every arm; one inactive",
        torch_peak_reserved=torch.cuda.max_memory_reserved(),
        torch_peak_allocated=torch.cuda.max_memory_allocated(),
        hkv_peak_bytes=lib.hkv_peak_bytes(cache),
        service_phase_peak_rss_bytes=service_phase_peak_rss,
        process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        misses=sum(s["pre_call_misses"] for s in stats), evictions_lower_bound=evictions,
        service_s=sum(s["service_s"] for s in stats), stats=stats,
        native_class=f"{type(native).__module__}.{type(native).__qualname__}",
        torch=torch.__version__, fbgemm=importlib.metadata.version("fbgemm-gpu"),
        loaded_objects=loaded, source_sha256=digest(__file__), bridge_sha256=digest(path),
        formal_admissible=False,
        unresolved=["native transient physical HBM/host peak not exhaustively bounded",
                    "32-way native vs 128-way HKV geometry and hash differ",
                    "TBE prefetch-time vs HKV post-find batch hit refresh ordering",
                    "mirrored control allocation is not standalone product provisioning"],
    )
    lib.hkv_delete(cache)
    print(json.dumps(output), flush=True)


if __name__ == "__main__":
    main()
