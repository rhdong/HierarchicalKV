"""Batch-epoch control with pre-admission hit refresh and resident-score audits.

Native TBE and the HKV customized-score control retain different associativity,
hashes and tie handling. Mirrored allocations are explicit; this is not a
standalone optimal-capacity comparison. The native kLru cohort is separate.
"""

import argparse
import ctypes
import hashlib
import inspect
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
    args = parser.parse_args()
    print("phase=imports_done", file=sys.stderr, flush=True)
    assert torch.cuda.get_device_name(0) == "NVIDIA H100 NVL"
    assert args.arm != "hkv" or args.dedup, "epoch control requires verified unique keys"
    assert torch.__version__ == "2.7.0+cu126"
    assert importlib.metadata.version("fbgemm-gpu") == "1.2.0+cu126"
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
    path = pathlib.Path("libhkv2318_epoch.so").resolve()
    lib = ctypes.CDLL(str(path))
    ptr, size = ctypes.c_void_p, ctypes.c_size_t
    for name, types, ret in [
        ("epoch_create", [size], ptr),
        ("epoch_readthrough", [ptr, size, ptr, ptr, ptr, ptr, ptr], ctypes.c_int),
        ("hkv_backing_to_cpu", [ptr, size], ctypes.c_int),
        ("hkv_managed_info", [ptr], ctypes.c_int),
        ("epoch_bytes", [ptr], size), ("epoch_peak_bytes", [ptr], size),
        ("epoch_size", [ptr], size), ("epoch_delete", [ptr], None),
        ("epoch_export", [ptr, size, ptr, ptr, ptr], size),
        ("hkv_error", [], ctypes.c_char_p),
    ]:
        getattr(lib, name).argtypes = types
        getattr(lib, name).restype = ret
    cache = lib.epoch_create(tables * rows)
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
    native_initial_timestep = int(native.timestep)
    stats, prior, evictions = [], set(), 0
    last_epoch = {}
    request_scores = torch.empty(n, dtype=torch.int64, device="cuda")
    checked_scores = 0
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
                request_scores[:active_keys.numel()].fill_(native_initial_timestep + step + 1)
                assert lib.epoch_readthrough(
                    cache, active_keys.numel(), active_keys.data_ptr(), backing.data_ptr(),
                    values.data_ptr(), found.data_ptr(), request_scores.data_ptr(),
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
            last_epoch.update((int(k), native_initial_timestep + step + 1) for k in cpu_keys)
            if args.arm == "tbe":
                assert native.timestep == native_initial_timestep + step + 1, "native batch timestamp differs"
                after = set(native.lxu_cache_state.cpu().flatten().tolist()) - {-1}
                misses = sum(int(k) not in before for k in cpu_keys)
                evictions += len(before - after)
            else:
                misses = int((~found_for_request).sum())
                count = lib.epoch_export(cache, ek.numel(), ek.data_ptr(), ev.data_ptr(), es.data_ptr())
                after = set(ek[:count].cpu().tolist())
                evictions += len(prior - after)
                prior = after
            if args.arm == "tbe":
                resident_keys = native.lxu_cache_state.flatten().cpu().tolist()
                resident_scores = native.lxu_state.flatten().cpu().tolist()
                assert len(resident_keys) == len(resident_scores)
                pairs = [(int(k), int(score)) for k, score in zip(resident_keys, resident_scores) if k != -1]
            else:
                pairs = list(zip(ek[:count].cpu().tolist(), es[:count].cpu().tolist()))
                assert len(after) == count, "duplicate exported resident keys"
            for key, score in pairs:
                assert score == last_epoch[key], ("resident batch score mismatch", step, key, score, last_epoch[key])
            checked_scores += len(pairs)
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
        process_id=os.getpid(), phase="AE1_batch_epoch_control", arm=args.arm, workload=args.workload,
        protocol_revision="batch_epoch_v2_native_initial_offset", native_initial_timestep=native_initial_timestep,
        resident_scores_checked=checked_scores, score_oracle_pass=True, score_policy="batch_epoch_pre_admission_hit_refresh",
        native_python_source_sha256=digest(inspect.getfile(type(native))),
        seed=args.seed, independent_N=1, trace_sha256=trace_hash, gpu_batch_dedup=args.dedup,
        requests=args.steps * n, cache_rows=tables * rows,
        cache_payload_bytes=tables * rows * dim * 4,
        backing_bytes=backing.numel() * 4, backing_type="native TBE managed UVM",
        backing_reset="CPU prefetch before every batch; reset excluded from service",
        mirrored_allocations="native TBE and HKV cache allocated in every arm; one inactive",
        torch_peak_reserved=torch.cuda.max_memory_reserved(),
        torch_peak_allocated=torch.cuda.max_memory_allocated(),
        epoch_peak_bytes=lib.epoch_peak_bytes(cache),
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
                    "native32-way vs HKV128-way hashes and equal-score admission/tie handling differ",
                    "mirrored control allocation is not standalone product provisioning"],
    )
    lib.epoch_delete(cache)
    print(json.dumps(output), flush=True)


if __name__ == "__main__":
    main()
