"""Native HugeCTR Query/miss-gather/Replace with the common managed backing.

Native 64-slot-set LRU is retained. Its counters are not public, so this driver
does not claim the resident-score oracle of the separate batch-epoch control.
"""
import os
import argparse
import ctypes
import gc
import hashlib
import importlib.metadata
import json
import pathlib
import resource
import time

import sys

from domain import check_scope
sys.path.insert(0, str(pathlib.Path(os.environ["AE1_REVISION_ROOT"]).resolve()))

import numpy as np
import torch

from ae1_batch_epoch import digest
from native_adapter.config import ExperimentConfig
from native_adapter.embedding_config import create_criteo_torchrec_tables


def main():
    if not __debug__: raise RuntimeError("correctness requires assertions")
    p = argparse.ArgumentParser()
    p.add_argument("workload", choices=["uniform", "zipf", "shift"])
    p.add_argument("seed", type=int)
    p.add_argument("--cache-rows", type=int, default=4096)
    p.add_argument("--vocab", type=int, default=65536)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--prefill-steps", type=int, required=True)
    p.add_argument("--output-memory",choices=["pageable","pinned"],default="pageable")
    p.add_argument("--return-mode",choices=["serial","overlap"],default="overlap")
    a = p.parse_args()
    check_scope(a, huge=True)  # Same original trace generator, newly qualified domain.
    assert a.return_mode!="overlap" or a.output_memory=="pinned"
    assert min(a.cache_rows, a.vocab, a.batch, a.steps, a.prefill_steps) > 0
    assert a.cache_rows < a.vocab and 26 * a.cache_rows % 64 == 0
    assert torch.__version__ == "2.7.0+cu126"
    assert importlib.metadata.version("fbgemm-gpu") == "1.2.0+cu126"
    assert torch.cuda.get_device_name(0) == "NVIDIA H100 NVL"
    allocator_backend = torch.cuda.memory.get_allocator_backend()
    allocator_environment = {name: os.environ.get(name) for name in
        ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "PYTORCH_NO_CUDA_MEMORY_CACHING")}
    print("TORCH_ALLOCATOR=" + json.dumps(dict(backend=allocator_backend,
        environment=allocator_environment)), file=sys.stderr, flush=True)
    if allocator_backend != "native":
        raise RuntimeError(f"AE1 requires actual Torch allocator backend=native, got {allocator_backend}; environment is not changed")
    logical_cuda_device = torch.cuda.current_device()
    if logical_cuda_device != 0:
        raise RuntimeError("AE1 accounting requires actual logical CUDA device0")
    z=torch.tensor([0.0],dtype=torch.float32);bad=-z
    assert torch.equal(z,bad) and not torch.equal(z.view(torch.int32),bad.view(torch.int32))
    torch.set_num_threads(1)
    rng = np.random.default_rng(a.seed)
    local = rng.integers(a.vocab, size=(a.steps, 26, a.batch), dtype=np.int64)
    if a.workload != "uniform":
        weight = np.arange(1, a.vocab + 1, dtype=np.float64) ** -0.99
        local = rng.choice(a.vocab, size=local.shape, p=weight / weight.sum())
        if a.workload == "shift":
            local[a.steps // 2:] = (local[a.steps // 2:] + a.vocab // 2) % a.vocab
    prefill = np.random.default_rng(a.seed + 100000).integers(
        a.vocab, size=(a.prefill_steps, 26, a.batch), dtype=np.int64)
    trace = np.concatenate((prefill, local)) + np.arange(26)[None, :, None] * a.vocab
    cfg = ExperimentConfig(backend="torchrec", embedding_dim=32,
        vocab_sizes=[a.vocab] * 26, gpu_ratio=a.cache_rows / a.vocab,
        optimizer="exact_sgd", batch_size=a.batch, eviction="lru")
    carrier = create_criteo_torchrec_tables(cfg, torch.device("cuda"))
    backing = carrier.weights_uvm
    assert backing.numel() == 26 * a.vocab * 32
    for t, weight in enumerate(carrier.split_embedding_weights()):
        assert weight.data_ptr() == backing.data_ptr() + t * a.vocab * 32 * 4
        expected = torch.arange(t * a.vocab * 32, (t + 1) * a.vocab * 32).float()
        weight.copy_(expected.reshape(a.vocab, 32))
    del carrier, weight, expected
    gc.collect()
    torch.cuda.empty_cache()
    lib = ctypes.CDLL(str(pathlib.Path(os.environ.get("HUGECTR_LIBRARY","libhugectr2318.so")).resolve()))
    runtime = ctypes.CDLL(str(pathlib.Path(os.environ["HKV_LIBRARY"]).resolve()))
    ptr, size = ctypes.c_void_p, ctypes.c_size_t
    for name, signature, result in [
        ("huge_create", [size], ptr),
        ("huge_delete", [ptr], None),
        ("huge_error", [], ctypes.c_char_p),
        ("huge_readthrough", [ptr, size, ptr, ptr, ptr, ptr], ctypes.c_int),
        ("huge_metadata_host", [ptr, ctypes.POINTER(size), ctypes.POINTER(ptr)], ctypes.c_int),
        ("huge_requested_device_bytes", [ptr], size),
    ]:
        getattr(lib, name).argtypes = signature
        getattr(lib, name).restype = result
    runtime.hkv_backing_to_cpu.argtypes = [ptr, size]
    runtime.hkv_backing_to_cpu.restype = ctypes.c_int
    runtime.hkv_managed_info.argtypes = [ptr]
    runtime.hkv_managed_info.restype = ctypes.c_int
    assert runtime.hkv_managed_info(backing.data_ptr()) == 3
    cap, n = 26 * a.cache_rows, 26 * a.batch
    if a.return_mode=="overlap":
        lib.huge_overlap_create.argtypes=[size];lib.huge_overlap_create.restype=ptr
        lib.huge_overlap_delete.argtypes=[ptr];lib.huge_overlap_delete.restype=None
        lib.huge_readthrough_return.argtypes=[ptr,size,ptr,ptr,ptr,ptr,ptr];lib.huge_readthrough_return.restype=ctypes.c_int
    cache = lib.huge_overlap_create(cap) if a.return_mode=="overlap" else lib.huge_create(cap)
    assert cache, lib.huge_error()
    values = torch.empty((n, 32), device="cuda")
    cpu_output=torch.empty((n,32),device="cpu",pin_memory=a.output_memory=="pinned")
    found = torch.empty(n, device="cuda", dtype=torch.bool)
    previous = np.zeros(26 * a.vocab, dtype=np.bool_)
    ever_seen = np.zeros_like(previous)
    stats, evictions = [], 0
    setup_peak_reserved = torch.cuda.max_memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    for step, raw in enumerate(trace):
        logical = raw.reshape(-1).copy()
        keys = torch.from_numpy(logical).cuda()
        reset_start = time.perf_counter()
        assert runtime.hkv_backing_to_cpu(backing.data_ptr(), backing.numel() * 4) == 0
        reset_s = time.perf_counter() - reset_start
        torch.cuda.synchronize()
        start = time.perf_counter()
        if a.return_mode=="overlap":
            assert lib.huge_readthrough_return(cache,n,keys.data_ptr(),backing.data_ptr(),values.data_ptr(),found.data_ptr(),cpu_output.data_ptr())==0,lib.huge_error()
        else:
            assert lib.huge_readthrough(cache, n, keys.data_ptr(), backing.data_ptr(), values.data_ptr(), found.data_ptr()) == 0, lib.huge_error()
        result = cpu_output if a.return_mode=="overlap" else cpu_output.copy_(values,non_blocking=a.output_memory=="pinned")
        if a.return_mode!="overlap":torch.cuda.synchronize()
        service_s = time.perf_counter() - start
        expected = (torch.from_numpy(logical)[:, None] * 32 + torch.arange(32)[None, :]).float()
        assert torch.equal(result.view(torch.int32),expected.view(torch.int32)), "complete HugeCTR bitwise return mismatch"
        observed = found.cpu().numpy()
        assert np.array_equal(observed, previous[logical]), "native pre-call hit mask mismatch"
        ever_seen[logical] = True
        count, host_keys = size(), ptr()
        assert lib.huge_metadata_host(cache, ctypes.byref(count), ctypes.byref(host_keys)) == 0, lib.huge_error()
        resident = np.ctypeslib.as_array(ctypes.cast(host_keys, ctypes.POINTER(ctypes.c_int64)), shape=(count.value,))
        assert bool(((resident >= 0) & (resident < previous.size)).all())
        assert bool(ever_seen[resident].all()), "unrequested native resident key"
        current = np.zeros_like(previous)
        current[resident] = True
        assert np.count_nonzero(current) == count.value, "duplicate native resident keys"
        evicted = int(np.count_nonzero(previous & ~current))
        unique_missing_rows = int(np.unique(logical[~observed]).size)
        if step >= a.prefill_steps:
            evictions += evicted
        previous = current
        stats.append(dict(step=step, prefill=step < a.prefill_steps, requests=n,
            pre_call_misses=int(np.count_nonzero(~observed)), occupancy=count.value,
            service_s=service_s, backing_reset_s=reset_s,
            resident_set_evictions_lower_bound=evicted,
            unique_pre_call_misses=unique_missing_rows,
            backing_gather_payload_bytes=int(np.count_nonzero(~observed)) * 32 * 4,
            physical_backing_transfer_bytes=None,
            complete_output_sha256=hashlib.sha256(result.numpy().tobytes()).hexdigest()))
    measured = [s for s in stats if not s["prefill"]]
    assert evictions > 0 and sum(s["pre_call_misses"] for s in measured) > 0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    free_cuda, total_cuda = torch.cuda.mem_get_info()
    loaded = {}
    for line in pathlib.Path("/proc/self/maps").read_text().splitlines():
        f = line.split()
        if len(f) >= 6 and f[-1].startswith("/") and any(x in f[-1] for x in ("fbgemm", "libhugectr2318", "libhkv2318", "libcudart")):
            if f[-1] not in loaded and pathlib.Path(f[-1]).is_file():
                loaded[f[-1]] = digest(f[-1])
    output = dict(process_id=os.getpid(),gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),return_mode=a.return_mode,bitwise_negative_control_pass=True,full_d2h_owner="native_readthrough" if a.return_mode=="overlap" else "Python copy_",output_memory=a.output_memory,host_output_is_pinned=cpu_output.is_pinned(),cpu_output_buffer_bytes=cpu_output.numel()*4,reuse_output=True,python_debug=__debug__,bitwise_full_return_pass=True,phase="AE1_native_hugectr", arm="hugectr", independent_N=1,
        seed=a.seed, workload=a.workload, trace_sha256=hashlib.sha256(trace.tobytes()).hexdigest(),
        main_trace_sha256=hashlib.sha256(trace[a.prefill_steps:]).hexdigest(),
        cache_rows=cap, cache_payload_bytes=cap * 32 * 4, backing_bytes=backing.numel() * 4,
        batch_per_table=a.batch, vocabulary_per_table=a.vocab, steps=a.steps,
        prefill_steps=a.prefill_steps, requested_device_bytes=lib.huge_requested_device_bytes(cache),
        audit_mapped_host_bytes=cap * 8, torch_peak_reserved=torch.cuda.max_memory_reserved(),
        torch_peak_allocated=torch.cuda.max_memory_allocated(), setup_torch_peak_reserved=setup_peak_reserved,
        service_phase_peak_rss_bytes=rss, service_s=sum(s["service_s"] for s in measured),
        cuda_endpoint_after=dict(free=free_cuda, total=total_cuda, used=total_cuda-free_cuda),
        misses=sum(s["pre_call_misses"] for s in measured), evictions_lower_bound=evictions,
        requests=a.steps * n, stats=stats, loaded_objects=loaded,
        source_sha256=digest(__file__), bridge_sha256=digest(os.environ.get("HUGECTR_LIBRARY","libhugectr2318.so")),
        native_policy="unmodified HugeCTR 64-slot-set Query read refresh and Replace misses",
        score_oracle_supported=False, full_returns_and_native_masks_verified=True,
        formal_admissible=False,
        unresolved=["shared total-budget provisioning pending", "native associativity/hash/ties differ", "native score counters are not exposed; no score-equivalence claim"])
    (lib.huge_overlap_delete if a.return_mode=="overlap" else lib.huge_delete)(cache)
    output["evaluation_phase"]=os.environ["AE1_EVALUATION_PHASE"]
    output["candidate_core_revision"]=json.loads(pathlib.Path(os.environ["AE1_BUILD_JSON"]).read_text())["core_revision"]
    output["torch_allocator_backend"] = allocator_backend
    output["torch_allocator_environment"] = allocator_environment
    output["logical_cuda_device"] = logical_cuda_device
    print(json.dumps(output), flush=True)


if __name__ == "__main__":
    main()
