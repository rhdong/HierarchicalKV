"""Admission pilot using the repository's real native TBE factory.

No performance comparison is admitted until backing-placement and total-byte
gates pass. Frozen values and logical requests are identical in both arms.
"""

import ctypes, json, os, pathlib, sys, time, hashlib
import torch

assert torch.cuda.get_device_name(0) == "NVIDIA H100 NVL"
assert not int(os.environ.get("TBE_EXPERIMENTAL_UVM_PREFETCH", "0"))
mode = sys.argv[1]
tables = 26
vocab = 4096
rows = 256
dim = 32
batch = 64
torch.cuda.init()
torch.empty(1, device="cuda")
torch.cuda.synchronize()
free0, total = torch.cuda.mem_get_info()
allkeys = torch.arange(tables * vocab, dtype=torch.int64)
backing = (allkeys[:, None] * dim + torch.arange(dim)[None, :]).float().pin_memory()
generator = torch.Generator().manual_seed(42)
requests = []
for r in range(20):
    per = (
        torch.arange(r * batch, (r + 1) * batch).repeat(tables, 1)
        if r < 16
        else torch.randint(0, 1024, (tables, batch), generator=generator)
    )
    requests.append(per + torch.arange(tables)[:, None] * vocab)
trace_hash = hashlib.sha256(b"".join(x.numpy().tobytes() for x in requests)).hexdigest()
stats = []
lib = None
cache = None
native = None
if mode == "tbe":
    from native_adapter.config import ExperimentConfig
    from native_adapter.embedding_config import create_criteo_torchrec_tables
    from fbgemm_gpu.split_table_batched_embeddings_ops_common import RecordCacheMetrics

    cfg = ExperimentConfig(
        backend="torchrec",
        embedding_dim=dim,
        vocab_sizes=[vocab] * tables,
        gpu_ratio=rows / vocab,
        optimizer="exact_sgd",
        batch_size=batch,
        eviction="lru",
    )
    native = create_criteo_torchrec_tables(cfg, torch.device("cuda"))
    with torch.no_grad():
        for t, weight in enumerate(native.split_embedding_weights()):
            weight.copy_(backing[t * vocab : (t + 1) * vocab])
    native.record_cache_metrics = RecordCacheMetrics(True, False)
    observed_rows = native.lxu_cache_state.numel()
    assert observed_rows == tables * rows, (observed_rows, tables * rows)
else:
    assert mode == "hkv"
    lib = ctypes.CDLL(str(pathlib.Path("libhkv2318.so").resolve()))
    lib.hkv_create.argtypes = [ctypes.c_size_t]
    lib.hkv_create.restype = ctypes.c_void_p
    lib.hkv_find.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.hkv_upsert.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.hkv_export.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.hkv_export.restype = ctypes.c_size_t
    export_keys = torch.empty(tables * rows, dtype=torch.int64, device="cuda")
    export_vals = torch.empty((tables * rows, dim), device="cuda")
    export_scores = torch.empty(tables * rows, dtype=torch.int64, device="cuda")
    lib.hkv_size.argtypes = [ctypes.c_void_p]
    lib.hkv_size.restype = ctypes.c_size_t
    lib.hkv_bytes.argtypes = [ctypes.c_void_p]
    lib.hkv_bytes.restype = ctypes.c_size_t
    lib.hkv_delete.argtypes = [ctypes.c_void_p]
    lib.hkv_error.restype = ctypes.c_char_p
    cache = lib.hkv_create(tables * rows)
    assert cache, lib.hkv_error()
    observed_rows = tables * rows


def pointer(t):
    return ctypes.c_void_p(t.data_ptr())


prior = set()
evicted = 0
misses = 0
with torch.no_grad():
    for i, request in enumerate(requests):
        global_cpu = request.flatten().contiguous()
        keys = global_cpu.cuda()
        n = keys.numel()
        if mode == "tbe":
            keys = (global_cpu % vocab).cuda()
            before = set(
                int(x)
                for x in native.lxu_cache_state.flatten().cpu().tolist()
                if x != -1
            )
            offsets = torch.arange(n + 1, dtype=torch.int64, device="cuda")
        else:
            values = torch.empty((n, dim), dtype=torch.float32, device="cuda")
            found = torch.empty(n, dtype=torch.bool, device="cuda")
        torch.cuda.synchronize()
        start = time.perf_counter()
        if mode == "tbe":
            result = native(keys, offsets).cpu()
        else:
            assert (
                lib.hkv_find(cache, n, pointer(keys), pointer(values), pointer(found))
                == 0
            ), lib.hkv_error()
            mask = ~found
            missing_cpu = keys[mask].cpu()
            fill = backing.index_select(0, missing_cpu).cuda()
            if missing_cpu.numel():
                missing_gpu = missing_cpu.cuda()
                assert (
                    lib.hkv_upsert(
                        cache, missing_cpu.numel(), pointer(missing_gpu), pointer(fill)
                    )
                    == 0
                ), lib.hkv_error()
                values[mask] = fill
            result = values.cpu()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        expected = backing.index_select(0, global_cpu)
        assert result.shape == expected.shape and torch.equal(result, expected), (
            "full service response mismatch"
        )
        if mode == "tbe":
            after = set(
                int(x)
                for x in native.lxu_cache_state.flatten().cpu().tolist()
                if x != -1
            )
            evicted += len(before - after)
            m = sum(int(k) not in before for k in global_cpu)
            occupancy = len(after)
        else:
            m = int((~found).sum().item())
            occupancy = lib.hkv_size(cache)
            count = lib.hkv_export(
                cache,
                tables * rows,
                pointer(export_keys),
                pointer(export_vals),
                pointer(export_scores),
            )
            after = set(export_keys[:count].cpu().tolist())
            evicted += len(prior - after)
            prior = after
        misses += m
        stats.append(
            {
                "step": i,
                "requests": n,
                "miss_requests_pre_call": m,
                "occupancy": occupancy,
                "full_return_correct": True,
                "full_service_wall_s": seconds,
            }
        )
free1, _ = torch.cuda.mem_get_info()
record = {
    "phase": "AE1_native_admission",
    "backend": mode,
    "sku": torch.cuda.get_device_name(0),
    "independent_N": 1,
    "seed": 42,
    "trace_sha256": trace_hash,
    "logical_requests": sum(x["requests"] for x in stats),
    "observed_cache_rows": observed_rows,
    "cache_payload_bytes": observed_rows * dim * 4,
    "miss_requests": misses,
    "evicted_resident_keys_observed": evicted,
    "observed_device_delta_bytes": free0 - free1,
    "total_budget_gate": "UNPROVEN: allocator/managed residency and native metadata not yet matched",
    "origin_gate": "FAIL: native MANAGED_CACHING UVM backing versus HKV pinned CPU backing",
    "service_scope": "full return to CPU including native miss service; key-only timing not measured",
    "performance_admissible": False,
    "stats": stats,
    "torch": torch.__version__,
}
if mode == "tbe":
    assert evicted > 0 and misses > 0, "native eviction and miss required"
    record["native_miss_counter"] = native.get_cache_miss_counter().cpu().tolist()
else:
    record["tracked_cache_hbm_bytes"] = lib.hkv_bytes(cache)
    lib.hkv_delete(cache)
assert misses > 0 and evicted > 0
print(json.dumps(record), flush=True)
