"""Batch-epoch control with pre-admission hit refresh and resident-score audits.

Native TBE and the HKV customized-score control retain different associativity,
hashes and tie handling. Mirrored allocations are explicit; this is not a
standalone optimal-capacity comparison. The native kLru cohort is separate.
"""

import argparse
import ctypes
import gc
import hashlib
import inspect
import importlib.metadata
import json
import os
import pathlib
import resource
import sys
import time

import sys

from domain import (check_scope, DUAL_POOL_SOURCE_REVIEWS, DUAL_POOL_STAGES,
                    validate_dual_pool_snapshot, validate_dual_pool_proof)
sys.path.insert(0, str(pathlib.Path(os.environ["AE1_REVISION_ROOT"]).resolve()))

import numpy as np
import torch

from native_adapter.config import ExperimentConfig
from native_adapter.embedding_config import create_criteo_torchrec_tables
from resident_audit import audit_residents_array


def digest(path):
    value = hashlib.sha256()
    with pathlib.Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def check_full_gpu_layout(values, n, dim):
    # Descriptor checks only: no new GPU transform, reshape, or copy.
    assert values.layout == torch.strided and values.device.type == "cuda"
    assert values.dtype == torch.float32 and tuple(values.shape) == (n, dim), "native full output must be canonical n x dim FP32"
    assert values.stride() == (dim, 1), "native full output must be contiguous row-major before D2H"


def check_inverse_layout(active_keys, inverse, n):
    assert active_keys.device.type == inverse.device.type == "cuda"
    assert active_keys.dtype == inverse.dtype == torch.int64
    assert active_keys.ndim == 1 and tuple(inverse.shape) == (n,), "inverse must restore every original request"


def main():
    if not __debug__:
        raise RuntimeError("correctness qualification requires Python assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=["hkv", "tbe"])
    parser.add_argument("workload", choices=["uniform", "zipf", "shift"])
    parser.add_argument("seed", type=int)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--tables", type=int, default=26)
    parser.add_argument("--vocab", type=int, default=4096)
    parser.add_argument("--cache-rows", type=int, default=256, help="Resident rows per logical table")
    parser.add_argument("--batch", type=int, default=64, help="Requests per logical table")
    parser.add_argument("--prefill-steps", type=int, default=0, help="Uniform prefill calls excluded from reported service time")
    parser.add_argument("--standalone", action="store_true", help="Allocate only the active cache; use positive prefill instead of mirrored conditioning")
    parser.add_argument("--dual", action="store_true", help="Use the native dual-bucket HKV API")
    parser.add_argument("--array-audit", action="store_true", help="Exact NumPy resident/score audit for standalone large caches")
    parser.add_argument("--dependent-compute", action="store_true", help="R4 composition control: native miss service, dependent GPU affine map, complete CPU returns")
    parser.add_argument("--dedup", action="store_true", help="Deduplicate HKV batch on GPU before service, and expand complete returns")
    parser.add_argument("--common-condition", action="store_true", help="Condition both engines and reset both caches before measurement")
    parser.add_argument("--reuse-output", action="store_true",
                        help="Reuse one pageable CPU tensor for full batch returns")
    parser.add_argument('--version',required=True)
    parser.add_argument("--output-memory",choices=["pageable","pinned"],default="pageable")
    parser.add_argument("--return-mode",choices=["serial","overlap","constant"],default="constant")
    args = parser.parse_args()
    assert args.return_mode=="serial" or args.output_memory=="pinned"
    check_scope(args)  # Explicitly generalized domain; qualified separately before N=5.
    selected='dedup' if args.dedup else 'raw'
    if args.reuse_output and (
        not args.standalone or args.common_condition
        or args.dependent_compute or args.prefill_steps <= 0
    ):
        parser.error("--reuse-output requires a standalone cache service with "
                     "positive prefill and no dependent compute")
    assert not args.standalone or (args.prefill_steps > 0 and not args.common_condition)
    assert not args.array_audit or args.standalone
    assert not args.dual or args.arm == "hkv"
    assert not args.dependent_compute or args.standalone
    print("phase=imports_done", file=sys.stderr, flush=True)
    assert torch.cuda.get_device_name(0) == "NVIDIA H100 NVL"
    assert args.workload in ("uniform","zipf","shift")
    assert torch.__version__ == "2.7.0+cu126"
    assert importlib.metadata.version("fbgemm-gpu") == "1.2.0+cu126"
    allocator_backend = torch.cuda.memory.get_allocator_backend()
    allocator_environment = {name: os.environ.get(name) for name in
        ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "PYTORCH_NO_CUDA_MEMORY_CACHING")}
    print("TORCH_ALLOCATOR=" + json.dumps(dict(backend=allocator_backend,
        environment=allocator_environment)), file=sys.stderr, flush=True)
    if allocator_backend != "native":
        raise RuntimeError(f"AE1 requires actual Torch allocator backend=native, got {allocator_backend}; environment is not changed")
    # Validate that the strict copy oracle rejects a signed-zero bit error.
    z=torch.tensor([0.0],dtype=torch.float32)
    bad=-z
    assert torch.equal(z,bad) and not torch.equal(z.view(torch.int32),bad.view(torch.int32))
    torch.set_num_threads(1)
    torch.cuda.init()
    logical_cuda_device = torch.cuda.current_device()
    if logical_cuda_device != 0:
        raise RuntimeError("AE1 default-pool accounting requires actual logical CUDA device0")
    tables, vocab, rows, dim, batch = args.tables, args.vocab, args.cache_rows, 32, args.batch
    assert min(tables, vocab, rows, batch, args.steps) > 0 and rows < vocab
    assert tables * rows % 128 == 0, "Cache capacity must match complete native and HKV buckets"
    n = tables * batch
    rng = np.random.default_rng(args.seed)
    assert args.prefill_steps >= 0
    local = rng.integers(vocab, size=(args.steps, tables, batch), dtype=np.int64)
    if args.workload != "uniform":
        weights = np.arange(1, vocab + 1, dtype=np.float64) ** -0.99
        local = rng.choice(vocab, size=local.shape, p=weights / weights.sum())
        if args.workload == "shift":
            local[args.steps // 2 :] = (local[args.steps // 2 :] + vocab // 2) % vocab
    if args.prefill_steps:
        prefill = np.random.default_rng(args.seed + 100000).integers(
            vocab, size=(args.prefill_steps, tables, batch), dtype=np.int64)
        local = np.concatenate((prefill, local))
    traces = local + np.arange(tables)[None, :, None] * vocab
    trace_hash = hashlib.sha256(traces.tobytes()).hexdigest()
    cfg = ExperimentConfig(
        backend="torchrec", embedding_dim=dim, vocab_sizes=[vocab] * tables,
        gpu_ratio=rows / vocab, optimizer="exact_sgd", batch_size=batch,
        eviction="lru",
    )
    native = create_criteo_torchrec_tables(cfg, torch.device("cuda"))
    native_class = f"{type(native).__module__}.{type(native).__qualname__}"
    native_source_hash = digest(inspect.getfile(type(native)))
    initial_epoch = int(native.timestep)
    assert native.lxu_cache_state.numel() == tables * rows
    backing = native.weights_uvm
    assert backing.numel() == tables * vocab * dim
    for t, weight in enumerate(native.split_embedding_weights()):
        assert weight.data_ptr() == backing.data_ptr() + t * vocab * dim * 4
        expected = torch.arange(t * vocab * dim, (t + 1) * vocab * dim).float()
        weight.copy_(expected.reshape(vocab, dim))
    if args.standalone and args.arm == "hkv":
        # Retain the exact managed backing allocation, release the inactive
        # native cache before constructing HKV. This is a separate protocol.
        del native, weight, expected
        native = None
        gc.collect()
        torch.cuda.empty_cache()
    path=pathlib.Path(os.environ["HKV_LIBRARY"]).resolve()
    lib = ctypes.CDLL(str(path))
    lib.epoch_candidate_options_json.argtypes = []
    lib.epoch_candidate_options_json.restype = ctypes.c_char_p
    compiled_option_requests = json.loads(lib.epoch_candidate_options_json().decode())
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
    if args.common_condition or args.standalone:
        lib.epoch_clear.argtypes = [ptr]
        lib.epoch_clear.restype = ctypes.c_int
        lib.epoch_pool_state.argtypes = [ctypes.POINTER(size)] * 3
        lib.epoch_pool_state.restype = ctypes.c_int
        lib.epoch_memory_info.argtypes = [ctypes.POINTER(size)] * 2
        lib.epoch_memory_info.restype = ctypes.c_int
    if args.return_mode != "serial":
        lib.epoch_overlap_create.argtypes=[size];lib.epoch_overlap_create.restype=ptr
        lib.epoch_overlap_delete.argtypes=[ptr];lib.epoch_overlap_delete.restype=None
        lib.epoch_readthrough_return.argtypes=[ptr,size,ptr,ptr,ptr,ptr,ptr,ptr];lib.epoch_readthrough_return.restype=ctypes.c_int
        lib.epoch_readthrough_constant_return.argtypes=[ptr,size,ptr,ptr,ptr,ptr,ptr,ctypes.c_uint64,ptr];lib.epoch_readthrough_constant_return.restype=ctypes.c_int
    diagnostic_phases = os.environ.get("AE1_DIAG_PHASES") is not None
    if diagnostic_phases:
        # Separately labeled instrumented pass: CUDA events inside the bridge.
        # Read back only after the timed region; never a measured sample.
        assert args.return_mode == "constant" and os.environ["AE1_EVALUATION_PHASE"] == "diagnostic"
        lib.epoch_diag_last_phases.argtypes = [ctypes.POINTER(ctypes.c_double), size]
        lib.epoch_diag_last_phases.restype = ctypes.c_int
        lib.epoch_diag_phase_names.argtypes = []
        lib.epoch_diag_phase_names.restype = ctypes.c_char_p
        diag_names = lib.epoch_diag_phase_names().decode().split(",")
    create = lib.epoch_overlap_create if args.return_mode!="serial" else lib.epoch_create
    if args.dual:
        lib.epoch_create_dual.argtypes = [size]
        lib.epoch_create_dual.restype = ptr
        create = lib.epoch_create_dual
    cache = None if args.standalone and args.arm == "tbe" else create(tables * rows)
    assert cache or (args.standalone and args.arm == "tbe"), lib.hkv_error()
    assert lib.hkv_managed_info(backing.data_ptr()) == 3, "managed backing required"
    active_n, active_cap = (n, tables * rows) if cache else (0, 0)
    values = torch.empty((active_n, dim), device="cuda")
    cpu_output = (torch.empty((n, dim), device="cpu", dtype=torch.float32, pin_memory=args.output_memory=="pinned")
                  if args.reuse_output else None)
    found = torch.empty(active_n, dtype=torch.bool, device="cuda")
    export_cap = 0 if args.array_audit else active_cap
    ek = torch.empty(export_cap, dtype=torch.int64, device="cuda")
    ev = torch.empty((export_cap, dim), device="cuda")
    es = torch.empty_like(ek)
    offsets = torch.arange(n + 1, dtype=torch.int64, device="cuda")
    request_scores = torch.empty(active_n, dtype=torch.int64, device="cuda")
    setup_torch_peak_reserved = torch.cuda.max_memory_reserved()
    setup_torch_peak_allocated = torch.cuda.max_memory_allocated()
    conditioning = None
    def pool_state():
        r, u, h = size(), size(), size()
        assert lib.epoch_pool_state(ctypes.byref(r), ctypes.byref(u), ctypes.byref(h)) == 0
        return dict(reserved=r.value, used=u.value, high=h.value)
    def memory_info():
        f, t = size(), size()
        assert lib.epoch_memory_info(ctypes.byref(f), ctypes.byref(t)) == 0
        return dict(free=f.value, total=t.value, used=t.value-f.value)
    standalone_memory = dict(pool_before=pool_state(), cuda_before=memory_info()) if args.standalone else None
    dual_pool_proof = None
    if args.dual:
        dual_core_revision = json.loads(pathlib.Path(os.environ["AE1_BUILD_JSON"]).read_text())["core_revision"]
        dual_pool_proof = dict(schema=1, process_id=os.getpid(), arm=os.environ["HKV_TAG"],
            core_revision=dual_core_revision,
            source_review=DUAL_POOL_SOURCE_REVIEWS[dual_core_revision], torch_allocator_backend=allocator_backend,
            logical_cuda_device=logical_cuda_device, first_service_step=0, capture_order=[], snapshots={})

    def note_dual_pool(stage, state):
        if stage != DUAL_POOL_STAGES[len(dual_pool_proof["capture_order"])]:
            raise ValueError("dual pool snapshots were captured out of order")
        dual_pool_proof["capture_order"].append(stage)
        dual_pool_proof["snapshots"][stage] = state
        print("DUAL_POOL_SNAPSHOT=" + json.dumps(dict(process_id=os.getpid(), stage=stage,
            torch_allocator_backend=allocator_backend, state=state)), file=sys.stderr, flush=True)
        validate_dual_pool_snapshot(stage, state)

    if args.dual:
        note_dual_pool("setup", standalone_memory["pool_before"])
    if args.common_condition:
        warm_base = int(native.timestep)
        # c791's kernel-selection cadence is seven calls. Cover the entire
        # trajectory and align that cadence before replaying from empty caches.
        warm_calls = ((len(traces) + 6) // 7) * 7
        print("phase=common_conditioning_begin", file=sys.stderr, flush=True)
        warm_last_epoch = {}
        with torch.no_grad():
            for warm_step in range(warm_calls):
                raw = traces[warm_step % len(traces)]
                ck = torch.from_numpy(raw.reshape(-1).copy())
                gk = ck.cuda()
                nk = (ck % vocab).cuda()
                native_result = native(nk, offsets).cpu()
                uk, inverse = torch.unique(gk, sorted=True, return_inverse=True)
                request_scores[:uk.numel()].fill_(warm_base + warm_step + 1)
                assert lib.epoch_readthrough(cache, uk.numel(), uk.data_ptr(), backing.data_ptr(), values.data_ptr(), found.data_ptr(), request_scores.data_ptr()) == 0, lib.hkv_error()
                control_result = values[:uk.numel()].index_select(0, inverse).cpu()
                expected = (ck[:, None] * dim + torch.arange(dim)[None, :]).float()
                assert torch.equal(native_result, expected) and torch.equal(control_result, expected)
                # Condition the measurement probes too: export, bool-mask
                # expansion/reduction and CPU score snapshots have lazy kernels.
                warm_last_epoch.update((int(k), warm_base + warm_step + 1) for k in ck)
                mask = found[:uk.numel()].index_select(0, inverse)
                int((~mask).sum())
                count = lib.epoch_export(cache, ek.numel(), ek.data_ptr(), ev.data_ptr(), es.data_ptr())
                epoch_pairs = list(zip(ek[:count].cpu().tolist(), es[:count].cpu().tolist()))
                native_keys = native.lxu_cache_state.flatten().cpu().tolist()
                native_scores = native.lxu_state.flatten().cpu().tolist()
                native_pairs = [(int(k), int(v)) for k, v in zip(native_keys, native_scores) if k != -1]
                for key, score in epoch_pairs + native_pairs:
                    assert score == warm_last_epoch[key], "conditioning score mismatch"
            del ck, gk, nk, native_result, uk, inverse, control_result, expected
            del mask, epoch_pairs, native_keys, native_scores, native_pairs, warm_last_epoch
            native.reset_cache_states()
            assert lib.epoch_clear(cache) == 0, lib.hkv_error()
            assert lib.epoch_size(cache) == 0
            assert bool((native.lxu_cache_state == -1).all())
            assert lib.hkv_backing_to_cpu(backing.data_ptr(), backing.numel() * 4) == 0
        torch.cuda.synchronize()
        conditioning = dict(calls_per_engine=warm_calls,
                            pool_before=pool_state(), memory_before=memory_info(),
                            torch_warm_peak_reserved=torch.cuda.max_memory_reserved(),
                            torch_warm_peak_allocated=torch.cuda.max_memory_allocated())
        assert conditioning["pool_before"]["reserved"] >= 32 * 1024 * 1024
        print("phase=common_conditioning_end", file=sys.stderr, flush=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    print("phase=ready", file=sys.stderr, flush=True)
    native_initial_timestep = int(native.timestep) if native is not None else initial_epoch
    stats, prior, evictions = [], set(), 0
    last_epoch = np.zeros(tables * vocab, dtype=np.int64) if args.array_audit else {}
    prior_mask = np.zeros(tables * vocab, dtype=np.bool_) if args.array_audit else None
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
            before = set(native.lxu_cache_state.cpu().flatten().tolist()) - {-1} if native is not None and not args.array_audit else set()
            torch.cuda.synchronize()
            print(f"phase=service_begin step={step}", file=sys.stderr, flush=True)
            start = time.perf_counter()
            if args.arm == "tbe":
                gpu_result = native(native_keys, offsets)
            else:
                active_keys = keys
                if args.dedup:
                    active_keys, inverse = torch.unique(keys, sorted=True, return_inverse=True)
                    check_inverse_layout(active_keys, inverse, n)
                if args.return_mode!="constant":request_scores[:active_keys.numel()].fill_(native_initial_timestep + step + 1)
                if args.return_mode=="constant":
                    assert lib.epoch_readthrough_constant_return(cache,active_keys.numel(),active_keys.data_ptr(),backing.data_ptr(),values.data_ptr(),found.data_ptr(),request_scores.data_ptr(),native_initial_timestep+step+1,cpu_output.data_ptr())==0,lib.hkv_error()
                elif args.return_mode=="overlap":
                    assert lib.epoch_readthrough_return(cache,active_keys.numel(),active_keys.data_ptr(),backing.data_ptr(),values.data_ptr(),found.data_ptr(),request_scores.data_ptr(),cpu_output.data_ptr())==0,lib.hkv_error()
                else:
                    assert lib.epoch_readthrough(
                        cache, active_keys.numel(), active_keys.data_ptr(), backing.data_ptr(),
                        values.data_ptr(), found.data_ptr(), request_scores.data_ptr(),
                    ) == 0, lib.hkv_error()
                if args.dedup:
                    gpu_result = values[:active_keys.numel()].index_select(0, inverse)
                    found_for_request = found[:active_keys.numel()].index_select(0, inverse)
                else:
                    gpu_result = values
                    found_for_request = found
            check_full_gpu_layout(gpu_result, n, dim)
            if args.dependent_compute:
                dependent_gpu = gpu_result.mul(0.5).add(1)
            result = cpu_output if args.return_mode!="serial" else (cpu_output.copy_(gpu_result,non_blocking=args.output_memory=="pinned") if cpu_output is not None else gpu_result.cpu())
            if args.dependent_compute:
                dependent_result = dependent_gpu.cpu()
            if args.return_mode!="constant":torch.cuda.synchronize()
            service_s = time.perf_counter() - start
            if args.dual and step == 0:
                note_dual_pool("after_first_service_before_audit", pool_state())
            print(f"phase=service_end step={step}", file=sys.stderr, flush=True)
            diag_phase_ms = None
            if diagnostic_phases:
                diag_values = (ctypes.c_double * len(diag_names))()
                assert lib.epoch_diag_last_phases(diag_values, len(diag_names)) == 0, lib.hkv_error()
                diag_phase_ms = dict(zip(diag_names, list(diag_values)))
            expected = cpu_keys[:, None] * dim + torch.arange(dim)[None, :]
            assert torch.equal(result.view(torch.int32), expected.float().view(torch.int32)), "bitwise complete output mismatch"
            if cpu_output is not None:
                assert result.data_ptr() == cpu_output.data_ptr(), "reused output must retain the original complete CPU buffer"
            if args.dual:
                # Outside service timing, independently verify the original
                # key order represented by the already-applied GPU inverse.
                restored_keys = active_keys.cpu().numpy()[inverse.cpu().numpy()]
                assert np.array_equal(restored_keys, cpu_keys.numpy()), "dual inverse does not reconstruct original request keys"
            if args.return_mode == "constant":
                assert bool((request_scores == native_initial_timestep + step + 1).all()), "incomplete prepared original-request score array"
            if args.dependent_compute:
                assert torch.equal(dependent_result, expected.float().mul(0.5).add(1)), "dependent output mismatch"
            if args.array_audit:
                logical_keys = cpu_keys.numpy()
                pre_call_hits = prior_mask[logical_keys]
                unique_missing_rows = int(np.unique(logical_keys[~pre_call_hits]).size)
                last_epoch[logical_keys] = native_initial_timestep + step + 1
                if args.arm == "tbe":
                    assert native.timestep == native_initial_timestep + step + 1
                    all_keys = native.lxu_cache_state.flatten().cpu().numpy()
                    all_scores = native.lxu_state.flatten().cpu().numpy()
                    valid = all_keys != -1
                    resident_keys, resident_scores = all_keys[valid], all_scores[valid]
                    misses = int(np.count_nonzero(~pre_call_hits))
                else:
                    observed_hits = found_for_request.cpu().numpy()
                    assert np.array_equal(observed_hits, pre_call_hits), "pre-call HKV hit mask mismatch"
                    misses = int(np.count_nonzero(~observed_hits))
                    lib.epoch_metadata_host.argtypes = [ptr, ctypes.POINTER(size), ctypes.POINTER(ptr), ctypes.POINTER(ptr)]
                    lib.epoch_metadata_host.restype = ctypes.c_int
                    count, host_keys, host_scores = size(), ptr(), ptr()
                    assert lib.epoch_metadata_host(cache, ctypes.byref(count), ctypes.byref(host_keys), ctypes.byref(host_scores)) == 0, lib.hkv_error()
                    if args.dual and step == 0:
                        note_dual_pool("after_first_audit", pool_state())
                        dual_pool_proof["first_observer_growth_bytes"] = (
                            dual_pool_proof["snapshots"]["after_first_audit"]["high"] -
                            dual_pool_proof["snapshots"]["after_first_service_before_audit"]["high"])
                        validate_dual_pool_proof(dual_pool_proof, dual_pool_proof["core_revision"])
                    assert count.value <= active_cap
                    resident_keys = np.ctypeslib.as_array(ctypes.cast(host_keys, ctypes.POINTER(ctypes.c_int64)), shape=(count.value,))
                    resident_scores = np.ctypeslib.as_array(ctypes.cast(host_scores, ctypes.POINTER(ctypes.c_int64)), shape=(count.value,))
                try:
                    current_mask, evicted = audit_residents_array(
                        resident_keys, resident_scores, last_epoch, prior_mask)
                except AssertionError as audit_error:
                    kk,counts=np.unique(resident_keys, return_counts=True)
                    diag=dict(step=step,prefill=step<args.prefill_steps,rows=len(resident_keys),distinct=len(kk),duplicate_keys=int(np.count_nonzero(counts>1)),max_copies=int(counts.max()),reason=str(audit_error))
                    if diag['duplicate_keys']:
                        bad=int(kk[counts>1][0])
                        diag.update(first_key=bad,requests_in_batch=int(np.count_nonzero(logical_keys==bad)),prior=bool(prior_mask[bad]),resident_scores=resident_scores[resident_keys==bad].tolist())
                    print("AUDIT_FAIL="+json.dumps(diag),file=sys.stderr,flush=True)
                    raise
                if step >= args.prefill_steps:
                    evictions += evicted
                prior_mask = current_mask
                checked_scores += len(resident_keys)
                occupancy = len(resident_keys)
            else:
                last_epoch.update((int(k), native_initial_timestep + step + 1) for k in cpu_keys)
                if args.arm == "tbe":
                    assert native.timestep == native_initial_timestep + step + 1, "native batch timestamp differs"
                    after = set(native.lxu_cache_state.cpu().flatten().tolist()) - {-1}
                    misses = sum(int(k) not in before for k in cpu_keys)
                    if step >= args.prefill_steps:
                        evictions += len(before - after)
                else:
                    misses = int((~found_for_request).sum())
                    count = lib.epoch_export(cache, ek.numel(), ek.data_ptr(), ev.data_ptr(), es.data_ptr())
                    after = set(ek[:count].cpu().tolist())
                    if step >= args.prefill_steps:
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
                occupancy = len(after)
            stats.append(dict(step=step, prefill=step < args.prefill_steps,
                              pre_call_occupancy=stats[-1]["occupancy"] if stats else 0,
                              requests=n, pre_call_misses=misses,
                              occupancy=occupancy, service_s=service_s,
                              backing_reset_s=reset_s, correct=True,
                              resident_set_evictions_lower_bound=int(evicted) if args.array_audit else None,
                              diagnostic_phase_ms=diag_phase_ms,
                              unique_pre_call_misses=unique_missing_rows if args.array_audit else None,
                              backing_gather_payload_bytes=(unique_missing_rows if args.dedup else misses) * dim * 4 if args.array_audit and args.arm == "hkv" else None,
                              physical_backing_transfer_bytes=None))
    measured = [s for s in stats if not s["prefill"]]
    assert evictions > 0 and sum(s["pre_call_misses"] for s in measured) > 0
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
    if args.common_condition:
        conditioning.update(pool_after=pool_state(), memory_after=memory_info(),
                            torch_all_phase_peak_reserved=max(conditioning["torch_warm_peak_reserved"], torch.cuda.max_memory_reserved()),
                            torch_all_phase_peak_allocated=max(conditioning["torch_warm_peak_allocated"], torch.cuda.max_memory_allocated()))
    if args.standalone:
        standalone_memory.update(pool_after=pool_state(), cuda_after=memory_info())
        if cache:
            current, peak = (size * 4)(), (size * 4)()
            lib.epoch_allocation_state.argtypes = [ptr, ctypes.POINTER(size), ctypes.POINTER(size)]
            lib.epoch_allocation_state.restype = ctypes.c_int
            assert lib.epoch_allocation_state(cache, current, peak) == 0
            standalone_memory.update(allocator_types=["Device", "Pinned", "Host", "Managed"], allocator_current=list(current), allocator_peak=list(peak))
    output = dict(
        common_conditioning=conditioning, process_id=os.getpid(), phase="AE1_batch_epoch_control", arm=args.arm, workload=args.workload,
        protocol_revision=("batch_epoch_v4_common_runtime_and_probes" if args.common_condition else "batch_epoch_v2_native_initial_offset"), native_initial_timestep=native_initial_timestep,
        resident_scores_checked=checked_scores, score_oracle_pass=True,
        score_policy=("batch_epoch_post_lookup_upsert_refresh_without_hit_preprotection" if args.dual else "batch_epoch_pre_admission_hit_refresh"),
        native_python_source_sha256=native_source_hash,
        seed=args.seed, independent_N=1, trace_sha256=trace_hash,
        main_trace_sha256=hashlib.sha256(traces[args.prefill_steps:]).hexdigest(),
        gpu_batch_dedup=args.dedup,
        requests=args.steps * n, cache_rows=tables * rows,
        tables=tables, vocabulary_per_table=vocab, cache_rows_per_table=rows,
        requests_per_table=batch, steps=args.steps,
        prefill_steps=args.prefill_steps,
        cache_payload_bytes=tables * rows * dim * 4,
        backing_bytes=backing.numel() * 4, backing_type="native TBE managed UVM",
        backing_reset="CPU prefetch before every batch; reset excluded from service",
        mirrored_allocations=("only active cache; HKV arm retains native managed backing after carrier deletion" if args.standalone else "native TBE and HKV cache allocated in every arm; one inactive"),
        standalone=args.standalone, dual=args.dual,
        dependent_compute=args.dependent_compute,
        dependent_scope=("native miss handling then GPU affine map; both complete CPU returns timed" if args.dependent_compute else None),
        resident_audit=("dense_numpy_exact_all_residents" if args.array_audit else "python_dictionary_exact_all_residents"),
        standalone_memory=standalone_memory,
        setup_torch_peak_reserved=setup_torch_peak_reserved,
        setup_torch_peak_allocated=setup_torch_peak_allocated,
        torch_peak_reserved=torch.cuda.max_memory_reserved(),
        torch_peak_allocated=torch.cuda.max_memory_allocated(),
        epoch_peak_bytes=lib.epoch_peak_bytes(cache) if cache else 0,
        service_phase_peak_rss_bytes=service_phase_peak_rss,
        process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        misses=sum(s["pre_call_misses"] for s in measured), evictions_lower_bound=evictions,
        service_s=sum(s["service_s"] for s in measured), stats=stats,
        native_class=native_class,
        torch=torch.__version__, fbgemm=importlib.metadata.version("fbgemm-gpu"),
        loaded_objects=loaded, source_sha256=digest(__file__), bridge_sha256=digest(path),
        formal_admissible=False,
        unresolved=["transient physical HBM/host peak not exhaustively bounded",
                    "32-way native vs 128-way HKV geometry and hash differ",
                    "native32-way vs HKV128-way hashes and equal-score admission/tie handling differ",
                    ("fixed original cache rows; run check_budget.py for declared service budget" if args.standalone else "mirrored control allocation/common conditioning is not standalone product provisioning")]
                   + (["dual native API lacks pre-admission assign_scores; hit protection order differs from TBE and single control"] if args.dual else []),
    )
    if cpu_output is not None:
        output["reuse_output"] = True
        output["core_tag"]=args.version
        output["path_tag"]=selected
        output["cpu_output_buffer_bytes"] = cpu_output.numel() * cpu_output.element_size()
    if cache:
        (lib.epoch_overlap_delete if args.return_mode!="serial" else lib.epoch_delete)(cache)
    output["return_mode"]=args.return_mode
    output["full_d2h_owner"]="native_readthrough" if args.return_mode!="serial" else ("Python copy_" if cpu_output is not None else "Python cpu()")
    output["output_memory"]=args.output_memory
    output["host_output_is_pinned"]=result.is_pinned()
    output["cpu_output_buffer_bytes"]=result.numel()*result.element_size()
    output["reuse_output"]=args.reuse_output
    output["evaluation_phase"]=os.environ["AE1_EVALUATION_PHASE"]
    output["candidate_core_revision"]=json.loads(pathlib.Path(os.environ["AE1_BUILD_JSON"]).read_text())["core_revision"]
    output["native_tbe_query"]=args.arm=="tbe"
    output["candidate_option_requests"]=compiled_option_requests
    output["gpu_output_layout"]={"shape":list(gpu_result.shape), "stride":list(gpu_result.stride()),
        "dtype":str(gpu_result.dtype), "device":str(gpu_result.device)}
    output["cpu_output_layout"]={"shape":list(result.shape), "stride":list(result.stride()),
        "dtype":str(result.dtype), "device":str(result.device)}
    output["ordinary_hkv_find_called"]=args.arm=="hkv" and args.return_mode=="serial"
    output["cuco_specialization_execution_verified"]=False
    output["applicability_record"]={"table_mode":"memory" if args.dual else "throughput",
        "stream":"default", "dimension":dim, "capacity":tables*rows,
        "ordinary_find_route":"bypassed_by_C8_fusion" if args.return_mode=="constant" else ("dual_native" if args.dual else "single_native" if args.arm=="hkv" else "not_HKV_TBE_query"),
        "specialized_dispatch":"not_inferred_from_request_flags; final predicate/launch evidence required"}
    output["pre_call_mask_source"]="prior_resident_set" if args.arm=="tbe" else "native_found_mask"
    output["torch_allocator_backend"] = allocator_backend
    output["torch_allocator_environment"] = allocator_environment
    output["logical_cuda_device"] = logical_cuda_device
    output["dual_pool_proof"] = dual_pool_proof
    output["python_debug"]=__debug__
    output["bitwise_full_return_pass"]=True
    output["bitwise_negative_control_pass"]=True
    output["optimization_tag"]=os.environ.get("HKV_TAG")
    output["diagnostic_instrumented"]=diagnostic_phases
    output["gpu_uuid"]=str(torch.cuda.get_device_properties(0).uuid)
    print(json.dumps(output), flush=True)


if __name__ == "__main__":
    main()
