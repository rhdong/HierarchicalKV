#!/usr/bin/env python3
"""Small stdlib-only source-integrity check; never imports Torch or runs GPU code."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def tree(path):
    return ast.parse(Path(path).read_text())


def main_body(path):
    return next(n.body for n in tree(path).body if isinstance(n, ast.FunctionDef) and n.name == "main")


def assigns(node, name):
    return isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)


def interval(nodes, first, last):
    start = next(i for i, n in enumerate(nodes) if assigns(n, first))
    end = next(i for i, n in enumerate(nodes) if assigns(n, last))
    return [ast.dump(n) for n in nodes[start:end + 1]]


def timed_block(path):
    loop = next(n for n in ast.walk(tree(path)) if isinstance(n, ast.For)
                and any(assigns(s, "service_s") for s in n.body))
    return interval(loop.body, "start", "service_s")


def timed_block_without_layout_guards(path):
    module = tree(path)
    names = {"check_inverse_layout", "check_full_gpu_layout"}
    for function in (n for n in module.body if isinstance(n, ast.FunctionDef) and n.name in names):
        for call in (n for n in ast.walk(function) if isinstance(n, ast.Call)):
            assert ((isinstance(call.func, ast.Name) and call.func.id == "tuple")
                    or (isinstance(call.func, ast.Attribute) and call.func.attr == "stride"
                        and not call.args and not call.keywords)), "timed layout guards must inspect descriptors only"
    calls = [n for n in ast.walk(module) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
             and isinstance(n.value.func, ast.Name) and n.value.func.id in names]
    assert Counter(n.value.func.id for n in calls) == Counter({name: 1 for name in names})
    original_loop = next(n for n in ast.walk(module) if isinstance(n, ast.For)
                         and any(assigns(s, "service_s") for s in n.body))
    start = next(n for n in original_loop.body if assigns(n, "start"))
    full_copy = next(n for n in original_loop.body if assigns(n, "result"))
    assert all(start.lineno < call.lineno < full_copy.lineno for call in calls), "descriptor guards must precede the full CPU copy"

    class OnlyLayoutMetadata(ast.NodeTransformer):
        def visit_Expr(self, node):
            if (isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                    and node.value.func.id in names):
                return None
            return self.generic_visit(node)

    module = OnlyLayoutMetadata().visit(module)
    loop = next(n for n in ast.walk(module) if isinstance(n, ast.For)
                and any(assigns(s, "service_s") for s in n.body))
    return interval(loop.body, "start", "service_s")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream-uniform", type=Path, required=True)
    p.add_argument("--revision-root", type=Path, required=True)
    a = p.parse_args()
    origins = json.loads((HERE / "upstream-sources.json").read_text())
    sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    parsed = 0
    for f in HERE.rglob("*.py"):
        tree(f)
        parsed += 1
    for name, expected in origins["uniform_files"].items():
        assert sha(a.upstream_uniform / name) == expected, ("upstream changed", name)
        if name.endswith((".cu", ".cuh", ".cpp", ".inc")) and name != "epoch_bridge.cu":
            assert sha(HERE / name) == expected, ("CUDA/kernel/oracle source changed", name)
    old = (a.upstream_uniform / "epoch_bridge.cu").read_text()
    expected_bridge = old.replace(
        "t.insert_or_assign(n, keys, out, scores, 0, false);",
        "t.insert_or_assign(n, keys, out, scores, 0, cache.dual);")
    expected_bridge = expected_bridge.replace('#include "hkv_bridge.cu"',
        '#include "hkv_bridge.cu"\n#ifdef AE1_CANDIDATE_OPTIONS\n#include "candidate_options_manifest.h"\n#endif')
    expected_bridge = expected_bridge.replace("    o.api_lock = true;",
        '    o.api_lock = true;\n#ifdef AE1_CANDIDATE_OPTIONS\n#include "candidate_options.inc"\n#endif')
    expected_bridge = expected_bridge.replace('extern "C" {',
        'extern "C" {\nconst char* epoch_candidate_options_json() {\n#ifdef AE1_CANDIDATE_OPTIONS\n'
        '  return AE1_CANDIDATE_OPTIONS_JSON;\n#else\n  return "{}";\n#endif\n}')
    assert (HERE / "epoch_bridge.cu").read_text() == expected_bridge
    assert sha(HERE / "native-budget-protocol.json") == origins["budget_protocol_sha256"]
    # These are eligibility guards, not numeric, score, mask or return assertions.
    removable = {
        "compare_hkv.py": [
            "args.arm=='hkv' and args.array_audit and not args.dual and args.standalone",
            "args.reuse_output and not args.common_condition and not args.dependent_compute",
            "not args.dedup", "args.workload == 'uniform'",
            "args.workload in ('uniform','zipf')"],
        "compare_hugectr.py": ["a.workload == 'uniform'"]}
    assertion_summary = {}
    for name, expressions in removable.items():
        allowed = Counter(ast.dump(ast.parse(s, mode="eval").body) for s in expressions)
        old_asserts = [n for n in ast.walk(tree(a.upstream_uniform / name)) if isinstance(n, ast.Assert)]
        remaining = Counter(ast.dump(n) for n in ast.walk(tree(HERE / name)) if isinstance(n, ast.Assert))
        preserved = 0
        for node in old_asserts:
            if allowed[ast.dump(node.test)]:
                allowed[ast.dump(node.test)] -= 1
            else:
                key = ast.dump(node)
                assert remaining[key] > 0, ("numeric/mask/score assertion removed", name, ast.unparse(node))
                remaining[key] -= 1
                preserved += 1
        assert not any(allowed.values()), ("scope guard inventory changed", name)
        actual = (timed_block_without_layout_guards(HERE / name) if name == "compare_hkv.py"
                  else timed_block(HERE / name))
        assert actual == timed_block(a.upstream_uniform / name), ("original timed operations/boundaries changed", name)
        assertion_summary[name] = dict(preserved=preserved, explicitly_generalized_scope_guards=len(expressions))
    assert interval(main_body(HERE / "compare_hkv.py"), "rng", "trace_hash") == interval(
        main_body(a.revision_root / "ae1_batch_epoch.py"), "rng", "trace_hash"), "old logical trace/RNG sequence changed"
    assert json.loads((HERE / "manifest.json").read_text())["reviewed_core_revision"] is None
    # Allocator evidence is queried in each actual service child, never inferred
    # from a proposed environment string or changed by this diagnostic.
    for name in ("compare_hkv.py", "compare_hugectr.py"):
        source = (HERE / name).read_text()
        assert source.count("torch.cuda.memory.get_allocator_backend()") == 1
        assert 'if allocator_backend != "native":' in source
        assert 'output["torch_allocator_backend"] = allocator_backend' in source
        assert 'output["torch_allocator_environment"] = allocator_environment' in source
        assert "change_current_allocator(" not in source and "use_mem_pool(" not in source
        for node in ast.walk(tree(HERE / name)):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Subscript) and ast.unparse(target.value) == "os.environ":
                        assert "PYTORCH" not in ast.unparse(target), "do not silently switch allocator environment"
    driver_tree = tree(HERE / "compare_hkv.py")
    service_loop = next(n for n in ast.walk(driver_tree) if isinstance(n, ast.For)
                        and any(assigns(s, "service_s") for s in n.body))
    end_index = next(i for i, node in enumerate(service_loop.body) if assigns(node, "service_s"))
    after_timer = service_loop.body[end_index + 1]
    assert isinstance(after_timer, ast.If)
    immediate_call = after_timer.body[0].value
    assert isinstance(immediate_call, ast.Call) and isinstance(immediate_call.func, ast.Name)
    assert immediate_call.func.id == "note_dual_pool"
    assert immediate_call.args[0].value == "after_first_service_before_audit"
    assert ast.unparse(immediate_call.args[1]) == "pool_state()"
    phase_calls = [n for n in ast.walk(driver_tree) if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Name) and n.func.id == "note_dual_pool"]
    phases = {n.args[0].value: n for n in phase_calls}
    assert set(phases) == {"setup", "after_first_service_before_audit", "after_first_audit"} and len(phase_calls) == 3
    assert phases["setup"].lineno < service_loop.lineno
    assert ast.unparse(phases["setup"].args[1]) == "standalone_memory['pool_before']"
    observer_positions = []
    for parent in ast.walk(driver_tree):
        for nodes in (getattr(parent, "body", None), getattr(parent, "orelse", None)):
            if not isinstance(nodes, list):
                continue
            for index, node in enumerate(nodes[:-1]):
                if isinstance(node, ast.Assert) and any(
                    isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "epoch_metadata_host" for call in ast.walk(node)):
                    observer_positions.append((node, nodes[index + 1]))
    assert len(observer_positions) == 1
    observer, immediately_after_observer = observer_positions[0]
    assert phases["after_first_service_before_audit"].lineno < observer.lineno
    assert phases["after_first_audit"] in list(ast.walk(immediately_after_observer))
    # Pure byte-counter/source-contract truth table only, not an observed pool.
    domain_tree = tree(HERE / "domain.py")
    keep = {"DUAL_POOL_SOURCE_REVIEWS", "DUAL_POOL_STAGES"}
    definitions = [node for node in domain_tree.body if
        (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in keep for t in node.targets))
        or (isinstance(node, ast.FunctionDef) and node.name in
            ("validate_dual_pool_snapshot", "validate_dual_pool_proof"))]
    proof_namespace = {}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), "pure-pool-proof-validator", "exec"), proof_namespace)
    rejected = 0
    reviews = proof_namespace["DUAL_POOL_SOURCE_REVIEWS"]
    for revision, contract in reviews.items():
        assert contract["core_revision"] == revision
        review = HERE.parent / Path(contract["reference"]).name
        assert review.is_file() and sha(review) == contract["sha256"], "source review changed; refresh the exact contract"
        good = dict(schema=1, process_id=123, arm="dual", core_revision=contract["core_revision"],
            source_review=contract, torch_allocator_backend="native", logical_cuda_device=0,
            first_service_step=0, capture_order=list(proof_namespace["DUAL_POOL_STAGES"]),
            snapshots=dict(setup=dict(reserved=0, used=0, high=0),
                after_first_service_before_audit=dict(reserved=0, used=0, high=0),
                after_first_audit=dict(reserved=32 * 2**20, used=4096, high=32 * 2**20)),
            first_observer_growth_bytes=32 * 2**20)
        proof_namespace["validate_dual_pool_proof"](good, contract["core_revision"])
        for mode in range(8):
            bad = json.loads(json.dumps(good))
            if mode == 0: bad["snapshots"]["setup"]["high"] = 1
            elif mode == 1: bad["snapshots"]["after_first_service_before_audit"].update(reserved=1, high=1)
            elif mode == 2: bad["snapshots"]["after_first_audit"].update(reserved=0, used=0, high=0)
            elif mode == 3: bad["snapshots"]["after_first_audit"].update(reserved=64 * 2**20, high=64 * 2**20)
            elif mode == 4: bad["torch_allocator_backend"] = "cudaMallocAsync"
            elif mode == 5: del bad["snapshots"]["setup"]
            elif mode == 6: bad["core_revision"] = "b" * 40
            else: bad["capture_order"].reverse()
            try:
                proof_namespace["validate_dual_pool_proof"](bad, contract["core_revision"])
            except ValueError:
                rejected += 1
    assert rejected == 8 * len(reviews), "invalid or unproven pool attribution was admitted"
    # Evaluate only the pure command constructor's AST, never the runner or a
    # Torch driver. This catches broken backend plumbing without GPU execution.
    function = next(n for n in tree(HERE / "run.py").body
                    if isinstance(n, ast.FunctionDef) and n.name == "command_for")
    matched_native = next(ast.literal_eval(n.value) for n in tree(HERE / "run.py").body
                          if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name)
                              and t.id == "MATCHED_NATIVE" for t in n.targets))
    namespace = dict(HERE=HERE, MATCHED_NATIVE=matched_native)
    exec(compile(ast.Module(body=[function], type_ignores=[]), "command-construction-only", "exec"), namespace)
    protocol = json.loads((HERE / "native-budget-protocol.json").read_text())
    arms = ("single", "dual", "tbe", "huge-overlap", "huge-serial",
            "huge-common-serial", "single-baseline", "single-core", "single-core-pinned", "single-core-optin",
            "dual-pinned", "tbe-pinned")
    identity = dict(core_revision="a" * 40, baseline_revision="b" * 40)
    planned = 0
    for budget in protocol["budgets"]:
        for arm in arms:
            fixed = None
            for workload in protocol["workload"]:
                for seed in protocol["seeds"]:
                    cmd, env, backend = namespace["command_for"](
                        arm, workload, seed, budget, identity, Path("/not-executed"), "python-not-executed")
                    assert cmd[cmd.index("--cache-rows") + 1] == str(budget["cache_rows_per_table"][backend])
                    assert ("--dedup" in cmd) == (arm in ("dual", "dual-pinned"))
                    assert ("--dual" in cmd) == (arm in ("dual", "dual-pinned"))
                    if arm in ("tbe", "tbe-pinned", "dual", "dual-pinned"):
                        matched = arm.endswith("-pinned")
                        assert ("--reuse-output" in cmd) == matched
                        assert cmd[cmd.index("--output-memory") + 1] == ("pinned" if matched else "pageable")
                        assert cmd[cmd.index("--return-mode") + 1] == "serial"
                        if arm.startswith("tbe"):
                            assert cmd[2] == "tbe", "the matched TBE control must actually query native TBE"
                    assert cmd[cmd.index("--steps") + 1] == "64"
                    normal = ["<workload>" if t == workload else "<seed>" if t == str(seed) else t for t in cmd]
                    if fixed is None:
                        fixed = normal, env
                    assert (normal, env) == fixed, "workload/seed changed backend configuration"
                    planned += 1
    # Compile syntax only; no imports, generated bytecode, native compiler, or test execution.
    print(json.dumps(dict(static_only=True, qualified=False, parsed_python_files=parsed,
        assertions=assertion_summary, original_timed_operations_and_boundaries_retained=True,
        descriptor_layout_guards_before_full_copy=True,
        original_general_trace_generator_equal=True, frozen_budget_protocol_equal=True,
        unchanged_cuda_and_cpp_oracles=True, pure_cli_constructions=planned,
        actual_allocator_backend_query_required=True, three_pool_phases_untimed_and_ordered=True,
        pure_pool_proof_negative_controls_rejected=rejected, runtime_pool_observed=False,
        no_workload_oracle_configuration=True), indent=2))


if __name__ == "__main__":
    main()
