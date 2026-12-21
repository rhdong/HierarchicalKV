#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
: "${root:?set the authorized lease-scoped runtime root}"
cd "$root"
export PATH="$root/cuda/bin:$PATH"
export LD_LIBRARY_PATH="$root/cuda/lib64:${LD_LIBRARY_PATH:-}"
export TMPDIR="$root/tmp" CUDA_CACHE_PATH="$root/cache/cuda"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH"
out="$root/results/lowload-audited"
mkdir "$out"
export LOWLOAD_OUT="$out"
test -z "$(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader -lms 100 > "$out/process-gpus.csv" 2> "$out/process-gpus.stderr" &
lowload_sampler_pid=$!
trap 'kill "$lowload_sampler_pid" 2>/dev/null || true; wait "$lowload_sampler_pid" 2>/dev/null || true' EXIT
python3 - <<'PY'
from pathlib import Path
import hashlib,json,os,signal,subprocess,time
p=Path(".").resolve();out=Path(os.environ["LOWLOAD_OUT"]);records=[]
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
inputs=json.loads((p/"source-sha256.json").read_text())
benchmark=json.loads((p/"benchmark-sources.sha256.json").read_text())
for name,expected in benchmark.items():
    assert name not in inputs or inputs[name]==expected,("conflicting input manifests",name)
    inputs[name]=expected
for name,expected in inputs.items(): assert sha(p/name)==expected,name
versions=json.loads((p/"final-native/versions.json").read_text())
assert sha(p/"perf/lookup.cu")==inputs["perf/lookup.cu"]
audit_manifest=json.loads((p/"micro-audit/source-manifest.json").read_text())
assert inputs["perf/lookup.cu"]==audit_manifest["original_source_sha256"]
audited_sha=sha(p/"micro-audit/audited-lookup.cu")
assert audited_sha==audit_manifest["audited_source_sha256"]
assert sha(p/"perf/fig3")==inputs["perf/fig3"]=="7042b233ec9010d19ceb509dbcdeeef999a09c45da3bafcac4ed44b626dacd61"
bins=[p/f"perf-audited/{arm}-d{d}-c{c}" for d,c in [(8,8388608),(16,8388608),(32,8388608),(64,8388608),(32,134217728)] for arm in ["base","candidate"]]+[p/"perf/fig3"]
identity={str(f.relative_to(p)):sha(f) for f in bins}
(out/"identity.json").write_text(json.dumps(dict(
    baseline_revision="1bc7657b9f25a23c0b460513e943e89f30f2481d",
    candidate_revision=versions["combined"],
    lookup_source_sha256=inputs["perf/lookup.cu"],audited_source_sha256=audited_sha,
    audit_schema="resident_snapshot_v1",elf_sha256=identity,
    boundary="GPU lookup plus full-value gather when required; original audit/state/hash unchanged",
    environment={k:os.environ.get(k) for k in ["CUDA_VISIBLE_DEVICES","CUDA_DEVICE_ORDER"]}),indent=2)+"\n")
def cell(profile,dim,capacity,level,seed,arm):
    binary=p/("perf/fig3" if arm=="cuco" else f"perf-audited/{'base' if arm=='base' else 'candidate'}-d{dim}-c{capacity}")
    argv=[str(binary),str(level),str(seed)]+([] if arm in ["base","cuco"] else [arm[-1]])
    name=f"{profile}-d{dim}-c{capacity}-l{level}-s{seed}-{arm}"
    r=dict(name=name,profile=profile,dimension=dim,capacity=capacity,level=level,seed=seed,
        arm=arm,argv=argv,elf_sha256=sha(binary),started_unix=time.time())
    with (out/(name+".stdout")).open("w") as so,(out/(name+".stderr")).open("w") as se:
        child=subprocess.Popen(argv,stdout=so,stderr=se,start_new_session=True)
        r["process_id"]=child.pid
        try: status=child.wait(timeout=int(os.environ.get("LOWLOAD_CELL_TIMEOUT_S","1200")))
        except subprocess.TimeoutExpired:
            try: os.killpg(child.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            child.wait();status=124
    r.update(exit=status,finished_unix=time.time())
    records.append(r);(out/"commands.json").write_text(json.dumps(records,indent=2)+"\n")
for seed in range(12345,12348):
    arms=["base","candidate0","candidate1"];k=(seed-12345)%len(arms);arms=arms[k:]+arms[:k]
    for dim in [8,16,32,64]:
        for level in [25,75]:
            for arm in arms: cell("regression",dim,8388608,level,seed,arm)
for seed in range(12345,12350):
    arms=["base","candidate0","candidate2","cuco"];k=(seed-12345)%len(arms);arms=arms[k:]+arms[:k]
    for arm in arms: cell("target",32,134217728,25,seed,arm)
for name,expected in identity.items(): assert sha(p/name)==expected,("ELF changed",name)
PY
kill "$lowload_sampler_pid" 2>/dev/null || true
wait "$lowload_sampler_pid" 2>/dev/null || true
trap - EXIT
python3 - <<'PY'
from pathlib import Path
import json,math,os
p=Path(os.environ["LOWLOAD_OUT"])
records=json.loads((p/"commands.json").read_text())
identity=json.loads((p/"identity.json").read_text())
source_sha=identity["audited_source_sha256"]
B=1<<20
rows=[];errors=[]
assert len(records)==92 and len({r["process_id"] for r in records})==92
gpu_lines=(p/"process-gpus.csv").read_text().splitlines()
for r in records:
    state=[];find=[];meta=[];last=[];post=[];issue=None
    try:
        raw=(p/(r["name"]+".stdout")).read_text().splitlines()
        lines=[line.split(",") for line in raw if not line.startswith("POST_AUDIT,")]
        state=[x for x in lines if x[0]=="STATE"]
        find=[x for x in lines if x[0]=="FIND"]
        meta=[x for x in lines if x[0]=="META"]
        last=[x for x in lines if x[0]=="LAST"]
        post=[json.loads(line.split(",",1)[1]) for line in raw if line.startswith("POST_AUDIT,")]
        assert r["exit"]==0 and len(state)==1 and len(state[0])==8 and len(find)==5 and len(last)==1
        kind,level,seed,slots,requested,pre_count,post_count=map(int,state[0][1:])
        expected_rows=r["capacity"]*r["level"]//100
        assert (kind,level,seed)==(3 if r["arm"]=="cuco" else 4,r["level"],r["seed"])
        assert requested==expected_rows and slots>=requested
        assert 0<=pre_count<=requested-B and pre_count<=post_count<=requested and post_count>0
        assert [int(x[1]) for x in find]==list(range(3,8)) and len({x[2] for x in find})==1
        assert all(len(x)==6 and 0<=int(x[3])<=B and math.isfinite(float(x[4]))
                   and float(x[4])>0 and math.isfinite(float(x[5])) and float(x[5])>=0 for x in find)
        assert len(last[0])==2 and 0<=int(last[0][1])<=B
        if r["profile"]=="target":
            assert r["level"]==25 and requested==r["capacity"]//4
            assert pre_count==requested-B and post_count==requested
            assert int(last[0][1])==B and all(int(x[3])==B for x in find)
        if r["arm"].startswith("candidate"):
            assert len(meta)==1 and meta[0][1:]==(["1","8388608"] if r["arm"]=="candidate2" else ["0","0"])
        if r["arm"]=="cuco":
            # Frozen true control remains unchanged; all measured requests must
            # hit, making its original complete-vector GPU audit unconditional.
            assert r["profile"]=="target" and r["level"]==25 and not post
            assert pre_count==requested-B and post_count==requested
            assert int(last[0][1])==B and all(int(x[3])==B for x in find)
        else:
            assert slots==r["capacity"] and len(post)==1
            a=post[0]
            fixed=dict(schema="resident_snapshot_v1",source_sha256=source_sha,kind=4,
                mode=0 if r["arm"]=="base" else int(r["arm"][-1]),level=r["level"],seed=r["seed"],
                capacity=r["capacity"],dimension=r["dimension"],rows=requested,post_count=post_count,
                export_count=post_count,export_overflow=0,checked_mask_rows=B,
                checked_value_components=B*r["dimension"],query_hash=int(find[0][2]))
            assert all(a.get(k)==v for k,v in fixed.items()),"POST_AUDIT source/geometry/count binding"
            assert all(a.get(k) is True for k in ["resident_keys_unique","resident_keys_in_inserted_range",
                "complete_mask_pass","bitwise_value_pass","miss_components_are_original_zero"])
            assert type(a["expected_hits"]) is int and 0<=a["expected_hits"]<=B
            assert type(a["expected_last_hits"]) is int and 0<=a["expected_last_hits"]<=B
            assert a["last_gpu_hits"]==a["expected_last_hits"]==int(last[0][1])
            assert type(a["loop_hits"]) is list and len(a["loop_hits"])==8
            assert all(type(h) is int and h==a["expected_hits"] for h in a["loop_hits"])
            assert all(int(x[3])==a["expected_hits"] for x in find)
        uuids={line.split(",")[1].strip() for line in gpu_lines
               if len(line.split(","))>=2 and line.split(",")[0].strip()==str(r["process_id"])}
        assert len(uuids)==1,"actual process UUID binding"
        ok=True
    except (AssertionError,ValueError,KeyError,IndexError,TypeError) as e:
        ok=False;issue=str(e);uuids=set()
    rows.append(dict(**r,source_audit_and_output_records_complete=ok,
        audit_error=issue,gpu_uuid=next(iter(uuids)) if len(uuids)==1 else None,
        state=state,metadata=meta,last_batch=last,find=find,post_audit=post,
        independent_valid_process_sample=int(ok),
        planned_independent_group_N=3 if r["profile"]=="regression" else 5,
        inner_event_samples_are_not_independent_N=True))
    if not ok: errors.append(r["name"])
for key in {(r["profile"],r["dimension"],r["capacity"],r["level"],r["seed"]) for r in rows}:
    paired=[r for r in rows if (r["profile"],r["dimension"],r["capacity"],r["level"],r["seed"])==key]
    if len({x[2] for r in paired for x in r["find"]})!=1:
        errors.append("paired-query-hash:"+str(key))
    hkv=[r for r in paired if r["arm"]!="cuco" and r["source_audit_and_output_records_complete"]]
    if len({(int(r["state"][0][6]),int(r["state"][0][7])) for r in hkv})!=1:
        errors.append("paired-HKV-pre-post-cardinality:"+str(key))
if len({r["gpu_uuid"] for r in rows if r["gpu_uuid"]})!=1:
    errors.append("different physical GPUs")
(p/"records.json").write_text(json.dumps(rows,indent=2)+"\n")
(p/"checks.json").write_text(json.dumps(dict(processes=92,failed_cells=errors,
    all_cells_complete=not errors,audited_source_sha256=source_sha,
    audit_schema="resident_snapshot_v1",all_HKV_cells_require_complete_POST_AUDIT=True,
    frozen_cuco_requires_exact_25pct_state_and_all_B_hits=True,
    metadata_requires_actual_META_1=True,ranking_produced=False),indent=2)+"\n")
if errors: raise SystemExit(1)
PY
