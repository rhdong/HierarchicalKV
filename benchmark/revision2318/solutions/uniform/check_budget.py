"""Admission for the predeclared cache-service budget; no raw-result rewriting."""
import json,sys,pathlib
p=pathlib.Path(sys.argv[1]);budget=int(sys.argv[2])*2**20;backend=sys.argv[3];x=json.loads(p.read_text());MiB=2**20
if backend=='hugectr':
 assert x['arm']=='hugectr' and x['full_returns_and_native_masks_verified']
 body=x['torch_peak_reserved']+x['requested_device_bytes']+2*MiB;audit_pool=0
else:
 assert x['score_oracle_pass'] and x['standalone']
 if backend=='tbe':
  assert x['arm']=='tbe';body=x['torch_peak_reserved']+2*MiB;audit_pool=0
 else:
  assert x['arm']=='hkv' and x['dual']==(backend=='dual')
  memory=x['standalone_memory'];actual_pool=memory['pool_after']['high']
  # Pinned-core dual find/upsert does not request this pool. Source plus the
  # N1 CUDA trace attributes its first use to MetadataAudit -> CUB size check.
  audit_pool=actual_pool if backend=='dual' else 0
  body=x['torch_peak_reserved']+memory['allocator_current'][0]+actual_pool-audit_pool+2*MiB
charge=max(body,x['setup_torch_peak_reserved']+2*MiB)
assert charge<=budget,('working budget violation',charge,budget)
assert audit_pool<=32*MiB,('observer allowance exceeded',audit_pool)
assert x['service_phase_peak_rss_bytes']<=8*2**30,('host budget violation',x['service_phase_peak_rss_bytes'])
measured=[s for s in x['stats'] if not s['prefill']];assert len(measured)>0
assert x['misses']>0 and x['evictions_lower_bound']>0
assert all(s['pre_call_misses']>0 for s in measured[-min(8,len(measured)):])
assert sum(s['resident_set_evictions_lower_bound'] for s in measured[-min(8,len(measured)):])>0
print(json.dumps({'admitted_scope':'complete cache service under configured cache/metadata/workspace budget; not universal or optimal product ranking','backend':backend,'working_charge_bytes':charge,'working_budget_bytes':budget,'observer_pool_bytes':audit_pool,'observer_pool_allowance_bytes':32*MiB,'host_peak_rss_bytes':x['service_phase_peak_rss_bytes'],'host_budget_bytes':8*2**30,'main_trace_sha256':x['main_trace_sha256'],'independent_N':1}))
