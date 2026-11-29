from common117 import *
R=B/'mqft_restore116_20261129';src={}
for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(B/'mqft_restore69_20261126'/f)==sha(R/f)
a=read(pin(81,'AUDIT81.json',src));reg=read(pin(81,'REGISTRATION.json',src));assert sha(S/'instrument81.py')==sha(pin(81,'instrument81.py',src))
q=read(pin(116,'AUDIT_L21_116.json',src));p=read(pin(116,'INDEPENDENT116.json',src))
m=read(B/'mqft_restore101_20261129'/'RUN_MANIFEST101.json')['prior_raw_receipts']
phase=[x for x in a['raw_receipts'] if x['rep']==0 and x['arm'] in [0,1]]
clock=[x for x in q['raw_receipts'] if x['budget']==412 and x['beta_index']==1 and x['h']!=0]
assert len(phase)==144 and len(clock)==32
assert all(m[x['path']]==x['sha256'] for x in phase) and all(p['raw_receipts'][x['path']]==x['sha256'] for x in clock)
for f,h in reg['weights'].items():assert sha(B/h['path'])==h['sha256'];src[h['path']]=h['sha256']
for f,h in reg['external']['files'].items():
 q=B/'mqft_restore39_20261125/repo/.external/rapfi'/f;assert sha(q)==h;src[str(q.relative_to(B))]=h
for f,k in [('mqft_phase81','phase_binary_sha'),('phase81.patch','phase_patch_sha')]:
 q=B/'mqft_restore81_20261127'/f
 assert sha(q)==reg[k];src[str(q.relative_to(B))]=reg[k]
dump(S/'REGISTRATION.json',dict(authority='RESTORE69',parent='c22993c690a64ea1d6da561d4d0f1f2cc94ad0d9',parent_dag_sha=sha(R/'DAG.json'),contract_sha=sha(S/'THEORY_REGISTERED117.md'),phase_rows=phase,clock_rows=clock,source_hashes=src,scope='Q43 frozen coherent record/action software calibration; L44 declared regenerative actual native replay clocks.'))
print('REGISTER',len(phase),len(clock),flush=True)
