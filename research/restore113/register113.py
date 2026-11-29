from common113 import *
import subprocess
R=B/'mqft_restore112_20261129';reg=read(B/'mqft_restore86_20261127'/'REGISTRATION.json')
src={}
for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(B/'mqft_restore69_20261126'/f)==sha(R/f)
assert sha(S/'mqft_pulse74')==reg['pulse_binary_sha'];assert all(sha(B/v['path'])==v['sha256'] for v in reg['weights'].values())
rows=[]
for role in ['old','r110','r111','fresh']:
 a=read(pin(112,f'TOPOLOGY_{role}112.json',src))['raw_receipts'];seen=set()
 for r in a:
  k=(r['group'],r['family'],r['core'],r.get('budget',128))
  if role=='fresh' or k not in seen:rows.append(dict(**r,role=role));seen.add(k)
counts=collections.Counter(x['role'] for x in rows)
dump(S/'REGISTRATION.json',dict(authority='RESTORE69',parent='0daf4cd141818f85e05e8606f5409638d80eb9db',parent_dag_sha=sha(R/'DAG.json'),contract_sha=sha(S/'THEORY_REGISTERED113.md'),rows=rows,counts=dict(counts),weights=reg['weights'],pulse_binary_sha=reg['pulse_binary_sha'],source_hashes=src,sort_sha=sha(S/'sort113'),sort_source_sha=sha(S/'sort113.rs'),rustc=subprocess.check_output(['rustc','--version'],text=True).strip(),scope='Historical conditional replay; no new native histories. R112 B128 rep0 g0/g3 clock16,64 exact one-wave counterfactual law.'))
print('REGISTER',counts,len(rows),sum(r.get('budget',128) for r in rows),flush=True)
