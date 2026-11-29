from common114 import *
import subprocess,csv
R=B/'mqft_restore113_20261129';p=B/'mqft_restore87_20261128';reg=read(B/'mqft_restore86_20261127'/'REGISTRATION.json');src={}
assert sha(S/'mqft_pulse74')==reg['pulse_binary_sha']
assert all(sha(B/v['path'])==v['sha256'] for v in reg['weights'].values())
for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(B/'mqft_restore69_20261126'/f)==sha(R/f)
rows=[]
for L in [13,15,17,19,21]:
 a=read(pin(87,f'AUDIT_L{L}.json',src));pin(87,f'OBS_L{L}.npz',src)
 q=[dict(**v,L=L) for v in a['raw_receipts'] if v['cohort']==2];assert len(q)==160;rows+=q
assert len(rows)==800
# Full legal nonwinning alternating-colour stripe board, 41 black/40 white.
b=np.array([1+int((x+2*y)%4>=2) for y in range(9) for x in range(9)],np.int8)
assert np.bincount(b).tolist()==[0,41,40] and not any(win(b,a) for a in range(81))
# Same player to move (white), 79 or77 occupied; remove one/two of each colour.
rng=np.random.default_rng(1140001);roots=[]
for k in [2,4]:
 holes=sorted(np.r_[rng.choice(np.flatnonzero(b==1),k//2,replace=False),rng.choice(np.flatnonzero(b==2),k//2,replace=False)].tolist())
 black=[a for a in np.flatnonzero(b==1).tolist() if a not in holes];white=[a for a in np.flatnonzero(b==2).tolist() if a not in holes];assert len(black)==len(white)+1
 m=[a for pair in zip(black[:-1],white) for a in pair]+black[-1:];assert len(m)==81-k and not any(win(board(m[:j+1]),a) for j,a in enumerate(m))
 roots.append(dict(core=len(roots),moves=m,legal=holes,orbit=orbit(board(m)).hex()))
dump(S/'plans/roots.json',[r['moves'] for r in roots])
v=json.loads(subprocess.check_output([str(S/'mqft_pulse74'),'infer',str(B/reg['weights']['0']['path']),str(S/'plans/roots.json')],text=True))
for r,x in zip(roots,v):
 assert x['moves']==r['moves'] and x['side']==-1
 r['sources']=sorted(r['legal'],key=lambda a:(-x['p'][a],a))[:2]
jobs=[]
for g in [0,1]:
 for r in roots:
  for i in range(8):
   jobs.append(dict(id=f'g{g}_c{r["core"]}_r{i:02d}',moves=r['moves'],sources=r['sources'],seed=int(rng.integers(0,2**63)),budget=128,core=r['core'],rep=i,family=g,generation=[0,3][g],tag=f'g{g}'))
dump(S/'plans/jobs.json',jobs)
dump(S/'REGISTRATION.json',dict(authority='RESTORE69',parent='81ec0d2b36095faaf910d882776260d98e799aad',parent_dag_sha=sha(R/'DAG.json'),contract_sha=sha(S/'THEORY_REGISTERED114.md'),rows=rows,weights=reg['weights'],pulse_binary_sha=reg['pulse_binary_sha'],source_hashes=src,roots=roots,jobs_sha=sha(S/'plans/jobs.json'),scope='Blocker directed Q36 spatial state, fixed-reference transfer counterexample and classical record nonidentification. No fit to fresh counterexample traces.'))
print('REGISTER',len(rows),len(jobs),[(x['legal'],x['sources']) for x in roots],flush=True)
