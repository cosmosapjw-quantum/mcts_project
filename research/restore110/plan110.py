from common110 import *
import subprocess,sys
R=B/'mqft_restore86_20261127';P=B/'mqft_restore39_20261125/repo';sys.path.insert(0,str(P/'python'))
from mqft.rapfi import verify
r=read(R/'REGISTRATION.json')
assert sha(S/'mqft_train')==r['binary_sha'] and sha(S/'mqft_pulse74')==r['pulse_binary_sha'] and verify(P/'.external/rapfi')==r['external']
assert all(sha(B/x['path'])==x['sha256'] for x in r['weights'].values())
seen=set((B/'mqft_restore61_20261126/R60_ORBITS.txt').read_text().splitlines());used=set()
for f in B.glob('mqft_restore*/REGISTRATION.json'):
 try:
  q=read(f)
  for k in ('cores','holdout_cores'):seen.update(c['orbit'] for c in q.get(k,[]) if isinstance(c,dict) and 'orbit' in c)
 except (ValueError,TypeError,KeyError):pass
for f in B.glob('mqft_restore*/plans/*.json'):
 try:
  a=read(f)
  if isinstance(a,list):used.update(j['seed'] for j in a if isinstance(j,dict) and 'seed' in j)
 except (ValueError,TypeError):pass
rng=np.random.default_rng(1100001);cores=[]
def seed():
 while True:
  x=int(rng.integers(0,2**63))
  if x not in used:used.add(x);return x
for i in range(24):
 ply=4+4*(i%4)
 while True:
  m=rng.choice(N,ply,replace=False).tolist()
  if any(win(board(m[:j+1]),a) for j,a in enumerate(m)):continue
  k=orbit(board(m)).hex();opts=[tuple(p[m]) for p in PERM]
  if k in seen or len(set(opts))!=8:continue
  m=list(map(int,min(opts)));seen.add(k);break
 cores.append(dict(id=i,moves=m,orbit=k,seeds={str(h):[seed() for _ in range(8)] for h in [64,128]},rapfi_seeds={str(h):[seed() for _ in range(8)] for h in [64,128]},split='prospective_test'))
dump(S/'plans/roots.json',[c['moves'] for c in cores])
v=__import__('json').loads(subprocess.check_output([str(S/'mqft_train'),'infer',str(B/r['weights']['0']['path']),str(S/'plans/roots.json')],text=True));dump(S/'ROOT_PREPARATION.json',v)
for c,x in zip(cores,v):
 assert c['moves']==x['moves'];b=board(c['moves']);p=np.asarray(x['p']);c['sources']=list(map(int,sorted(np.flatnonzero(b==0),key=lambda a:(-p[a],int(a)))[:2]))
plans={};alljobs=[]
for h in [64,128]:
 for g in [0,3,2]:
  tag=f'g{g}_b{h}' if g!=2 else f'rapfi_b{h}';jobs=[]
  for c in cores:
   for i,sd in enumerate(c['rapfi_seeds' if g==2 else 'seeds'][str(h)]):
    moves=c['moves'];sources=c['sources']
    if g==2:
     moves=[(a//9+3)*15+a%9+3 for a in moves];sources=[(a//9+3)*15+a%9+3 for a in sources]
    jobs.append(dict(id=f'{tag}_c{c["id"]:02d}_r{i:02d}',moves=moves,sources=sources,seed=sd,budget=h,core=c['id'],rep=i,family={0:0,3:1,2:2}[g],generation=g,tag=tag))
  p=S/'plans'/f'{tag}.json';dump(p,jobs);plans[tag]=dict(n=len(jobs),sha256=sha(p));alljobs+=jobs
# Replays of exact old R86 inputs, 4 roots x3 evaluator; no new independent seeds.
old=read(R/'AUDIT86.json')['raw_receipts'];compat=[]
for g in range(3):
 for c in range(4):
  rr=next(x for x in old if (x['group'],x['family'],x['core'],x['rep'])==(4,g,c,0))
  import gzip
  with gzip.open(B/rr['path'],'rt') as f:j=__import__('json').load(f)['input']
  compat.append(dict(id=f'compat_g{g}_c{c}',moves=j['moves'],sources=j['sources'],seed=j['seed'],budget=128,core=c,rep=0,family=g,generation=[0,3,2][g],tag=f'compat_g{g}',old_path=rr['path'],old_sha=rr['sha256']))
dump(S/'plans/compat.json',compat)
assert len(alljobs)==1152 and sum(x['budget'] for x in alljobs)==110592 and len({x['seed'] for x in alljobs})==768
r.update(parent='fecfb0033d3423639420fef5f1660b84420a6010',parent_dag_sha=sha(B/'mqft_restore109_20261129'/'DAG.json'),authority='RESTORE69',contract_sha=sha(S/'THEORY_REGISTERED110.md'),cores=cores,plans=plans,compat_sha=sha(S/'plans/compat.json'),workers=8,seed=1100001,scope='Fresh independent geometry, independent actual budgets, same control entry per evaluator; no game/training.')
dump(S/'REGISTRATION.json',r);print('REGISTER',len(alljobs),sum(x['budget'] for x in alljobs),sha(S/'REGISTRATION.json'),flush=True)
