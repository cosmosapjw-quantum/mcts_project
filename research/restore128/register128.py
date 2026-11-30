from pathlib import Path
import json,hashlib,shutil,zipfile,subprocess
import numpy as np
S=Path(__file__).resolve().parent;B=S.parent;O=B/'mqft_restore127_20261130';A=B/'mqft_restore69_20261126';P=B/'mqft_restore39_20261125/repo';Q=B/'mqft_restore124_20261130'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for c in iter(lambda:f.read(8<<20),b''):h.update(c)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n')
git=lambda *a:subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
parent='462c3f22366bfc9ac399bbf653500af9de153624';assert git('rev-parse','HEAD')==parent==git('ls-remote','origin','refs/heads/main').split()[0] and not git('status','--porcelain')
auth=read(O/'REGISTRATION.json')['authority_hashes']
for f,h in auth.items():assert sha(A/f)==sha(O/f)==h;shutil.copy2(A/f,S/f)
orig=read(O/'ORIGINAL_SOURCE127.json')
for x in orig['archives'].values():assert sha(x['path'])==x['sha256']
for x in orig['items']:
 with zipfile.ZipFile(orig['archives'][x['archive']]['path']) as z:assert hashlib.sha256(z.read(x['member'])).hexdigest()==x['member_sha']
with zipfile.ZipFile(orig['archives']['mcts_study.zip']['path']) as z:
 for x in orig['study']:assert hashlib.sha256(z.read(x['member'])).hexdigest()==x['sha256']
shutil.copy2(O/'ORIGINAL_SOURCE127.json',S/'ORIGINAL_SOURCE128.json')
r124=read(Q/'REGISTRATION.json');src={}
def add(p):src[str(p.relative_to(B))]=sha(p)
for f,h in r124['source_hashes'].items():
 assert sha(B/f)==h;src[f]=h
for f in ['DAG.json','REGISTRATION.json','CLOSEOUT127.json','NEXT_DYNAMICS.md','CONVERGENCE127.json','PROGRESS127.json','SCIENCE_OBLIGATIONS127.json','PLOT_INVENTORY127.csv','THEORY.md']:add(O/f)
for f in ['REGISTRATION.json','THEORY.md','EXTRACT124.json','FIELD_RECEIPT124.json','acquire124.py','extract124.py']:add(Q/f)
add(B/'mqft_restore78_20261127'/'THEORY.md');add(B/'mqft_restore79_20261127/ITEM_ACCEPTANCE79.json')
def board(moves):
 x=np.zeros((13,13),np.int8)
 for t,a in enumerate(moves):
  if not 0<=a<169 or x.ravel()[a]:return None
  x.ravel()[a]=1+t%2
 return x
def orbits(moves):
 x=board(moves)
 if x is None:return []
 return [z.tobytes().hex() for k in range(4) for z in (np.rot90(x,k),np.fliplr(np.rot90(x,k)))]
def terminal(moves):
 x=np.zeros((13,13),np.int8)
 for t,a in enumerate(moves):
  y,z=divmod(a,13);v=1+t%2;x[y,z]=v
  for dy,dx in [(1,0),(0,1),(1,1),(1,-1)]:
   count=1
   for sg in [-1,1]:
    yy=y+sg*dy;zz=z+sg*dx
    while 0<=yy<13 and 0<=zz<13 and x[yy,zz]==v:count+=1;yy+=sg*dy;zz+=sg*dx
   if count>=5:return True
 return False
seen=set();geo=[]
for p in sorted(B.glob('mqft_restore*/REGISTRATION_L13.json')):
 d=read(p);num=0
 for x in d.get('positions',[])+d.get('anchors',[]):
  if isinstance(x,dict) and isinstance(x.get('moves'),list):
   oo=orbits(x['moves'])
   if oo:seen.add(min(oo));num+=1
 geo.append(dict(path=str(p.relative_to(B)),sha256=sha(p),positions=num))
for x in r124['positions']:seen.add(min(orbits(x['moves'])))
rng=np.random.default_rng(12868);pool=[y*13+x for y in range(2,11) for x in range(2,11)];cores=[]
rot=lambda a:(a%13)*13+12-a//13
dist=lambda a,b:abs(a//13-b//13)+abs(a%13-b%13)
for g in range(8):
 for tries in range(100000):
  m=rng.choice(pool,10,replace=False).tolist()
  if terminal(m) or len(set(orbits(m)))!=8:continue
  cand=[]
  for a in sorted(m[::2]):
   near=sorted(b for b in m[1::2] if dist(a,b)<=2);far=sorted(b for b in m[1::2] if dist(a,b)>=5)
   if near and far:cand.append((a,near[0],far[0]))
  if not cand:continue
  a,b,c=cand[0]
  def swap(b):
   x=m.copy();i=x.index(a);j=x.index(b);x[i],x[j]=x[j],x[i];return x
  arms=[m,swap(b),swap(c),list(map(rot,m))]
  if any(terminal(x) for x in arms):continue
  orb=[min(orbits(x)) for x in arms]
  if len(set(orb[:3]))!=3 or any(x in seen for x in orb[:3]):continue
  seen.update(orb[:3]);rev=[v for t in zip(m[::2][::-1],m[1::2][::-1]) for v in t];assert not terminal(rev) and np.array_equal(board(rev),board(m))
  cores.append(dict(g=g,arms=arms,anchor=a,near=b,remote=c,near_distance=dist(a,b),remote_distance=dist(a,c),orbit=orb,reorder=rev));break
 else:raise RuntimeError('geometry blocked')
seed=lambda *v:int(np.random.SeedSequence(v).generate_state(1,dtype=np.uint64)[0])
q=[];roots=[];native=[]
for z in cores:
 g=z['g']
 for arm,m in enumerate(z['arms']):
  roots.append(dict(g=g,arm=arm,seed=seed(12867,g,arm)))
  for a in sorted(set(range(169))-set(m)):
   for k in range(2):q.append(dict(g=g,arm=arm,a=a,rep=k,seed=seed(12869,g,arm,a,k)))
  for bi,beta in [(1,10/3),(2,float(np.log(159)))]:
   for k in range(4):native.append(dict(g=g,arm=arm,beta_index=bi,beta=beta,rep=k,seed=seed(12870,g,bi,k)))
 roots.append(dict(g=g,arm=4,seed=seed(12867,g,4)))
assert len(q)==10176 and len(roots)==40 and len(native)==256
unique={x['seed'] for x in q+roots};assert len(unique)==10216 and not unique&{x['seed'] for x in native} and len({x['seed'] for x in native})==64
reg=dict(stage=128,authority='RESTORE69',parent=parent,parent_dag_sha=sha(O/'DAG.json'),authority_hashes=auth,source_hashes=src,contract_sha=sha(S/'THEORY_REGISTERED128.md'),original_source_sha=sha(S/'ORIGINAL_SOURCE128.json'),model=r124['model'],backend_sha=r124['backend_sha'],geometry_sources=geo,cores=cores,query_jobs=q,root_jobs=roots,native_jobs=native,native_subagent='NOT_RUN',budget=80,field_replicates=2)
dump(S/'REGISTRATION.json',reg)
v=(O/'verify_prior127.py').read_text().replace("MQFT_RESTORE126_COMPLETE_20261130","MQFT_RESTORE127_COMPLETE_20261130").replace("6087b4be6de842797377944c657cd6e7c6ebfbc0f137cf7f5bdc20a2dae874f1","aac8faad26a6a0fa564a9f68248b706ee8bc83a09535ccdb1ef4828771079990").replace("PRIOR_SNAPSHOT_VERIFY127","PRIOR_SNAPSHOT_VERIFY128")
(S/'verify_prior128.py').write_text(v)
print('REGISTERED',len(q),len(roots),len(native),reg['contract_sha'],len(geo),flush=True)
