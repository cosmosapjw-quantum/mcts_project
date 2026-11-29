from base61 import *
import sys,math
from mqft.campaign import make_plan,atomic_json,valid_moves,win
from mqft.rapfi import verify
L=int(sys.argv[1]);O=B/'mqft_restore49_20261126';P=B/'mqft_restore39_20261125/repo';Ls=[13,15,17,19,21]
r=read(O/f'REGISTRATION_L{L}.json');exe=O/'runtime_verified'/f'mqft-L{L}'
assert sha(exe)==r['backend_sha'] and sha(O/'family'/f'L{L}'/'SOURCE_MANIFEST.json')==r['source_manifest_sha']
assert verify(P/'.external/rapfi')==r['model']
def center(a,L):
 y,x=divmod(a,21);return (y-10+L//2)*L+x-10+L//2
def orbit(m,L):
 a=np.zeros((L,L),np.int8)
 for i,x in enumerate(m):a.ravel()[x]=1+i%2
 return min(x.tobytes().hex() for k in range(4) for x in (np.rot90(a,k),np.fliplr(np.rot90(a,k))))
# Same absolute 8-stone core, exact nesting of peripheral additions across sizes.
# Build full 21-board history with no terminal at ANY prefix; select disjoint D4 orbits.
rng=np.random.default_rng(1160001);cores=[];seen=set();src=10*21+11;opp=10*21+9
for old in (49,50,58,72,76,77,87):
 q=read(B/f"mqft_restore{old}_{20261128 if old==87 else 20261127 if old in (76,77) else 20261126}"/"REGISTRATION_L21.json")
 for x in q.get("anchors",[])+q.get("positions",[]):seen.add(orbit(x["moves"],21))
 for x in q.get("cores",[]):seen.add(x["orbit21"])
pool=[y*21+x for y in range(7,14) for x in range(7,14) if y*21+x not in (220,src,opp)]
for i in range(8):
 while True:
  core=[220]+rng.choice(pool,7,replace=False).tolist()
  k=orbit(core,21)
  if k in seen:continue
  extra=[];nprev=8
  for l in Ls:
   n=2*math.floor(.03*l*l+.5);r0=l//2
   prev=0 if l==13 else (l-2)//2
   ring=[y*21+x for y in range(10-r0,11+r0) for x in range(10-r0,11+r0) if max(abs(y-10),abs(x-10))>=(4 if l==13 else prev+1)]
   extra+=rng.choice(ring,n-nprev,replace=False).tolist();nprev=n
  # independent terminal check on 21×21 full history
  b=np.zeros((21,21),int);ok=True
  for t,a in enumerate(core+extra):
   y,x=divmod(a,21);z=1+t%2;b[y,x]=z
   for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
    c=1
    for s in (-1,1):
     yy,xx=y+s*dy,x+s*dx
     while 0<=yy<21 and 0<=xx<21 and b[yy,xx]==z:c+=1;yy+=s*dy;xx+=s*dx
    if c>=5:ok=False
   if not ok:break
  if not ok:continue
  seen.add(k);cores.append(dict(id=i,core=core,extra=extra,orbit21=k));break
positions=[];n=2*math.floor(.03*L*L+.5)
for c in cores:
 for arm in ('dense',):
  mv=[center(a,L) for a in c['core']+(c['extra'][:n-8] if arm=='dense' else [])]
  b=valid_moves(mv);assert not win(b,1) and not win(b,2) and b[center(src,L)]==0
  positions.append(dict(id=f'c{c["id"]:02d}_{arm}',moves=mv,source_action=center(src,L)))
assert len({orbit(x['moves'],L) for x in positions})==8
for old in (49,50,58,72,76,77,87):
 q=read(B/f"mqft_restore{old}_{20261128 if old==87 else 20261127 if old in (76,77) else 20261126}"/f"REGISTRATION_L{L}.json")
 assert not ({orbit(x["moves"],L) for x in positions}&{orbit(x["moves"],L) for x in q.get("anchors",[])+q.get("positions",[])})
nlegal=L*L-n;Bjoint=4*(nlegal//4)
base=dict(kind='roots',seed=1160100+L,replicates=2,c_puct=[1.4],sources=[0.],rollout_depth=1,prior='local',evaluator='rapfi_nnue_lookahead_v1',record_rollouts=True,paired_schedule_seed=True,jobs=1,cpu_limit=8,max_output_bytes=2**32,search_timeout=180,max_plies=L*L,positions=positions)
def mode(beta,h=0.):
 return dict(mode='wave',workers=4,samples_per_eval=4,root_law=dict(kind='iid',beta_p=[beta],beta_q=[beta],proposal='p',logit_h=h))
plans={}
for name,cfg in [('base',dict(base,budgets=[64,Bjoint],modes=[mode(b) for b in (0.,10/3,math.log(nlegal))])),('source',dict(base,budgets=[Bjoint],modes=[mode(b,h) for b in (10/3,math.log(nlegal)) for h in (-.5,.5)]))]:
 a=make_plan(cfg);f=S/'plans'/f'L{L}_{name}.json';atomic_json(f,a);plans[name]=dict(hash=a['plan_hash'],sha256=sha(f),jobs=len(a['jobs']),backups=a['upper_backups'])
assert sum(q['jobs'] for q in plans.values())==160
atomic_json(S/f'REGISTRATION_L{L}.json',dict(L=L,cores=cores,positions=positions,opposite_action=center(opp,L),backend_sha=r['backend_sha'],source_manifest_sha=r['source_manifest_sha'],model=r['model'],plans=plans,contract_sha=sha(S/'THEORY_REGISTERED116.md'),density_dense=n/L**2,nlegal=nlegal,Bjoint=Bjoint,scope='R116 new D4 cores dense only; B64 and B~n actual, beta0,10/3,ln n, local logit source +/- .5 joint budget.'))
print(L,nlegal,Bjoint,plans,flush=True)
