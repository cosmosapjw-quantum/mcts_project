from common112 import *
from marked_base112 import load
from collections import Counter
import gzip,subprocess
R=B/'mqft_restore111_20261129';P=B/'mqft_restore39_20261125/repo'
def root_term(moves,L):
 b=np.zeros(L*L,np.int8)
 for i,a in enumerate(moves):assert b[a]==0;b[a]=1+i%2
 out=np.full(L*L,2,np.int8);c=1+len(moves)%2
 for a in np.flatnonzero(b==0):
  y,x=divmod(int(a),L);won=False
  for dy,dx in ((1,0),(0,1),(1,1),(1,-1)):
   n=1
   for sg in (-1,1):
    yy,xx=y+sg*dy,x+sg*dx
    while 0<=yy<L and 0<=xx<L and b[yy*L+xx]==c:n+=1;yy+=sg*dy;xx+=sg*dx
   won|=n>=5
  if won:out[a]=1
  elif len(moves)==L*L-1:out[a]=0
 return out
def one(r):
 p=B/r['path'];assert sha(p)==r['sha256'] and p.stat().st_size==r['bytes']
 with gzip.open(p,'rt') as f:q=json.load(f)
 j=q['input'];tr=q['trace'];es=tr['events'];g=r['family'];L=15 if g==2 else 9;b=len(es);assert b==r.get('budget',128)
 assert j['seed']==r['seed'] and j['core']==r['core'] and j['rep']==r['rep']
 term=root_term(j['moves'],L);E={()};terminal=set();n=np.zeros(L*L,int);mx=np.zeros(L*L,int);A=[];Z=[];De=[];H=[];F=[];Hcap=[];prev=[];reps=[];full=[];cnt=Counter();dupw=[];visw=[]
 for h in range(0,b,4):
  seen={};last={};re=[];vi=[];paths=[];nextE=set()
  for k in range(4):
   e=es[h+k];pa=tuple(e['actions']);a=pa[0];d=len(pa);z=e['root_value'];isT=e['terminal'];assert e['phase']==h//4+1 and e['complete_seq']==h+k and d>=1
   assert all(pa[:i] in E for i in range(d)) and pa not in E,(r['path'],h,k,pa,'frontier')
   assert not any(x in terminal for x in (pa[:i] for i in range(1,d))), (r['path'],pa,'terminal ancestor')
   if isT:terminal.add(pa)
   else:nextE.add(pa)
   assert d<=1+mx[a] and d<=(1 if n[a]==0 or term[a]!=2 else 1+mx[a])
   if n[a]>0 and term[a]==2:assert d>=2
   if term[a]!=2:assert d==1 and z==term[a] and isT
   if n[a]==0:cnt['unvisited_all']+=1;assert d==1
   if term[a]!=2:cnt['terminal_root']+=1
   cnt['events']+=1
   if pa in seen:
    cnt['duplicate_leaf']+=1;assert z==seen[pa]
   if a in last:
    cnt['repeat_root']+=1;old=last[a];same=int(old[0]==pa);cnt['repeat_same_leaf']+=same
    if n[a]==0:cnt['unvisited_repeat']+=1;assert same and z==old[1]
    elif term[a]==2:cnt['visited_repeat']+=1;cnt['visited_repeat_same_leaf']+=same
    re.append(same);vi.append(int(n[a]>0 and term[a]==2))
   else:re.append(-1);vi.append(0)
   seen[pa]=z;last[a]=(pa,z);paths.append(pa)
   A.append(a);Z.append(z);De.append(d);H.append(n[a]);Hcap.append(min(mx[a],4));F.append(term[a]);prev.append(re[-1]);reps.append(sum(x[0]==a for x in paths[:-1]))
  for x in paths:
   for y in paths:
    assert x==y or not(len(x)<len(y) and y[:len(x)]==x)
  E.update(nextE)
  for x in paths:n[x[0]]+=1;mx[x[0]]=max(mx[x[0]],len(x))
  cnt['waves']+=1
 return r,np.array(A),np.array(Z),np.array(De),term,np.array(H),np.array(Hcap),np.array(F),np.array(prev),np.array(reps),dict(cnt)
def groups(role,rows):
 t=time.monotonic();out=[];tot=Counter()
 with cf.ProcessPoolExecutor(max_workers=8) as pool:
  for i,x in enumerate(pool.map(one,rows,chunksize=8)):
   out.append(x);tot.update(x[-1])
   if (i+1)%1152==0:print(role,i+1,flush=True)
 files={};summary=[]
 for g in range(3):
  for b in sorted({len(x[1]) for x in out}):
   xx=[x for x in out if x[0]['family']==g and len(x[1])==b]
   if not xx:continue
   M=np.array([[x[0][k] for k in ['group','family','core','stage','rep']] for x in xx]);A,Z,D,T,N,H,F,S0,Re=map(np.stack,zip(*(x[1:-1] for x in xx)));cc=Counter()
   for x in xx:cc.update(x[-1])
   if role!='fresh':
    rr={'old':'old','r110':'external','r111':'fresh'}[role]
    a=load(R/f'DATA111_{rr}_{g}_{b}.npz');assert np.array_equal(M,a['meta']) and np.array_equal(A,a['actions']) and np.array_equal(Z,a['marks']) and np.array_equal(D,a['depth'])
   else:
    import rawaudit112
    rs=[x[0] for x in xx];res=[]
    with cf.ProcessPoolExecutor(max_workers=8) as pool:
     for x in pool.map(rawaudit112.one,rs,chunksize=8):res.append(x)
    F0,W,P0,A0,Z0,Pr,So,De,U,Ps=map(np.stack,zip(*(x[1:6]+x[7:] for x in res)));assert np.array_equal(A,A0) and np.array_equal(Z,Z0) and np.array_equal(D,De)
    a=dict(meta=M,features=F0,waves=W,sector_p=P0,actions=A,marks=Z,prior=Pr,sources=So,depth=D,uniforms=U,picked_p=Ps)
    p=S/f'DATA112_fresh_{g}_{b}.npz';np.savez_compressed(p,**a);files[p.name]=sha(p)
   p=S/f'TOPOLOGY112_{role}_{g}_{b}.npz';np.savez_compressed(p,meta=M,term=T,pre_n=N,pre_max=H,terminal_action=F,previous_same_leaf=S0,repeats=Re);files[p.name]=sha(p)
   summary.append(dict(family=g,budget=b,paths=len(M),**dict(cc)))
 dump(S/f'TOPOLOGY_{role}112.json',dict(status='PASS_SCOPED',raw_receipts=rows,files=files,counts=dict(tot),groups=summary,seconds=time.monotonic()-t));print(role,dict(tot),flush=True)
def main(role):
 if role=='fresh':
  rows=read(S/'FRESH_RECEIPTS112.json');assert len(rows)==576
  for tag,v in read(S/'REGISTRATION.json')['plans'].items():
   p=S/'plans'/f'{tag}.json';assert sha(p)==v['sha256'];js=read(p);rr=[x for x in rows if x['path'].split('/')[-2]==tag];assert len(js)==len(rr)==96
   for j,r in zip(js,rr):
    with gzip.open(B/r['path'],'rt') as f:q=json.load(f)
    assert q['input']==j
 else:
  rows=read(R/('EXTRACT_'+{'old':'old','r110':'external','r111':'fresh'}[role]+'111.json'))['raw_receipts'];assert len(rows)=={'old':7488,'r110':1152,'r111':768}[role]
 groups(role,rows)
if __name__=='__main__':main(sys.argv[1])
