from policies113 import *
from collections import Counter,defaultdict
from itertools import groupby
F=np.float32
def terminal(m,L):
 # Return current-side leaf value, or None, only for legal sequence without earlier terminal.
 if not m:return None
 a=m[-1];b={x:i%2 for i,x in enumerate(m)};y,x=divmod(a,L);c=b[a]
 for dy,dx in ((1,0),(0,1),(1,1),(1,-1)):
  n=1
  for sg in [-1,1]:
   yy,xx=y+sg*dy,x+sg*dx
   while 0<=yy<L and 0<=xx<L and b.get(yy*L+xx,-1)==c:n+=1;yy+=sg*dy;xx+=sg*dx
  if n>=5:return -1.
 return 0. if len(m)==L*L else None
class Node:
 def __init__(self,v):
  self.a=np.asarray(v['order'],int);self.p=np.asarray(v['p'],np.float32)[self.a];self.ix={int(a):i for i,a in enumerate(self.a)}
  self.n=np.zeros(len(self.a),np.int32);self.w=np.zeros(len(self.a));self.s2=np.zeros(len(self.a));self.vl=np.zeros(len(self.a),np.int32)
 def scores(self,mode='exact',root=False):
  v=self.vl if mode!='noVL' and not root else np.zeros_like(self.vl);n=self.n+v;w=self.w.astype(F)-v.astype(F)
  if mode=='zeroQ':w=np.zeros_like(w)
  q=np.divide(w,n.astype(F),out=np.zeros_like(w),where=n>0)
  return q+F(1.4)*self.p*np.sqrt(F(n.sum()))/(F(1.)+n.astype(F))
 def reserve(self,i):self.vl[i]+=1
 def commit(self,i,v):
  self.n[i]+=1;self.w[i]+=v;self.s2[i]+=v*v;self.vl[i]-=1;assert self.vl[i]>=0
def law(node):
 s=node.scores(root=True).astype(float);p=np.exp((s-s.max())*10/3);p/=p.sum();return s,p
def descend(T,a,mode='exact',details=False):
 path=(int(a),);scores=[]
 if mode=='depth1':return path,scores
 while path in T:
  node=T[path];s=node.scores(mode);i=int(np.argmax(s));node.reserve(i)
  if details:
   other=np.delete(s,i);gap=float(s[i])-float(other.max()) if len(other) else None
   scores.append((path,int(node.a[i]),gap,int(node.n[i]),int(node.vl[i]-1),float(node.p[i]),float(s[i]),int(np.sum(s==s[i]))))
  path=path+(int(node.a[i]),)
 return path,scores
def release(T,path):
 for k in range(1,len(path)):
  node=T[path[:k]];i=node.ix[path[k]];node.vl[i]-=1;assert node.vl[i]>=0
def prepare(T,actions,mode='exact',details=False):
 return [descend(T,a,mode,details) for a in actions]
def group(paths):
 d=defaultdict(list)
 for a in paths:d[a[0]].append(a)
 return dict(d)
def value(P,m,p,L):
 v=terminal(m+p,L)
 if v is not None:return (-1)**len(p)*v
 if m+p not in P:raise KeyError(m+p)
 return (-1)**len(p)*P[m+p]['v']
def one(r,P):
 j,tr=raw(r);m=tuple(j['moves']);g=r['family'];L=15 if g==2 else 9;b=len(tr['events']);T={():Node(P[m])};c=Counter();err={};gaps=[];snaps=[];fail=None;abl=[]
 def compare(k,x,y,tol=1e-12):
  z=float(np.max(abs(np.asarray(x)-np.asarray(y))));err[k]=max(err.get(k,0.),z)
  if z>tol:raise AssertionError((k,z))
 try:
  for h in range(0,b,4):
   es=tr['events'][h:h+4];rt=T[()];s,p=law(rt);A=[]
   for v in es:
    l=v['root_selection']['law']
    if not np.array_equal(rt.a,l['actions']):raise AssertionError(('root_order',rt.a.tolist(),l['actions']))
    compare('root_score',s,l['scores'],3e-6);compare('root_p',p,l['p'],2e-12)
    a=int(rt.a[np.searchsorted(np.cumsum(p),l['u'],side='right')]);assert a==v['actions'][0]
    A.append(a)
   # Actual response, independently computed from tree. No downstream oracle used in select.
   rs=prepare(T,A,details=True);paths=[x[0] for x in rs];truth=[tuple(v['actions']) for v in es]
   for pp,rec,dd in zip(paths,es,rs):
    if pp!=tuple(rec['actions']):
     raise AssertionError(('downstream_path',pp,tuple(rec['actions']),dd[1]))
    for k in range(len(pp)):
     node=T[pp[:k]];i=node.ix[pp[k]];compare('edge_prior',node.p[i],F(rec['edge_priors'][k]),0.)
    v=value(P,m,pp,L);compare('mark',v,rec['root_value'],0.)
    for dt in dd[1]:
     c['downstream_decisions']+=1;c['exact_ties']+=int(dt[-1]>1)
     if dt[2] is not None:gaps.append(dt[2])
   # Release then reverse/group interleaving on exactly the same prewave state.
   for pp in paths:release(T,pp)
   for order in [list(reversed(A)),sorted(A)]:
    alt=[x[0] for x in prepare(T,order)]
    assert group(alt)==group(paths),('commutation',A,order,paths,alt)
    for pp in alt:release(T,pp)
   c['permutation_checks']+=2
   # Ablation of branch local state; preserve observed prewave tree at each wave.
   for mode in ['noVL','zeroQ','depth1']:
    pp=[x[0] for x in prepare(T,A,mode)]
    c[mode+'_path_match']+=sum(a==b for a,b in zip(pp,paths));c[mode+'_depth_match']+=sum(len(a)==len(b) for a,b in zip(pp,paths))
    for aa,bb in zip(pp,paths):
     c[mode+'_tested']+=1;c[mode+'_visited_tested']+=int(rt.n[rt.ix[aa[0]]]>0)
     c[mode+'_visited_path_match']+=int(rt.n[rt.ix[aa[0]]]>0 and aa==bb)
     if len(aa)>1 and len(bb)>1:c[mode+'_deep_tested']+=1;c[mode+'_deep_match']+=int(aa==bb)
    if mode!='depth1':
     for x in pp:release(T,x)
   # Complete finite local response streams for selected 9x9 prewave states.
   if r['role']=='fresh' and g<2 and b==128 and r['rep']==0 and h in [16,64]:
    rr=[]
    for a,pa in zip(rt.a,p):
     pp=[x[0] for x in prepare(T,[int(a)]*4)]
     for x in pp:release(T,x)
     rr.append(dict(action=int(a),p=float(pa),paths=[list(x) for x in pp],pre_n=int(rt.n[rt.ix[int(a)]])))
    snaps.append(dict(family=g,core=r['core'],role=r['role'],clock=h,opening=list(m),source=j['sources'],raw_path=r['path'],responses=rr))
   # Reapply reservations and commit exact actual predicted paths in order.
   paths2=[x[0] for x in prepare(T,A)];assert paths2==paths
   for pp in paths:
    rt.reserve(rt.ix[pp[0]])
   for pp,ev in zip(paths,es):
    v=value(P,m,pp,L)
    if terminal(m+pp,L) is None and pp not in T:T[pp]=Node(P[m+pp])
    for k in range(len(pp)):
     node=T[pp[:k]];node.commit(node.ix[pp[k]],v*(-1)**k)
   assert all(not n.vl.any() for n in T.values())
   if h+4 in [x['k'] for x in tr['cuts']]:
    cut=next(x for x in tr['cuts'] if x['k']==h+4)
    for k,v in [('n',rt.n),('w',rt.w),('s2',rt.s2),('prior',rt.p)]:
     compare('cut_'+k,v,np.asarray(cut[k])[rt.a],0.)
   c['waves']+=1;c['events']+=4
 except (AssertionError,KeyError,IndexError) as e:
  fail=dict(clock=h,error=repr(e)[:4000]);snaps=[]
 return dict(path=r['path'],role=r['role'],family=g,group=r['group'],core=r['core'],budget=b,counts=dict(c),checks=err,gap_quantiles=np.quantile(gaps,[0,.1,.5,.9,1]).tolist() if gaps else [],failed=fail),snaps
def worker(g):
 P=loadpol(g);rows=[r for r in REG['rows'] if r['family']==g];out=[];snap=[]
 for i,r in enumerate(rows):
  a,b=one(r,P);out.append(a);snap+=b
  if (i+1)%48==0:print('REPLAY',g,i+1,'failures',sum(x['failed'] is not None for x in out),flush=True)
 dump(S/f'REPLAY113_{g}.json',dict(rows=out,snapshots=snap))
 return g,len(out),sum(x['failed'] is not None for x in out)
def main():
 t=time.monotonic();p=read(S/'POLICY113.json');assert p['registration_sha']==sha(S/'REGISTRATION.json') and all(sha(S/f'POLICY113_{x["family"]}.json.gz')==x['sha256'] for x in p['counts'])
 with cf.ProcessPoolExecutor(max_workers=3) as pool:
  for x in pool.map(worker,range(3)):print('FAMILY',x,flush=True)
 rows=[];snaps=[]
 for g in range(3):
  x=read(S/f'REPLAY113_{g}.json');rows+=x['rows'];snaps+=x['snapshots']
 assert len(rows)==len(REG['rows'])
 c=Counter();e={};fail=[]
 for r in rows:
  c.update(r['counts'])
  for k,v in r['checks'].items():e[k]=max(e.get(k,0.),v)
  if r['failed']:fail.append(dict(path=r['path'],family=r['family'],**r['failed']))
 dump(S/'REPLAY113.json',dict(status='PASS_SCOPED' if not fail else 'PARTIAL_REPLAY',rows=len(rows),passed=len(rows)-len(fail),failures=fail,counts=dict(c),checks=e,snapshots=len(snaps),seconds=time.monotonic()-t))
 dump(S/'RESPONSES113.json',dict(states=snaps,scope='All legal root actions, four branch-local conditional paths; marks not yet evaluated for counterfactual unobserved leaves.'))
 print('REPLAY RESULT',read(S/'REPLAY113.json'),flush=True)
if __name__=='__main__':main()
