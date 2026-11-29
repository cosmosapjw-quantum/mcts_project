from common115 import *
import gzip,itertools
from scipy.sparse import csr_matrix
from math import comb
O=B/'mqft_restore114_20261129';R87=B/'mqft_restore87_20261128'
def graph(L,legal=None,periodic=False):
 n=L*L
 E=[(y*L+x,y*L+(x+1)%L) for y in range(L) for x in range(L) if periodic or x<L-1]+[(y*L+x,((y+1)%L)*L+x) for y in range(L) for x in range(L) if periodic or y<L-1]
 if legal is not None:E=[(a,b) for a,b in E if legal[a] and legal[b]]
 E=np.array(E,int).reshape(-1,2);a=np.r_[E[:,0],E[:,1]];b=np.r_[E[:,1],E[:,0]]
 return E,csr_matrix((np.ones(len(a)),(a,b)),shape=(n,n))
def law(A,w):
 # F_j = E[binom(adjacent-pair count,j)*z^C], unnormalized complex weights w.
 s=w.sum();v=A@w;t=w@v;wedge=w@(v*v);star=w@(v*v*v);path=(w*v)@(A@(w*v));q=(A.multiply(w[None,:])@A).tocoo()
 cyc=np.sum(w[q.row]*w[q.col]*q.data**2)
 f=np.array([s**4,6*t*s*s,12*wedge*s+3*t*t,4*star+12*path,3*cyc],complex)
 return np.array([sum((-1)**(j-k)*comb(j,k)*f[j] for j in range(k,5)) for k in range(5)])
def pmf(A,p,c,e):
 a=np.array([law(A,p*np.exp(2j*np.pi*j*c/5)) for j in range(5)])
 b=np.fft.fft(a,axis=0)/5
 ck(e,'DFT_imaginary',b.imag,0);b=b.real.T
 assert b.min()>-1e-11
 e['negative_roundoff']=max(e.get('negative_roundoff',0.),max(0.,-float(b.min())))
 b=np.maximum(b,0);b/=b.sum()
 q=p[c].sum();ck(e,'native_sector_binomial',b.sum(0),[comb(4,k)*q**k*(1-q)**(4-k) for k in range(5)])
 ck(e,'adjacency_mean',np.arange(5)@b.sum(1),6*p@(A@p))
 return b
def tilt(b,K,H0):
 a,c=np.indices((5,5));w=b*np.exp(K*a+H0*c);Z=w.sum();q=w/Z;m=np.array([np.sum(q*a),np.sum(q*c)]);d=np.stack([a-m[0],c-m[1]])
 cv=(d.reshape(2,-1)*q.ravel())@d.reshape(2,-1).T
 return q,float(np.log(Z)),m,cv
def control(e):
 for L in [2,3]:
  _,A=graph(L);N=L*L;p=np.arange(1,N+1,dtype=float);p/=p.sum();c=np.arange(N)%L<L//2
  if L==2:p[:]=.25
  b=pmf(A,p,c,e);q=np.zeros((5,5));AA=A.toarray()
  for s in itertools.product(range(N),repeat=4):
   a=sum(int(AA[i,j]) for i,j in itertools.combinations(s,2));k=sum(c[list(s)]);q[a,k]+=np.prod(p[list(s)])
  ck(e,'ordered_enum',q,b)
  if L==2:ck(e,'Wolfram_2x2',b.sum(1),[1/8,0,0,1/2,3/8])
  for K,H0 in [(.35,.2),(1.,-.4),(-.3,.0)]:
   _,W,m,v=tilt(b,K,H0);eps=1e-4
   for j in range(2):
    u=np.array([K,H0]);u[j]+=eps;_,wp,mp,_=tilt(b,*u);u[j]-=2*eps;_,wm,mm,_=tilt(b,*u)
    ck(e,'source_derivative',(wp-wm)/(2*eps),m[j],1e-7);ck(e,'source_hessian',(mp-mm)/(2*eps),v[:,j],1e-7)
def raw(r):
 f=B/r['path'];assert sha(f)==r['sha256'] and f.stat().st_size==r['bytes']
 with gzip.open(f,'rt') as z:hd,row,end=map(json.loads,z)
 t=row['trace'];L=r['L'];n=L*L;b=np.asarray(t['root']['board']);leg=np.flatnonzero(b==0)
 es=sorted(t['replicas'][0]['events'],key=lambda e:e['root_selection']['clock']);assert len(es)==64 and end['backups']==64
 a=np.array([e['actions'][0] for e in es]);P=np.zeros((64,n));err=0.
 for i,e in enumerate(es):
  l=e['root_selection']['law'];ac=np.asarray(l['actions']);p=np.asarray(l['p']);s=np.asarray(l['scores']);assert set(ac)==set(leg) and l['t']==i and l['logit_h']==0 and ac[l['picked']]==a[i] and all(l['active'])
  beta=l['beta_p'];assert beta==(0.,10/3,8.,16.,math.log(n))[r['beta_index']]
  q=soft(beta*s);err=max(err,float(abs(q-p).max()));P[i,ac]=p
 assert err<1e-10 and np.max(abs(P[32:36]-P[32]))<1e-12
 return r,P[32],P.mean(0),np.bincount(a,minlength=n)/64,err
def main():
 t=time.monotonic();e={};src={};reg=read(pin(114,'REGISTRATION.json',src));assert len(reg['rows'])==800
 for L in [13,15,17,19,21]:pin(87,f'OBS_L{L}.npz',src);pin(87,f'AUDIT_L{L}.json',src)
 for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(B/'mqft_restore69_20261126'/f)==sha(O/f)
 dump(S/'REGISTRATION.json',dict(authority='RESTORE69',parent='ea7c5e79126d59828f7a4ca56beeb9cbd1faa1ff',parent_dag_sha=sha(O/'DAG.json'),contract_sha=sha(S/'THEORY_REGISTERED115.md'),rows=reg['rows'],source_hashes=src,scope='Registered fixed-width native-conditioned spatial tilt and extensive declared Gibbs family. No new native searches.'))
 control(e);rows=[];fields=[];m={};receipt={};ks=[-1.,0.,.25,.5,1.,2.];hs=[-.5,0.,.5]
 with cf.ProcessPoolExecutor(max_workers=8) as pool:
  for r,p,A,X,err in pool.map(raw,reg['rows'],chunksize=8):
   L=r['L'];n=len(p);receipt[r['path']]=r['sha256'];e['native_softmax']=max(e.get('native_softmax',0.),err)
   if L not in m:
    with np.load(R87/f'OBS_L{L}.npz') as z:m[L]={k:z[k] for k in ['meta','A','X']}
   z=m[L];key=[2,r['core'],r['arm'],r['beta_index'],r['rep'],64,64];i=np.flatnonzero(np.all(z['meta']==key,1));assert len(i)==1
   ck(e,'native_A',A,z['A'][i[0]]);ck(e,'native_X',X,z['X'][i[0]])
   E,G=graph(L);c=np.arange(n)%L<L//2;b=pmf(G,p,c,e);results=[]
   for h in hs:
    pp=p*np.exp(h*c);pp/=pp.sum();b0=tilt(b,0,h)[0];rare=1-b0[0].sum();ub=min(1.,24*pp.max());assert rare<=ub+1e-11
    for K in ks:
     q,w,mu,cv=tilt(b,K,h);tv=.5*abs(q-b0).sum()
     # TV on full ordered paths is exactly TV on A,C because tilt likelihood ratio constant on fibers.
     bound=min(1.,math.expm1(4*abs(K))*rare)
     assert tv<=bound+1e-11
     results.append(dict(K=K,H=h,W=w,mu=mu.tolist(),cov=cv.tolist(),TV=float(tv),TV_bound=bound,rare=float(rare),rare_bound=ub,H_joint=float(H(q.ravel()))))
   rows.append(dict(L=L,core=r['core'],arm=r['arm'],rep=r['rep'],beta=r['beta_index'],pmax=float(p.max()),nlegal=int(sum(p>0)),pair_contact=float(p@(G@p)),joint=b.tolist(),results=results))
   if r['arm']==1 and r['rep']==0 and r['beta_index'] in [0,1,3]:
    leg=p>0;E,_=graph(L,leg);x=p[leg];r0=-np.expm1(-len(x)*math.log(2)*x);h=.5*(np.log(r0)-np.log1p(-np.minimum(r0,1-1e-15)))
    # exact r can round to1; use log(1-r)=-lambda without clipping.
    h=.5*(np.log(r0)+len(x)*math.log(2)*x)
    fields.append(dict(L=L,core=r['core'],beta=r['beta_index'],p=p.tolist(),legal=np.flatnonzero(leg).tolist(),field=h.tolist(),E=E.tolist(),raw_path=r['path']))
   if len(rows)%160==0:print('WAVE',len(rows),flush=True)
 assert len(rows)==800 and len(fields)==120
 dump(S/'WAVE115.json',dict(status='PASS_SCOPED',rows=rows,checks=e,raw_receipts=receipt,source_hashes=src,scope='Exact width4 adjacency and sector-count tilted law, finite dimensionless K,H, no downstream or physical critical inference.',seconds=time.monotonic()-t))
 dump(S/'FIELDS115.json',dict(fields=fields,scope='Declared Poissonized independent occupancy from actual native frozen p; selected dense arm1 rep0, all8 cores, beta0,1,3.'))
 print('DONE',len(rows),len(fields),e,flush=True)
if __name__=='__main__':main()
