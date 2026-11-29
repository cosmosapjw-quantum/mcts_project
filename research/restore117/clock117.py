from common117 import *
from scipy.sparse import coo_matrix
import gzip
REG=read(S/'REGISTRATION.json');K=103
def library():
 rr=sorted(REG['clock_rows'],key=lambda r:(r['h'],r['core'],r['rep']));V=[]
 for j,r in enumerate(rr):
  p=B/r['path'];assert sha(p)==r['sha256'] and p.stat().st_size==r['bytes']
  with gzip.open(p,'rt') as z:hd,row,end=map(json.loads,z)
  t=row['trace'];sp=t['spec'];es=sorted(t['replicas'][0]['events'],key=lambda e:e['complete_seq']);assert len(es)==412 and sp['budget']==412 and end['backups']==412 and sp['root_law']['logit_h']==r['h']
  a=np.array([e['actions'][0] for e in es]);z=np.array([e['root_value'] for e in es]);n=sum(np.array(t['root']['board'])==0);src=sp['source_action'];assert n==415
  v=[[0.,0.,0.]]
  for k in range(4,413,4):v.append([float(np.mean(a[:k]==src)),len(set(a[:k]))/n,float(z[:k].mean())])
  V.append(v)
 return rr,np.array(V)
def stationary(q,r,N,arms):
 T=np.array([[1-q,q],[q,1-q]]);a=1-r;P=np.zeros((2,N,K+1))
 for j in range(N):
  b=arms[j];n=sum(arms==b)
  for k in range(K):P[:,j,k]=.5*r*a**k*np.linalg.matrix_power(T,k)[b]/n
  P[:,j,K]=.5*r*a**K*(np.linalg.matrix_power(T,K)@np.linalg.inv(np.eye(2)-a*T))[b]/n
 return P,T
def apply(v,T,r,arms):
 # operator acting on observable f(E,J,age); environment update followed by reset or age advance.
 a=np.minimum(np.arange(K+1)+1,K);w=(1-r)*v[:,:,a,:]
 for b in range(2):w[b]+=r*v[b,arms==b,0,:].mean(0)
 return np.einsum('ij,jkaf->ikaf',T,w)
def sparse(T,r,arms):
 N=len(arms);ix=np.arange(2*N*(K+1)).reshape(2,N,K+1);i=[];j=[];w=[]
 for b in range(2):
  for bb in range(2):
   i.extend(ix[b].ravel());j.extend(ix[bb][:,np.minimum(np.arange(K+1)+1,K)].ravel());w.extend(np.full(N*(K+1),(1-r)*T[b,bb]))
   for jj in np.flatnonzero(arms==bb):
    i.extend(ix[b].ravel());j.extend(np.full(N*(K+1),ix[bb,jj,0]));w.extend(np.full(N*(K+1),r*T[b,bb]/sum(arms==bb)))
 return coo_matrix((w,(i,j)),shape=(ix.size,ix.size)).tocsr()
def exact(q,r,rows,V,e,check_sparse=True):
 N=len(rows);arms=np.array([int(x['h']>0) for x in rows]);tag=np.array([2*x['rep']-1 for x in rows]);P,T=stationary(q,r,N,arms);ck(e,'stationary_mass',P.sum(),1);assert P.min()>=0
 E=np.broadcast_to(np.array([-1.,1.])[:,None,None],P.shape);F=np.broadcast_to(tag[None,:,None],P.shape);Z=np.broadcast_to(V[None,:,:,:],P.shape+(3,));Age=np.broadcast_to(np.arange(K+1)[None,None,:]/K,P.shape)
 vals=np.concatenate([E[...,None],F[...,None],(E*F)[...,None],Z,Age[...,None]],axis=-1);mu=np.einsum('ijk,ijkf->f',P,vals);v=vals-mu
 le=1-2*q;ls=1-r;lc=le*ls
 ck(e,'eigenfunctions',apply(vals[...,:3],T,r,arms),vals[...,:3]*np.array([le,ls,lc]))
 if check_sparse:
  M=sparse(T,r,arms);p=P.ravel();ck(e,'kernel_norm',np.asarray(M.sum(1)).ravel(),1);ck(e,'stationary_sparse',p@M,p);ck(e,'sparse_operator',M@v.reshape(-1,7),apply(v,T,r,arms).reshape(-1,7))
  # Orthogonal independent sparse propagation to lag64.
  ss=v.reshape(-1,7).copy()
 C=[];D=[];f=v.copy()
 for l in range(1025):
  c=np.einsum('ijk,ijkf,ijkf->f',P,v,f);C.append(c)
  if check_sparse and l<=64:
   ck(e,'sparse_cov',np.einsum('i,ij,ij->j',P.ravel(),v.reshape(-1,7),ss),c);ss=M@ss
  f=apply(f,T,r,arms)
 C=np.array(C);assert min(C[0])>0
 ac=C/C[0];ck(e,'eigen_ACF',ac[:,:3],np.arange(1025)[:,None]*0+np.array([le,ls,lc])[None,:]**np.arange(1025)[:,None])
 # For l>=K, polynomial annihilation; repeated eigenvalues handled via recurrence, not distinct-mode fit.
 roots=[le,ls,lc];poly=np.poly(roots);z=sum(poly[i]*C[K+3-i:1025-i] for i in range(4));ck(e,'spectral_recurrence',z,0,1e-9)
 # Coupling TV <= le^floor(l/2)+ls^ceil(l/2) by env coupling then reset; normalized ACF tail bound.
 rng=np.ptp(vals.reshape(-1,7),axis=0);mx=np.max(abs(v.reshape(-1,7)),axis=0)
 tail=(2*le**512/(1-le)+2*ls**512/(1-ls))*rng*mx/C[0]
 tau=ac.sum(0);return dict(q=q,r=r,lambda_env=le,lambda_sys=ls,lambda_cross=lc,tau_exp_env=-1/math.log(le),tau_exp_sys=-1/math.log(ls),tau_exp_cross=-1/math.log(lc),stationary_mean=mu.tolist(),variance=C[0].tolist(),tau_plus=tau.tolist(),tail_bound=tail.tolist(),acf=ac[:257].tolist()),P,vals
def sim(q,r,rows,V,P,vals,seed):
 # Independent vectorized direct stochastic process, no sparse transition sampling.
 N=len(rows);arms=np.array([int(x['h']>0) for x in rows]);idx=[np.flatnonzero(arms==b) for b in range(2)];rng=np.random.default_rng(seed);n=131072
 x=np.unravel_index(rng.choice(P.size,p=P.ravel()),P.shape);sw=rng.random(n-1)<q;reset=rng.random(n-1)<r
 E=np.r_[x[0],(x[0]+np.cumsum(sw))%2].astype(int);b=np.flatnonzero(reset)+1;J=np.full(n,x[1],int);jdraw=np.array([rng.choice(idx[k]) for k in E[b]]);J[b]=jdraw
 last=np.maximum.accumulate(np.r_[0,np.where(reset,np.arange(1,n),0)])
 J=J[last];age=np.minimum(np.arange(n)-last+np.where(last==0,x[2],0),K);assert np.all(arms[J[b]]==E[b]) and np.all(age[b]==0)
 z=vals[E,J,age];v=z-z.mean(0);m=2*n;f=np.fft.rfft(v,n=m,axis=0);C=np.fft.irfft(f*f.conj(),n=m,axis=0)[:257]/(n-np.arange(257))[:,None];ac=C/C[0]
 return dict(seed=int(seed),ticks=n,switch_rate=float(sw.mean()),reset_rate=float(reset.mean()),mean=z.mean(0).tolist(),variance=C[0].tolist(),acf=ac.tolist(),env_lag1=float(ac[1,0]),sys_lag1=float(ac[1,1]),cross_lag1=float(ac[1,2]))
def main():
 t=time.monotonic();e={};rows,V=library();out=[];seed=np.random.default_rng(1170003);held=[]
 for q in [.02,.1,.25]:
  for r in [.05,.2,.4]:
   a,P,v=exact(q,r,rows,V,e);s=[sim(q,r,rows,V,P,v,int(seed.integers(0,2**63))) for _ in range(4)]
   a['simulation']=s;a['MC_rate_ci']=ci([[x['switch_rate'],x['reset_rate']] for x in s]).tolist();a['MC_lag1_ci']=ci([[x['env_lag1'],x['sys_lag1'],x['cross_lag1']] for x in s]).tolist();a['MC_acf_ci']=ci([x['acf'] for x in s]).tolist();a['MC_mean_ci']=ci([x['mean'] for x in s]).tolist()
   # Train core0..5 vs independent heldout core6..7 library; compare exact intrinsic eigenfunctions and actual observable projection.
   for label,ix in [('development',[i for i,x in enumerate(rows) if x['core']<6]),('heldout',[i for i,x in enumerate(rows) if x['core']>=6])]:
    h,_,_=exact(q,r,[rows[i] for i in ix],V[ix],e,False);held.append(dict(q=q,r=r,subset=label,paths=len(ix),tau_plus=h['tau_plus'],stationary_mean=h['stationary_mean'],variance=h['variance']))
   out.append(a);print('CLOCK',q,r,'tau',a['tau_exp_env'],a['tau_exp_sys'],'observed tau+',a['tau_plus'][3:6],'MC',a['MC_lag1_ci'][0],flush=True)
 np.savez_compressed(S/'CLOCK_LIBRARY117.npz',prefix=V)
 dump(S/'CLOCK117.json',dict(status='PASS_SCOPED',rows=out,library=rows,fields=['environment','path_tag','joint_tag','source_fraction','occupied_fraction','mean_mark','age_fraction'],heldout=held,raw_receipts={r['path']:r['sha256'] for r in rows},checks=e,library_sha=sha(S/'CLOCK_LIBRARY117.npz'),sim_ticks=9*4*131072,scope='Executed regenerative replay process with independent controller clocks, actual native recorded prefix values, not new native search or intrinsic physical timescale. Exact kernel and ACF, four independent MC streams per setting.',seconds=time.monotonic()-t))
 print('CHECKS',e,flush=True)
if __name__=='__main__':main()
