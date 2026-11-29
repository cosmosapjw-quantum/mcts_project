from fit110 import *
from itertools import product,combinations
from collections import defaultdict
import gzip
from scipy.stats import binom
def losses(p,y):
 assert p.shape==(len(y),p.shape[1]) and np.all(p[np.arange(len(y)),y]>0)
 return np.stack([-np.log(p[np.arange(len(y)),y]),np.sum((p-np.eye(p.shape[1])[y])**2,1)],axis=-1)
def rm(a,M):
 return np.stack([a[M[:,2]==k].mean(0) for k in sorted(set(M[:,2]))])
def root_stats(a,M):
 q=rm(a,M);return ci(q).tolist(),q.tolist()
def kl(p,q):
 return np.sum(xlogy(p,p)-xlogy(p,q),axis=-1)
def positive_kl(p,q):
 m=p>0
 return float(np.sum(p[m]*np.log(p[m]/q[m])))
def decomp(p,model,s,w,e):
 # Pythagorean decomposition with empirical mixture of full conditional laws
 # in the actual heldout state cells. Descriptive exact finite sample identity.
 a=0.;b=0.;n=0.
 for z in np.unique(s):
  ix=s==z;ww=w[ix];p0=p[ix];q0=model[ix];r=np.average(p0,axis=0,weights=ww);ck(e,'same_cell_model',q0,q0[:1]);a+=float(ww@kl(p0,r));b+=float(ww@kl(np.broadcast_to(r,q0.shape),q0));n+=ww.sum()
 k=float(w@kl(p,model)/n);ck(e,'conditional_KL_decomp',k,(a+b)/n);return [k,a/n,b/n]
def coll(P,st,M,t0,e,paths):
 groups=defaultdict(list);pairs=0;neq=0;maxgap=-1.;best=None
 for i,(r,s) in enumerate(zip(M[:,2],st)):groups[(int(r),int(s))].append(i)
 for k,ix in groups.items():
  if len(ix)<2:continue
  p=P[ix];pairs+=len(ix)*(len(ix)-1)//2
  for i,j in combinations(ix,2):neq+=int(abs(P[i]-P[j])>1e-12)
  a=ix[int(np.argmin(p))];b=ix[int(np.argmax(p))];d=abs(P[a]-P[b])
  if d>maxgap:
   tv=.5*abs(bins(P[a])-bins(P[b])).sum();assert d<=tv+1e-12 and tv<=1-(1-d)**4+1e-12
   maxgap=d;best=dict(root=k[0],state=k[1],h=8*(t0+1),p=[float(P[a]),float(P[b])],TV=float(tv),paths=[paths[a],paths[b]])
 return pairs,neq,best
def evaluate(data,rows,model,g,co,b,err):
 M,F,W,P,A,Z=[data[k] for k in ['meta','features','waves','prob','actions','marks']]
 ix=(M[:,1]==g)&(M[:,0]==co);M=M[ix];F=F[ix];W=W[ix];P=P[ix];ss=states(F);Y=ss[0];paths=[r['path'] for r,i in zip(rows,ix) if i]
 n,T=Y.shape;assert len(paths)==n and len(set(M[:,2]))==(48 if co==3 else 24) and (b==128 or co==5)
 w=np.array([1/sum(M[:,2]==r) for r in M[:,2]]);w/=w.sum()
 endpoint=[];pred_records=[];colls=[]
 for h in HS:
  if T<=h+1:continue
  rr=[];dr=[];ext=[]
  for t in range(1,T-h):
   y=Y[:,t+h];ps=[];ds=[];ts=[]
   # Homogeneous baseline
   H0=model[f'H{g}'];p0=np.linalg.matrix_power(H0,h)[Y[:,t]];ps.append(p0)
   for name,d,e,st in zip(MODELS,DIMS,EX,ss):
    K=model[f'T{g}_{name}'];Q=K[t].copy()
    for u in range(t+1,t+h):Q=Q@K[u]
    q=Q[st[:,t]].reshape(n,9,e).sum(2);ck(err,'rollout_mass',q.sum(1),1)
    # independent row-vector propagation, not a future observation update
    vv=np.eye(d)[st[:,t]]
    for u in range(t,t+h):vv=vv@K[u]
    ck(err,'independent_rollout',q,vv.reshape(n,9,e).sum(2))
    d0=model[f'D{g}_{name}_{h}'][t-1,st[:,t]];ck(err,'direct_mass',d0.sum(1),1)
    ps.append(q);ds.append(d0);ts.append(losses(vv,st[:,t+h]))
   rr.append(np.stack([losses(p,y) for p in ps],axis=1));dr.append(np.stack([losses(p,y) for p in ds],axis=1));ext.append(np.stack(ts,axis=1))
   # independent scalar observed log loss and quadratic expression
   ck(err,'independent_Brier',rr[-1][:,:,1],np.stack([1-2*p[np.arange(n),y]+np.sum(p*p,1) for p in ps],1))
   pred_records.append(dict(horizon=8*h,start=8*(t+1),paths=n))
  r=np.stack(rr,1).mean(1);d=np.stack(dr,1).mean(1);e=np.stack(ext,1).mean(1)
  rc,r0=root_stats(r,M);dc,d0=root_stats(d,M);ec,e0=root_stats(e,M)
  endpoint.append(dict(h=8*h,starts=T-h-1,rows=n*(T-h-1),rollout_ci=rc,direct_ci=dc,extended_target_ci=ec,rollout_root=r0,direct_root=d0,extended_target_root=e0,PV_vs_clock_ci=ci(rm(r[:,1]-r[:,-1],M)).tolist(),PV_vs_lag2_ci=ci(rm(r[:,2]-r[:,-1],M)).tolist(),PV_vs_P_ci=ci(rm(r[:,3]-r[:,-1],M)).tolist(),PV_vs_V_ci=ci(rm(r[:,4]-r[:,-1],M)).tolist(),PV_direct_vs_rollout_ci=ci(rm(r[:,-1]-d[:,-1],M)).tolist(),direct_PV_vs_clock_ci=ci(rm(d[:,0]-d[:,-1],M)).tolist()))
 # One-wave observed joint and exact oracle count law. Keep different targets separate.
 joint=[];mark=[];count=[];kls=[];de=[];pv=[];single=[];oracles=[];bcheck=[]
 for t in range(1,T-1):
  k=2*(t+1);yy=3*W[:,k,0].astype(int)+np.digitize(W[:,k,1]/4,[-.2,.2]);C=yy//3;Z=yy%3;p=P[:,k];oracle=bins(p)
  ck(err,'independent_binomial',oracle,binom.pmf(np.arange(5)[None,:],4,p[:,None]));assert oracle.min()>0
  oracles.append(losses(oracle,C));jj=[];mm=[];cc=[];kk=[];bb=[];dd=[];ss0=[]
  for name,d,e,st in zip(MODELS,DIMS,EX,ss):
   x=st[:,t];q=model[f'J{g}_{name}'][t-1,x];q0=model[f'B{g}_{name}'][t-1,x];p0=model[f'M{g}_{name}'][t-1,x];p2=model[f'E{g}_{name}'][t-1,x]
   z=bins(p0);assert q.min()>0 and q0.min()>0 and z.min()>0
   jj.append(losses(q,yy));mm.append(losses(q.reshape(n,5,3).sum(1),Z));cc.append(losses(q0,C))
   kk.append(kl(oracle,q0));ss0.append(kl(oracle,z));dd.append(decomp(oracle,q0,x,w,err))
   b0=q0@(np.arange(5)**2)-(q0@np.arange(5))**2
   ck(err,'heldout_mix_var',b0,4*p0*(1-p0)+12*(p2-p0*p0))
   bb.append(np.stack([p0,p2-p0*p0,b0,4*p0*(1-p0)],1))
  joint.append(np.stack(jj,1));mark.append(np.stack(mm,1));count.append(np.stack(cc,1));kls.append(np.stack(kk,1));de.append(dd);single.append(np.stack(ss0,1));pv.append(np.stack(bb,1))
  c0=[]
  for name,st in zip(MODELS,ss):
   pa,ne,be=coll(p,st[:,t],M,t,err,paths);c0.append(dict(model=name,pairs=pa,unequal=ne,witness=be))
  colls.append(c0)
 def stat(x):return root_stats(np.stack(x,1).mean(1),M)
 jc,jr=stat(joint);mc,mr=stat(mark);cc,cr=stat(count);kc,kr=stat(kls);sc,sr=stat(single);oc,orr=stat(oracles);pc,pr=stat(pv)
 a=np.array(jr);k=np.array(kr);z=np.array(sr)
 collisions=[]
 for j,name in enumerate(MODELS):
  v=[x[j] for x in colls];w0=[x['witness'] for x in v if x['witness'] is not None]
  collisions.append(dict(model=name,pairs=sum(x['pairs'] for x in v),unequal=sum(x['unequal'] for x in v),max_gap_witness=max(w0,key=lambda x:abs(x['p'][0]-x['p'][1])) if w0 else None))
 one=dict(rows=n*(T-2),joint_ci=jc,joint_root=jr,mark_ci=mc,count_mixture_ci=cc,oracle_count_ci=oc,expected_KL_ci=kc,expected_KL_root=kr,single_binomial_KL_ci=sc,mixture_advantage_ci=ci(z-k).tolist(),decomposition_mean=np.mean(de,0).tolist(),mixture_moments_ci=pc,PV_joint_vs_clock_ci=ci(a[:,0]-a[:,-1]).tolist(),PV_joint_vs_lag2_ci=ci(a[:,1]-a[:,-1]).tolist(),PV_joint_vs_P_ci=ci(a[:,2]-a[:,-1]).tolist(),PV_count_KL_vs_clock_ci=ci(k[:,0]-k[:,-1]).tolist(),collision=collisions)
 return dict(family=g,cohort=co,budget=b,paths=n,roots=len(set(M[:,2])),endpoints=endpoint,one_wave=one)
def main():
 err={};t0=time.monotonic();fr=read(S/'MODEL_FREEZE110.json');assert sha(S/'MODELS110.npz')==fr['model_sha'] and sha(S/'HISTORY110_B128.npz')==fr['history_sha']
 with np.load(S/'MODELS110.npz') as z:models={k:z[k] for k in z.files}
 with np.load(S/'HISTORY110_B128.npz') as z:H={k:z[k] for k in z.files}
 hi=read(S/'HISTORY110_AUDIT.json')['raw_receipts'];fi=read(S/'FRESH110_AUDIT.json')['raw_receipts'];rr=[]
 for g,co in product(range(3),[3,4]):rr.append(evaluate(H,hi,models,g,co,128,err))
 for b in [64,128]:
  with np.load(S/f'FRESH110_B{b}.npz') as z:F={k:z[k] for k in z.files}
  rows=[r for r in fi if r['budget']==b];assert len(rows)==576
  for g in range(3):rr.append(evaluate(F,rows,models,g,5,b,err))
 assert len(rr)==12
 dump(S/'CLOSURE110.json',dict(status='PASS_SCOPED',models=MODELS,rollout_models=['homogeneous']+MODELS,horizons=[8*h for h in HS],metrics=['NLL','Brier'],groups=rr,checks=err,elapsed_s=time.monotonic()-t0,scope='Finite heldout endpoint and wave predictive diagnostics, not autonomous exact marked closure or physical relaxation. B64 independently acquired.'))
 print('EVAL DONE',err,flush=True)
 for r in rr:
  if r['cohort']==5:
   print('FRESH',r['family'],r['budget'],'ONE',r['one_wave']['joint_ci'][0], 'KL',r['one_wave']['expected_KL_ci'][0],'COLL',[r['one_wave']['collision'][i]['unequal'] for i in range(5)],flush=True)
   for v in r['endpoints']:print('END',v['h'],[x[0] for x in v['rollout_ci'][0]],v['PV_vs_clock_ci'],v['PV_vs_lag2_ci'],flush=True)
if __name__=='__main__':main()
