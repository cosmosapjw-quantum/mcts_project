from common106 import *
import gzip
from scipy.ndimage import label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
LS=[13,15,17,19,21];HS=[16,32,64];BT=[0.,10/3,8.,16.];GRID=np.arange(0,16.01,.5);TH=np.array([1.000001,2.,4.,8.,16.]);TGT=[0.,8.,16.]
FIELDS=['W','mean_score','Fisher','kappa3','entropy','beta2F','deltaF','S','bracket','S2_minus_bracket','Xmax','mark_mean','Xentropy_norm','Amax','Aentropy','native_surprisal','frozen_entropy_derivative']
TOPO=['finite_count','finite_lifetime_sum','finite_lifetime_max','essential_count','truncated_area','C1','C2','C4','C8','C16']
def topo(L,legal,v,verify=False):
 n=len(legal);r=n*v;pos=np.full(L*L,-1,int);pos[legal]=np.arange(n);nbr=[]
 for i in legal:
  a=[];y,x=divmod(i,L)
  for j in [i-1 if x>0 else -1,i+1 if x+1<L else -1,i-L if y>0 else -1,i+L if y+1<L else -1]:
   if j>=0 and pos[j]>=0:a.append(int(pos[j]))
  nbr.append(a)
 par=np.full(n,-1,int);birth=np.zeros(n);bars=[];order=np.argsort(-r,kind='stable')
 def root(i):
  while par[i]!=i:par[i]=par[par[i]];i=par[i]
  return i
 for i in order:
  par[i]=i;birth[i]=r[i]
  for j in nbr[i]:
   if par[j]<0:continue
   a,b=root(i),root(j)
   if a==b:continue
   if (birth[a],-a)<(birth[b],-b):a,b=b,a
   bars.append((birth[b],r[i]));par[b]=a
 ess=np.array([birth[i] for i in range(n) if par[i]==i]);bars=np.array(bars).reshape(-1,2);life=bars[:,0]-bars[:,1];assert life.min(initial=0)>-1e-12
 good=life>1e-12;cnt=np.array([np.count_nonzero((bars[:,0]>=t)&(bars[:,1]<t))+np.count_nonzero(ess>=t) for t in TH])
 a=np.r_[good.sum(),life[good].sum(),life[good].max(initial=0),len(ess),life.sum()+ess.sum(),cnt]
 er={}
 if verify:
  grid=np.full(L*L,-1.);grid[legal]=r
  for k,t in enumerate(TH):ck(er,'H0_threshold',cnt[k],label(grid.reshape(L,L)>=t)[1])
  ck(er,'H0_essential',len(ess),label(grid.reshape(L,L)>=0)[1])
  ii=[];jj=[];vv=[]
  for i,js in enumerate(nbr):
   for j in js:
    if j>i and min(r[i],r[j])>0:ii.append(i);jj.append(j);vv.append(-min(r[i],r[j]))
  tree=minimum_spanning_tree(csr_matrix((vv,(ii,jj)),shape=(n,n)))
  ck(er,'H0_area_forest',a[4],r.sum()+tree.sum(),1e-8)
 return a,er
def one(arg):
 L,r,meta=arg;f=B/r['path'];assert f.stat().st_size==r['bytes'] and sha(f)==r['sha256']
 with gzip.open(f,'rt') as z:hd,row,end=map(json.loads,z)
 tr=row['trace'];sp=tr['spec'];h=r['budget'];beta=float(sp['root_law']['beta_p'][0]);assert sp['budget']==h==end['backups'] and sp['seed']==r['seed']
 es=sorted(tr['replicas'][0]['events'],key=lambda e:e['root_selection']['clock']);assert len(es)==h
 legal=np.flatnonzero(np.array(tr['root']['board'])==0);n=len(legal);e={};p=[];s=[];k=[];marks=[]
 for j,ev in enumerate(es):
  law=ev['root_selection']['law'];a=np.array(law['actions']);o=np.argsort(a);v=np.array(law['p'])[o];ss=np.array(law['scores'])[o];assert np.array_equal(a[o],legal) and law['t']==j and all(law['active']) and law['logit_h']==0 and a[law['picked']]==ev['actions'][0]
  ck(e,'raw_p',soft(beta*ss),v);p.append(v);s.append(ss-ss.mean());k.append(np.searchsorted(legal,ev['actions'][0]));m=ev['root_value'];assert m==(-1)**len(ev['actions'])*ev['leaf_value'];marks.append(m)
 p=np.array(p);s=np.array(s);k=np.array(k);marks=np.array(marks);w=logsumexp(beta*s,axis=1)-np.log(n);mu=(p*s).sum(1);vv=(p*(s-mu[:,None])**2).sum(1);k3=(p*(s-mu[:,None])**3).sum(1);hh=H(p);ck(e,'entropy_identity',hh,np.log(n)+w-beta*mu)
 d=s[np.arange(h),k]-mu;S0=d.cumsum();V0=vv.cumsum();lr=[]
 for b in TGT:lr.append(((b-beta)*s[np.arange(h),k]-logsumexp(b*s,axis=1)+logsumexp(beta*s,axis=1)).cumsum())
 lr=np.array(lr).T;rows=[];F=[];top=[];ref=[];sh=[]
 for t in HS:
  if t>h:continue
  A=p[:t].mean(0);X=np.bincount(k[:t],minlength=n)/t;v=np.array([w[:t].mean(),mu[:t].mean(),vv[:t].mean(),k3[:t].mean(),hh[:t].mean(),beta**2*vv[:t].mean(),-w[:t].mean()/beta if beta else 0.,S0[t-1],V0[t-1],S0[t-1]**2-V0[t-1],X.max(),marks[:t].mean(),float(H(X)/np.log(n)),A.max(),float(H(A)),float(-np.log(p[np.arange(t),k[:t]]).mean()),-beta*vv[:t].mean()])
  snap=s[t-1];pp=soft(GRID[:,None]*snap);m=pp@snap;f0=np.sum(pp*(snap-m[:,None])**2,1);kap=np.sum(pp*(snap-m[:,None])**3,1);ent=H(pp);W=logsumexp(GRID[:,None]*snap,axis=1)-np.log(n)
  ck(e,'grid_entropy',ent,np.log(n)+W-GRID*m);F.append(np.stack([W,m,f0,kap,ent,GRID**2*f0,pp.max(1)],1))
  # finite-difference frozen entropy and curvature on declared actual beta, selected representative paths
  if meta[4]==0:
   eps=1e-5;pp1=soft((beta+eps)*snap);pp0=soft((beta-eps)*snap);pc=soft(beta*snap);mc=pc@snap;vc=pc@((snap-mc)**2)
   ck(e,'frozen_entropy_fd',(H(pp1)-H(pp0))/(2*eps),-beta*vc,1e-6)
  verify=meta[0]==3 or (L==21 and meta[0]==2 and h==64)
  ss=[];z0=[]
  for a0,z in enumerate([A,X]):
   q,er=topo(L,legal,z,verify)
   for name,val in er.items():e[name]=max(e.get(name,0.),val)
   ss.append(q)
   if (meta[0]==2 and h==64 and t==64) or (h==16 and t==16 and meta[0] in (0,3) and meta[2]==1 and meta[3]==1):
    rng=np.random.default_rng(np.random.SeedSequence([106,L,*[int(x) for x in meta],a0]));v0=np.stack([topo(L,legal,rng.permutation(z))[0] for _ in range(8)]);z0.append(v0.mean(0))
  top.append(ss);sh.append(z0 if z0 else np.zeros((2,len(TOPO))))
  rows.append(np.r_[v,lr[t-1]]);full=np.zeros((2,L*L));full[:,legal]=[A,X];ref.append(full)
 return meta,rows,F,top,sh,ref,e
def main():
 start=time.monotonic();src={};err={};raw={};P0=B/'mqft_restore87_20261128';P1=B/'mqft_restore76_20261127';m=read(B/'mqft_restore98_20261128'/'RUN_MANIFEST98.json');m76=read(P1/'RUN_MANIFEST76.json');rr76={r['path']:r['sha256'] for r in m76['raw_receipts']}
 for n,f in [(76,'CRITICAL76.json'),(76,'ORIGINAL_CLAIM_AUDIT76.json'),(87,'CRITICAL87.json'),(87,'ERRATUM86.json'),(92,'SUMMARY92.json'),(99,'FITS99.json'),(103,'SUMMARY103.json'),(105,'SUMMARY105.json')]:pin(n,f,src)
 old=np.load(pin(103,'MEASURE103.npz',src));arr={};groups=[];cg=[];total=0;draws=0;cp=0;shn=0
 for L in LS:
  a=P0/f'AUDIT_L{L}.json';k=str(a.relative_to(B));assert sha(a)==m['inputs'][k];src[k]=sha(a);rs=read(a)['raw_receipts']
  a1=read(pin(76,f'AUDIT_L{L}.json',src));p1=pin(76,f'SCALE_L{L}.npz',src);assert sha(p1)==a1['array_sha256'];o1=np.load(p1)
  args=[(L,r,[r[k] for k in ['cohort','core','arm','beta_index','rep','budget']]+[1.4]) for r in rs]
  for i,r in enumerate(a1['raw_receipts']):
   if r['campaign']!='cpuct':continue
   z=o1['meta'][i];args.append((L,r,[3,int(z[0]),int(z[1]),1,int(z[6]),16,float(z[4])]))
  assert len(args)==928
  M=[];V=[];F=[];T=[];SH=[];ix={tuple(x):i for i,x in enumerate(old[f'M{L}'])};Z=old[f'Z{L}'];i1={tuple(v):i for i,v in enumerate(o1['meta'])}
  with cf.ProcessPoolExecutor(max_workers=12) as pool:
   for arg,res in zip(args,pool.map(one,args,chunksize=3)):
    _,r,meta=arg;mm,v,f,t,sh,ref,e=res;assert mm==meta;raw[r['path']]=r['sha256'];draws+=r['budget']
    for key,val in e.items():err[key]=max(err.get(key,0.),val)
    if mm[0]==3:
     assert rr76[r['path']]==r['sha256'];cp+=1;ii=i1[(mm[1],mm[2],16,10/3,mm[6],0.,mm[4])];ck(err,'R76_cpuct_AX',ref[0],np.stack([o1['A'][ii],o1['X'][ii]]))
    else:assert m['prior_raw_receipts'][r['path']]==r['sha256']
    for j,h in enumerate([h for h in HS if h<=mm[5]]):
     if mm[0]!=3:ck(err,'R103_AX',ref[j],Z[ix[tuple(mm[:6]+[h])],:2]);total+=1
     M.append(mm+[h]);V.append(v[j]);F.append(f[j]);T.append(t[j]);SH.append(sh[j])
     shn+=int((mm[0]==2 and mm[5]==64 and h==64) or (mm[5]==16 and h==16 and mm[0] in (0,3) and mm[2]==1 and mm[3]==1))
  M=np.array(M);V=np.array(V);F=np.array(F);T=np.array(T);SH=np.array(SH);assert len(M)==2144
  arr.update({f'M{L}':M,f'V{L}':V,f'F{L}':F,f'T{L}':T,f'SH{L}':SH})
  for co,arm,bi,bud,c,h in sorted(set(tuple(x[[0,2,3,5,6,7]]) for x in M)):
   z=np.all(M[:,[0,2,3,5,6,7]]==[co,arm,bi,bud,c,h],1);roots=[z&(M[:,1]==k) for k in range(8)];r0=dict(L=L,cohort=int(co),arm=int(arm),bi=int(bi),budget=int(bud),c=float(c),h=int(h),reps=int(z.sum()/8),ci=ci([V[i].mean(0) for i in roots]).tolist(),frozen_ci=ci([F[i].mean(0) for i in roots]).tolist(),topo_ci=ci([T[i].mean(0) for i in roots]).tolist(),shuffle_delta_ci=ci([(T[i]-SH[i]).mean(0) for i in roots]).tolist() if (co==2 and bud==64 and h==64) or (bud==16 and h==16 and co in (0,3) and arm==1 and bi==1) else None)
   groups.append(r0)
  print('L',L,total,cp,draws,shn,flush=True)
 assert len(raw)==4640 and total==10400 and cp==320 and draws==220160 and shn==1280 and len(groups)==410
 np.savez_compressed(S/'PHASE106.npz',**arr)
 dump(S/'PHASE106.json',dict(status='PASS_SCOPED',raw_receipts=raw,source_hashes=src,checks=err,paths=4640,draws=draws,prefixes=10720,cpuct_paths=cp,groups=groups,fields=FIELDS,topo_fields=TOPO,grid=GRID.tolist(),thresholds=TH.tolist(),targets=TGT,shuffle_prefixes=shn,array_sha=sha(S/'PHASE106.npz'),elapsed_s=time.monotonic()-start,scope='Frozen score reference, actual adaptive likelihood and legal-graph H0, not physical criticality.'))
 print('DONE',err,flush=True)
if __name__=='__main__':main()
