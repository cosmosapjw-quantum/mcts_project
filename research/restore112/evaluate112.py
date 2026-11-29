from support112 import *
STARTS=[16,32,64];HS=[8,16,32,64];PART=64
def dataset(role,g,b):
 t=load(S/f'TOPOLOGY112_{role}_{g}_{b}.npz')
 a=load(S/f'DATA112_fresh_{g}_{b}.npz') if role=='fresh' else load(R/f'DATA111_{dict(old="old",r110="external",r111="fresh")[role]}_{g}_{b}.npz')
 assert np.array_equal(t['meta'],a['meta'])
 a.update({k:v for k,v in t.items() if k!='meta'});return a
def init(a,h):
 s=state6(a['prior']);update6(s,a['actions'][:,:h],a['marks'][:,:h],a['depth'][:,:h]);return s
def obs(s,P,sm,h):
 n,w,s2,d,mx=s;p,_=root_law(s[:4],P,h);m=w.sum(1)/h;c=(n*sm).sum(1)/h;v=s2.sum(1)/h-m*m;y=3*np.digitize(c,[1/16,1/4])+np.digitize(m,[-.2,.2])
 return np.stack([c,m,(p*sm).sum(1),v,d.sum(1)/h],1),y
def means(x,M):return np.stack([x[M[:,2]==k].mean(0) for k in sorted(set(M[:,2]))])
def stat(x,M):return ci(means(x,M)).tolist()
def loss(p,y):return np.stack([-np.log(p[np.arange(len(y)),y]),np.sum((p-np.eye(p.shape[1])[y])**2,1)],1)
def kl(p,q):return np.sum(xlogy(p,p)-xlogy(p,q),axis=-1)
def bin4(p):return np.stack([math.comb(4,k)*p**k*(1-p)**(4-k) for k in range(5)],-1)
def prepare(s,P,sm,term,h,A,models,g,j):
 ix=features(s[:4],P,sm,h,A)[j if j<3 else 1];q=models[f'{g}_{MODELS[j] if j<3 else "M"}'][ix]
 i=indices(A);n=s[0][i,A];m=s[4][i,A];t=term[i,A];last,r=repeat_info(A)
 qs,mass,ok=restrict(q,n,m,t)
 return q,qs,mass,ok,n,m,t,last,r
def apply_step(prep,h,k,syms,models,g,j):
 q,qs,mass,ok,n,m,t,last,r=prep
 if j<3:return q[:,k]
 p=qs[:,k].copy()
 if j==3:return p
 i=np.arange(len(p));last0=last[:,k];copy=(last0>=0)&(n[:,k]==0)&(t[:,k]==2);visit=(last0>=0)&(n[:,k]>0)&(t[:,k]==2);old=syms[i,np.maximum(last0,0)]
 if copy.any():
  assert np.all(ok[i[copy],k,old[copy]]);p[copy]=0;p[i[copy],old[copy]]=1
 if j==5 and visit.any():
  a=i[visit];lam=models[f'J{g}'][jids(h,n[a,k],m[a,k],r[a,k])];assert np.all(ok[a,k,old[a]])
  p[a]*=1-lam[:,None];p[a,old[a]]+=lam
 return p
def path(a,models,role,g,b,co,e):
 M=a['meta'];P=a['prior'];sm=sector_mask(P,a['sources']);term=a['term'];n=len(M);out=[];d0=[]
 for h0 in STARTS:
  if h0+8>b:continue
  s=init(a,h0);truth=[v.copy() for v in s];parts=[];gain=[];dep=[];selkl=[]
  for h in range(h0,min(h0+64,b),4):
   A=a['actions'][:,h:h+4];Z=a['marks'][:,h:h+4];D=a['depth'][:,h:h+4];sym=encode(Z,D);zz,dd=decode(sym)
   p,_=root_law(s[:4],P,h);p0,_=root_law(truth[:4],P,h);i=indices(A);ck(e,'native_selector',p0[i,A],a['picked_p'][:,h:h+4],2e-12)
   nll=-np.log(p[i,A]);mark=[];mass0=None;maskcopy=None;copy0=None
   for j in range(6):
    prep=prepare(s,P,sm,term,h,A,models,g,j);q,qs,mass,ok,nn,mm,tt,last,r=prep
    assert np.array_equal(nn,a['pre_n'][:,h:h+4]) and np.array_equal(mm,a['pre_max'][:,h:h+4])
    assert np.all(np.take_along_axis(ok,sym[...,None],2)[...,0]);mark0=[]
    for k in range(4):
     q1=apply_step(prep,h,k,sym,models,g,j);ck(e,'pmf_norm',q1.sum(1),1);assert np.min(q1[np.arange(n),sym[:,k]])>0
     mark0.append(-np.log(q1[np.arange(n),sym[:,k]]))
    m0=np.stack(mark0,1);mark.append(m0)
    if j==3:mass0=-np.log(mass);maskcopy=(last>=0)&(nn==0)&(tt==2);copy0=np.where(maskcopy,m0,0)
   mark=np.stack(mark,2)
   ck(e,'support_gain',mark[:,:,1]-mark[:,:,3],mass0,2e-12);ck(e,'copy_gain',mark[:,:,3]-mark[:,:,4],copy0,2e-12)
   assert np.min(mark[:,:,1]-mark[:,:,3])>=-1e-12 and np.min(mark[:,:,3]-mark[:,:,4])>=-1e-12
   parts.append((mark+nll[...,None]).mean(1));gain.append(np.stack([mass0.mean(1),copy0.mean(1)],1));selkl.append(kl(p0,p));dep.append(np.stack([maskcopy.sum(1),((last>=0)&(nn>0)&(tt==2)).sum(1)],1))
   update6(s,A,zz,dd);update6(truth,A,Z,D)
   dh=h+4-h0
   if dh not in HS:continue
   v=np.stack(parts,1).mean(1);g0=np.stack(gain,1).mean(1);out.append(dict(start=h0,h=dh,paths=n,root_blocks=len(set(M[:,2])),NLL_ci=stat(v,M),support_copy_gain_ci=stat(g0,M),S_vs_M_ci=stat(v[:,1]-v[:,3],M),T_vs_S_ci=stat(v[:,3]-v[:,4],M),J_vs_T_ci=stat(v[:,4]-v[:,5],M),T_vs_M_ci=stat(v[:,1]-v[:,4],M),T_vs_D_ci=stat(v[:,2]-v[:,4],M),selector_KL_ci=stat(np.stack(selkl,1).mean(1),M),copy_events=int(np.stack(dep,1)[:,:,0].sum()),visited_repeat_events=int(np.stack(dep,1)[:,:,1].sum()),root_scores=means(v,M).tolist()))
  d0.append(dict(start=h0,waves=len(parts)*n,events=len(parts)*n*4))
 return dict(role=role,family=g,budget=b,cohort=co,paths=n,forecasts=out,coverage=d0)
def cat(p,u):
 q=np.cumsum(p,axis=-1);q[...,-1]=1.;k=np.sum(u[...,None]>=q,axis=-1);assert np.max(k)<p.shape[-1];return k
def prob_y(y):return (np.eye(9)[y].sum(1)+1/9)/(y.shape[1]+1)
def simulate(a,models,g,b,h0,seed,e):
 P=a['prior'];sm=sector_mask(P,a['sources']);term=a['term'];n=len(P);base=init(a,h0);L=min(b-h0,64);rng=np.random.default_rng(seed)
 U=rng.random((L//4,n*PART,4));V=rng.random(U.shape);P2=np.repeat(P,PART,0);sm2=np.repeat(sm,PART,0);tt=np.repeat(term,PART,0)
 out={};firstA=None
 for j,name in enumerate(MODELS):
  s=[np.repeat(x,PART,0) for x in base];res={};viol=np.zeros(2,np.int64);eligible=np.zeros(2,np.int64)
  for u,h in enumerate(range(h0,h0+L,4)):
   p,_=root_law(s[:4],P2,h);A=cat(np.broadcast_to(p[:,None,:],(len(p),4,p.shape[1])),U[u]);i=indices(A);assert np.all(P2[i,A]>0)
   prep=prepare(s,P2,sm2,tt,h,A,models,g,j);q,qs,mass,ok,nn,mm,t,last,r=prep;syms=np.zeros(A.shape,int)
   for k in range(4):
    v=apply_step(prep,h,k,syms,models,g,j);syms[:,k]=cat(v,V[u,:,k])
   z,d=decode(syms)
   v0=~np.take_along_axis(ok,syms[...,None],2)[...,0];eligible[0]+=A.size;viol[0]+=v0.sum()
   copy=(last>=0)&(nn==0)&(t==2);earlier=syms[np.arange(len(A))[:,None],np.maximum(last,0)];eligible[1]+=copy.sum();viol[1]+=np.sum(copy&(syms!=earlier))
   if j>=3:assert not v0.any()
   if j>=4:assert not np.any(copy&(syms!=earlier))
   if u==0:
    if firstA is None:firstA=A.copy()
    else:assert np.array_equal(A,firstA)
    C=sm2[i,A].sum(1).reshape(n,PART);J=3*C+np.digitize(z.mean(1).reshape(n,PART),[-.2,.2])
    res['joint']=(np.eye(15)[J].sum(1)+1/15)/(PART+1)
   update6(s,A,z,d);assert np.all(s[0].sum(1)==h+4)
   dh=h+4-h0
   if dh not in HS:continue
   X,Y=obs(s,P2,sm2,h+4);X=X.reshape(n,PART,5);Y=Y.reshape(n,PART)
   res[dh]=dict(p=prob_y(Y),mean=X.mean(1),half1=prob_y(Y[:,:32]),half2=prob_y(Y[:,32:]))
  res['violations']=viol;res['eligible']=eligible;out[name]=res
 return out
def rollout(a,models,bl,role,g,b,e):
 M=a['meta'];n=len(M);P=a['prior'];sm=sector_mask(P,a['sources']);out=[];first=[];vi=np.zeros((6,2),np.int64);el=vi.copy();ps=0;pw=0
 for h0 in STARTS:
  if h0+8>b:continue
  chunks=[]
  for i in range(0,n,16):
   d=subset(a,slice(i,i+16));chunks.append(simulate(d,models,g,b,h0,11230000+(role!='fresh')*100000+g*10000+b*20+h0+i*5,e))
  ps+=n*PART*6;pw+=n*PART*6*min(64,b-h0)//4
  k=h0//4;Y=3*a['waves'][:,k,0].astype(int)+np.digitize(a['waves'][:,k,1]/4,[-.2,.2])
  j0=[]
  for j,name in enumerate(MODELS):
   q=np.concatenate([c[name]['joint'] for c in chunks]);j0.append(stat(loss(q,Y),M));vi[j]+=sum((c[name]['violations'] for c in chunks),np.zeros(2,np.int64));el[j]+=sum((c[name]['eligible'] for c in chunks),np.zeros(2,np.int64))
  first.append(dict(start=h0,paths=n,joint_score_ci=j0))
  for dh in HS:
   if h0+dh>b:continue
   X,Y=obs(init(a,h0+dh),P,sm,h0+dh);assert np.array_equal(Y,a['features'][:,(h0+dh)//8-1,0])
   t=h0//8-1;h=dh//8;y=a['features'][:,t,0].astype(int);p=a['features'][:,t,1];v=a['features'][:,t,2]
   st=9*y+3*np.digitize(p,[1/16,1/4])+np.digitize(v,[.05,.25]);K=bl[f'T{g}_PV'];Q=K[t].copy()
   for l in range(t+1,t+h):Q=Q@K[l]
   pp=[Q[st].reshape(n,9,9).sum(2)];mu=[];half=[]
   for name in MODELS:
    r=[x[name][dh] for x in chunks];p=np.concatenate([x['p'] for x in r]);ck(e,'rollout_norm',p.sum(1),1);pp.append(p);mu.append(np.concatenate([x['mean'] for x in r]));half.append(np.stack([loss(np.concatenate([x['half1'] for x in r]),Y),loss(np.concatenate([x['half2'] for x in r]),Y)],1))
   ll=np.stack([loss(x,Y) for x in pp],1);se=(np.stack(mu,1)-X[:,None])**2
   out.append(dict(start=h0,h=dh,paths=n,root_blocks=len(set(M[:,2])),scores_ci=stat(ll,M),continuous_MSE_ci=stat(se,M),S_vs_M_ci=stat(ll[:,2]-ll[:,4],M),T_vs_S_ci=stat(ll[:,4]-ll[:,5],M),J_vs_T_ci=stat(ll[:,5]-ll[:,6],M),T_vs_M_ci=stat(ll[:,2]-ll[:,5],M),T_vs_PV_ci=stat(ll[:,0]-ll[:,5],M),half_bank_ci=stat(np.stack(half,1),M),root_scores=means(ll,M).tolist()))
 return dict(role=role,family=g,budget=b,paths=n,forecasts=out,first_wave=first,violations=vi.tolist(),eligible=el.tolist(),particle_starts=ps,particle_waves=pw)
def main():
 t=time.monotonic();e={};fr=read(S/'MODEL_FREEZE112.json');assert sha(S/'MODELS112.npz')==fr['model_sha'] and sha(S/'support112.py')==fr['fit_code_sha'];models=load(S/'MODELS112.npz')
 bl=load(B/'mqft_restore110_20261129'/'MODELS110.npz');pg=[];rg=[]
 for role in ['old','r110','r111','fresh']:
  for g in range(3):
   for b in ([128] if role=='old' else [64,128]):
    a=dataset(role,g,b)
    for co in ([3,4] if role=='old' else [dict(r110=5,r111=6,fresh=7)[role]]):
     x=subset(a,a['meta'][:,0]==co);pg.append(path(x,models,role,g,b,co,e));print('PATH',role,g,b,co,len(x['meta']),flush=True)
    if role in ('fresh','r111'):
     x=a if role=='fresh' else subset(a,a['meta'][:,4]<2)
     rg.append(rollout(x,models,bl,role,g,b,e));print('ROLL',role,g,b,len(x['meta']),flush=True)
 dump(S/'EVALUATION112.json',dict(status='PASS_SCOPED',path_models=MODELS,rollout_models=['PV']+MODELS,path_groups=pg,rollout_groups=rg,checks=e,seconds=time.monotonic()-t,scope='Same projected alphabet, frozen actual initial state; source support and exact unvisited copy, approximate visited repeat mixture. Free particle simulation separate from native.'))
 print('DONE',e,flush=True)
if __name__=='__main__':main()
