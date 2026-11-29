from path111 import *
PART=64;BATCH=16
def cat(q,u):
 c=np.cumsum(q,axis=-1);c[...,-1]=1.
 k=np.sum(u[...,None]>=c,axis=-1);assert np.max(k)<q.shape[-1];return k
def prob_y(y,alpha=1.):
 return (np.eye(9)[y].sum(1)+alpha/9)/(y.shape[1]+alpha)
def scores(p,y):
 return np.stack([-np.log(p[np.arange(len(y)),y]),np.sum((p-np.eye(p.shape[1])[y])**2,1)],1)
def pscore(x):
 p=np.eye(9)[x].mean(1);return p
def one_batch(a,models,g,b,h0,seed,e):
 P=a['prior'];sm=sector_mask(P,a['sources']);n=len(P);base=init(a,h0);L=min(64,b-h0)
 if L<8:return {}
 # Common independent variates across candidate models, fresh at each wave.
 rng=np.random.default_rng(seed);U=rng.random((L//4,n*PART,4));V=rng.random(U.shape)
 init_o,init_y=obs(base,P,sm,h0);P2=np.repeat(P,PART,axis=0);sm2=np.repeat(sm,PART,axis=0);res={};first=None
 for j,name in enumerate(MODELS):
  s=[np.repeat(x,PART,axis=0) for x in base];out={}
  for k,h in enumerate(range(h0,h0+L,4)):
   p,_=root_law(s,P2,h);A=cat(np.broadcast_to(p[:,None,:],(len(p),4,p.shape[1])),U[k]);i=indices(A);assert np.all(P2[i,A]>0)
   x=features(s,P2,sm2,h,A)[j];q=models[f'{g}_{name}'][x];z0=cat(q,V[k]);z,d=decode(z0)
   if k==0:
    C=sm2[i,A].sum(1).reshape(n,PART);J=3*C+np.digitize(z.mean(1).reshape(n,PART),[-.2,.2])
    if first is None:first=C.copy()
    else:assert np.array_equal(first,C)
    qj=(np.eye(15)[J].sum(1)+1/15)/(PART+1)
    out['first_joint']=qj;out['first_count_mean']=C.mean(1)
    out['invalid_depth']=(d[(s[0][i,A]==0)&(np.concatenate([np.zeros((len(A),1),bool),np.stack([np.any(A[:,:k0]==A[:,k0,None],axis=1) for k0 in range(1,4)],1)],1)==False)]>1).sum()
   update(s,A,z,d);assert np.all(s[0].sum(1)==h+4)
   h1=h+4-h0
   if h1 not in H:continue
   X,Y=obs(s,P2,sm2,h+4);X=X.reshape(n,PART,5);Y=Y.reshape(n,PART)
   out[h1]=dict(p=prob_y(Y),mean=X.mean(1),half1=prob_y(Y[:,:PART//2]),half2=prob_y(Y[:,PART//2:]))
  res[name]=out
 return res
def baseline(a,g,h0,h1,baseline_model,e):
 t=h0//8-1;h=h1//8;y=a['features'][:,t,0].astype(int);p=a['features'][:,t,1];v=a['features'][:,t,2]
 st=9*y+3*np.digitize(p,[1/16,1/4])+np.digitize(v,[.05,.25])
 out=[]
 for name,s0,d in [('clock',y,1),('PV',st,9)]:
  K=baseline_model[f'T{g}_{name}'];Q=K[t].copy()
  for k in range(t+1,t+h):Q=Q@K[k]
  z=Q[s0].reshape(len(y),9,d).sum(2);ck(e,'baseline_norm',z.sum(1),1);out.append(z)
 return out
def main():
 t=time.monotonic();e={};models=load(S/'MODELS111.npz');bl=load(B/'mqft_restore110_20261129'/'MODELS110.npz');fr=read(S/'MODEL_FREEZE111.json')
 assert sha(S/'MODELS111.npz')==fr['model_sha'];assert sha(B/'mqft_restore110_20261129'/'MODELS110.npz')==read(B/'mqft_restore110_20261129'/'MODEL_FREEZE110.json')['model_sha']
 rr=[];arrays={};cases=0;particle_starts=0;particle_waves=0;total_first=0
 for role in ['fresh','external']:
  for g in range(3):
   for b in [64,128]:
    a=load(S/f'DATA111_{role}_{g}_{b}.npz')
    # Every fresh trajectory; prespecified diagnostic subset of four? use first two reps external only.
    if role=='external':a=subset(a,a['meta'][:,4]<2)
    M=a['meta'];n=len(M);P=a['prior'];sm=sector_mask(P,a['sources'])
    assert n==(128 if role=='fresh' else 48);forecasts=[];first=[]
    for h0 in STARTS:
     if h0+8>b:continue
     chunks=[]
     for i in range(0,n,BATCH):
      d=subset(a,slice(i,i+BATCH));res=one_batch(d,models,g,b,h0,11130000+(role=='external')*100000+g*10000+b*20+h0+i*5,e);chunks.append(res)
     particle_starts+=n*PART*3;particle_waves+=n*PART*3*(min(64,b-h0)//4);total_first+=n
     k=h0//4;C=a['waves'][:,k,0].astype(int);J=3*C+np.digitize(a['waves'][:,k,1]/4,[-.2,.2])
     j0=[]
     for name in MODELS:
      q=np.concatenate([r[name]['first_joint'] for r in chunks]);c=np.concatenate([r[name]['first_count_mean'] for r in chunks]);j0.append(dict(model=name,joint_score=stat(scores(q,J),M),count_mc_error=stat(c-4*a['sector_p'][:,k],M),unvisited_first_depth_gt1_simulated=int(sum(r[name]['invalid_depth'] for r in chunks))))
     # Actual same target R110 joint-wave baseline and exact count law.
     t0=h0//8-1;y=a['features'][:,t0,0].astype(int);s0=9*y+3*np.digitize(a['features'][:,t0,1],[1/16,1/4])+np.digitize(a['features'][:,t0,2],[.05,.25])
     qpv=bl[f'J{g}_PV'][t0-1,s0];qcl=bl[f'J{g}_clock'][t0-1,y]
     first.append(dict(start=h0,paths=n,models=j0,clock_joint_score=stat(scores(qcl,J),M),PV_joint_score=stat(scores(qpv,J),M),exact_count_score=stat(scores(bin4(a['sector_p'][:,k]),C),M)))
     for h1 in H:
      if h0+h1>b:continue
      Y=a['features'][:,(h0+h1)//8-1,0].astype(int);st=init(a,h0+h1);X,Y0=obs(st,P,sm,h0+h1)
      assert np.array_equal(Y,Y0);ck(e,'endpoint_p',X[:,2],a['features'][:,(h0+h1)//8-1,1],2e-12)
      pbase=baseline(a,g,h0,h1,bl,e);pp=pbase[:];mu=[];half=[];raw=[]
      for name in MODELS:
       w=[r[name][h1] for r in chunks];p=np.concatenate([r['p'] for r in w]);m=np.concatenate([r['mean'] for r in w]);a1=np.concatenate([r['half1'] for r in w]);a2=np.concatenate([r['half2'] for r in w])
       ck(e,'MC_prob_norm',p.sum(1),1);pp.append(p);mu.append(m);half.append(np.stack([scores(a1,Y),scores(a2,Y)],1))
      ll=np.stack([scores(p,Y) for p in pp],1);se=(np.stack(mu,1)-X[:,None,:])**2;half=np.stack(half,1)
      row=dict(start=h0,h=h1,paths=n,root_blocks=len(set(M[:,2])),scores_ci=stat(ll,M),squared_error_ci=stat(se,M),D_vs_C_ci=stat(ll[:,2]-ll[:,4],M),D_vs_M_ci=stat(ll[:,3]-ll[:,4],M),D_vs_PV_ci=stat(ll[:,1]-ll[:,4],M),M_vs_PV_ci=stat(ll[:,1]-ll[:,3],M),half_bank_score_ci=stat(half,M),root_scores=means(ll,M).tolist())
      forecasts.append(row);key=f'{role}_{g}_{b}_{h0}_{h1}';arrays[key]=np.stack(pp,1);arrays[key+'_mean']=np.stack(mu,1);arrays[key+'_Y']=Y;arrays[key+'_X']=X;cases+=n
    rr.append(dict(role=role,family=g,budget=b,paths=n,first_wave=first,forecasts=forecasts))
    print('ROLLOUT',role,g,b,[(v['start'],v['h'],v['D_vs_PV_ci'][0][0],v['D_vs_M_ci'][0][0]) for v in forecasts],flush=True)
 np.savez_compressed(S/'ROLLOUT111.npz',**arrays)
 dump(S/'ROLLOUT111.json',dict(status='PASS_SCOPED',groups=rr,models=['clock','PV']+MODELS,continuous_fields=['sector_occupancy','mean_mark','selector_sector_p','mark_variance','capped_depth_mean'],particles=PART,endpoint_cases=cases,particle_starts=particle_starts,simulated_particle_waves=particle_waves,first_wave_cases=total_first,checks=e,array_sha=sha(S/'ROLLOUT111.npz'),seconds=time.monotonic()-t,scope='Free rollout from actual initial state, approximate mark-depth kernel, no future observations. 64 particles per start/model, 1 uniform pseudocount; two half-bank scores; R110 external subset reps0,1. Not native searches or true path KL.'))
 print('ROLLOUT DONE',cases,particle_starts,particle_waves,e,flush=True)
if __name__=='__main__':main()
