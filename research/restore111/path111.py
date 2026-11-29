from marked111 import *
from math import comb
STARTS=[16,32,64];H=[8,16,32,64]
def init(a,h):
 s=state(a['prior'])
 update(s,a['actions'][:,:h],a['marks'][:,:h],a['depth'][:,:h])
 return s
def obs(s,P,sm,h):
 n,w,s2,d=s;p,_=root_law(s,P,h);m=w.sum(1)/h;c=(n*sm).sum(1)/h;v=s2.sum(1)/h-m*m
 y=3*np.digitize(c,[1/16,1/4])+np.digitize(m,[-.2,.2])
 return np.stack([c,m,(p*sm).sum(1),v,d.sum(1)/h],1),y
def means(a,M):
 return np.stack([a[M[:,2]==i].mean(0) for i in sorted(set(M[:,2]))])
def stat(x,M):return ci(means(x,M)).tolist()
def bin4(p):return np.stack([comb(4,k)*p**k*(1-p)**(4-k) for k in range(5)],-1)
def marginal(q,k):
 q=q.reshape(*q.shape[:-1],21,4)
 z=k//4;d=k%4
 a=q.sum(-1);b=q.sum(-2)
 return np.stack([-np.log(np.take_along_axis(a,z[...,None],axis=-1)[...,0]),-np.log(np.take_along_axis(b,d[...,None],axis=-1)[...,0])],-1)
def evaluate(a,models,role,g,b,co,e):
 M=a['meta'];n=len(M);P=a['prior'];sm=sector_mask(P,a['sources']);out=[];errs=[];initial=[];allrecords=[]
 for h0 in STARTS:
  if h0+8>b:continue
  st=init(a,h0);sq=[v.copy() for v in st];n0=st[0].copy()
  marks=[];fullmarks=[];sel=[];kl=[];bounds=[];obsdiff=[];count_kl=[]
  for h in range(h0,min(b,h0+64),4):
   A=a['actions'][:,h:h+4];Z=a['marks'][:,h:h+4];D=a['depth'][:,h:h+4];k=encode(Z,D);z,d=decode(k)
   p,s=root_law(st,P,h);q,ss=root_law(sq,P,h);i=indices(A)
   ck(e,'true_selected',p[i,A],a['picked_p'][:,h:h+4],2e-12)
   ck(e,'true_sector',(p*sm).sum(1),a['sector_p'][:,h//4],2e-12)
   if h==h0:
    ck(e,'initial_selector',p,q);ck(e,'initial_count_law',bin4((p*sm).sum(1)),bin4((q*sm).sum(1)))
    initial.append(dict(h=h0,paths=n,sector_KL=float(np.max(abs(KL(bin4((p*sm).sum(1)),bin4((q*sm).sum(1))))))))
   assert np.array_equal(st[0],sq[0]);f=st[0];post=f-n0;bound=np.divide(.05*post,f,out=np.zeros(f.shape,float),where=f>0)
   assert np.max(abs(s-ss)-bound)<=1e-6
   delta=np.where(P>0,ss-s,0.);mx=np.where(P>0,delta,-np.inf).max(1);mn=np.where(P>0,delta,np.inf).min(1);spread=mx-mn
   # score-perturbation identity, and conditional four-root-choice KL upper bound.
   kl0=KL(p,q);tmp=logsumexp(np.where(P>0,np.log(np.where(p>0,p,1.))+BETA*delta,-np.inf),axis=1)-BETA*np.sum(p*delta,axis=1)
   ck(e,'softmax_KL_identity',kl0,tmp,2e-12);assert kl0.min()>-1e-12
   bb=BETA**2*spread**2/8;assert np.max(kl0-bb)<1e-11 and bb.max()<1/72+1e-6
   kl.append(kl0);bounds.append(bb);sel.append(np.stack([-np.log(p[i,A]).mean(1),-np.log(q[i,A]).mean(1)],1))
   count_kl.append(KL(bin4((p*sm).sum(1)),bin4((q*sm).sum(1))))
   obsdiff.append(np.stack([abs(st[1]-sq[1]).max(1),abs(delta).max(1),abs(p-q).sum(1)/2],1))
   ix=features(sq,P,sm,h,A);ix0=features(st,P,sm,h,A);m=[];m0=[]
   for j,name in enumerate(MODELS):
    v=models[f'{g}_{name}'][ix[j]];v0=models[f'{g}_{name}'][ix0[j]]
    c=-np.log(np.take_along_axis(v,k[...,None],axis=-1)[...,0]);c0=-np.log(np.take_along_axis(v0,k[...,None],axis=-1)[...,0])
    m.append(np.concatenate([c[...,None],marginal(v,k)],-1).mean(1));m0.append(np.concatenate([c0[...,None],marginal(v0,k)],-1).mean(1))
   marks.append(np.stack(m,1));fullmarks.append(np.stack(m0,1))
   assert np.max(abs(Z-z))<.05+1e-12
   update(st,A,Z,D);update(sq,A,z,d)
   for h1 in H:
    if h+4-h0!=h1:continue
    mark=np.stack(marks,1).mean(1);full=np.stack(fullmarks,1).mean(1);sp=np.stack(sel,1).mean(1)
    total=mark[:,:,0]+sp[:,1,None]
    out.append(dict(start=h0,h=h1,paths=n,root_blocks=len(set(M[:,2])),mark_projected_ci=stat(mark,M),mark_full_state_ci=stat(full,M),total_path_per_event_ci=stat(total,M),selector_ci=stat(sp,M),selector_excess_ci=stat(sp[:,1]-sp[:,0],M),selector_KL_per_event_ci=stat(np.stack(kl,1).mean(1),M),selector_path_upper_empirical_ci=stat(4*np.stack(kl,1).sum(1),M),selector_Hoeffding_sum_ci=stat(4*np.stack(bounds,1).sum(1),M),count_KL_per_wave_ci=stat(np.stack(count_kl,1).mean(1),M),M_vs_C_ci=stat(total[:,0]-total[:,1],M),D_vs_M_ci=stat(total[:,1]-total[:,2],M),D_vs_C_ci=stat(total[:,0]-total[:,2],M),root_values=means(total,M).tolist()))
  errs.append(dict(start=h0,max_score_error=float(np.max(np.stack(obsdiff,1)[:,:,1])),max_selector_TV=float(np.max(np.stack(obsdiff,1)[:,:,2])),max_selector_KL=float(np.max(kl)),max_count_KL=float(np.max(count_kl)),max_Hoeffding=float(np.max(bounds)),path_cases=len(sel)*n,events=len(sel)*4*n))
 return dict(role=role,family=g,budget=b,cohort=co,paths=n,initial=initial,forecasts=out,errors=errs)
def main():
 t=time.monotonic();e={};fr=read(S/'MODEL_FREEZE111.json');assert sha(S/'MODELS111.npz')==fr['model_sha'] and sha(S/'marked111.py')==fr['fit_code_sha']
 models=load(S/'MODELS111.npz');rr=[]
 for role in ['old','external','fresh']:
  for g in range(3):
   for b in ([128] if role=='old' else [64,128]):
    a=load(S/f'DATA111_{role}_{g}_{b}.npz')
    for co in ([3,4] if role=='old' else [5 if role=='external' else 6]):
     z=subset(a,a['meta'][:,0]==co);r=evaluate(z,models,role,g,b,co,e);rr.append(r)
     print('PATH',role,g,b,co,len(z['meta']),[(x['start'],x['h'],x['D_vs_M_ci'][0]) for x in r['forecasts']],flush=True)
 dump(S/'PATH111.json',dict(status='PASS_SCOPED',groups=rr,models=MODELS,checks=e,seconds=time.monotonic()-t,scope='Normalized projected joint action-symbol path likelihood starting from exact observed state. Full-state emission conditional score separate. Exact oracle selector KL conditional on full histories bounds only projected selector component by convexity; no true joint path KL without conditional mark entropy.'))
 print('PATH DONE',len(rr),e,flush=True)
if __name__=='__main__':main()
