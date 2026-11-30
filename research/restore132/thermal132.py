from pathlib import Path
import numpy as np,math,json,csv,hashlib,time,gzip,itertools
from scipy.special import logsumexp,expit,xlogy
S=Path(__file__).resolve().parent;B=S.parent
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False,default=lambda v:v.item())+'\n')
def write(p,r):
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(r[0]),lineterminator='\n');w.writeheader();w.writerows(r)
R=read(S/'REGISTRATION.json');assert sha(S/'THEORY_REGISTERED132.md')==R['contract_sha']
bh,b0,bc=R['baths'];Nblock=R['blocks'];E=R['energy_star']
def stage(n,f):
 d=next(B.glob(f'mqft_restore{n}_20*'));p=d/f;assert sha(p)==R['source_hashes'][str(p.relative_to(B))];return read(p)
def gibbs(e,b):
 z=-b*np.asarray(e,float);return np.exp(z-logsumexp(z))
def ent(q):
 return float(-xlogy(q,q)-xlogy(1-q,1-q))
def kern(e,b,r):return (1-r)*np.eye(len(e))+r*gibbs(e,b)[None,:]
def rng(seed,*keys):return np.random.default_rng(np.random.SeedSequence([seed,*keys]))
def stat(x):
 x=np.asarray(x,float);return dict(mean=float(x.mean()),se=float(x.std(ddof=1)/np.sqrt(len(x))) if len(x)>1 else 0.,blocks=x.tolist())
def sample_stats(w):
 w=np.asarray(w,float);z=np.exp(w)
 return dict(mean=float(z.mean()),se=float(z.std(ddof=1)/np.sqrt(len(z))),ess=float(z.sum()**2/(z@z)),within2se=bool(abs(z.mean()-1)<=2*z.std(ddof=1)/np.sqrt(len(z))))
def weighted(p,w):
 m=float(p@w);d=w-m;v=float(p@(d*d));k3=float(p@(d**3));k4=float(p@(d**4)-3*v*v)
 return dict(mean=m,var=v,k3=k3,k4=k4,skew=k3/v**1.5 if v>0 else None,excess=k4/v**2 if v>0 else None)
def cycle_ops(kind,M,rh,rc):
 if kind=='otto':return 1.,[('W',2.,0.,0.),('Q',2.,bh,rh),('W',1.,0.,0.),('Q',1.,bc,rc)]
 e0=2/bh;ops=[]
 for u in np.linspace(2,.5,M+1)[1:]:ops.extend([('W',float(u/bh),0.,0.),('Q',float(u/bh),bh,rh)])
 ops.append(('W',.5/bc,0.,0.))
 for u in np.linspace(.5,2,M+1)[1:]:ops.extend([('W',float(u/bc),0.,0.),('Q',float(u/bc),bc,rc)])
 ops.append(('W',e0,0.,0.));return e0,ops
def reverse_ops(e0,ops):
 e=e0;out=[]
 for kind,new,b,r in ops:
  if kind=='W':out.append((kind,e,0.,0.));e=new
  else:assert e==new;out.append((kind,e,b,r))
 return list(reversed(out))
def period(e0,ops):
 a=1.;b=0.
 for k,e,beta,r in ops:
  if k=='Q':a*=1-r;b=(1-r)*b+r*expit(-beta*e)
 p=b/(1-a);assert 0<p<1;return float(p)
def cycle_mean(e0,ops,p0):
 p=p0;e=e0;W=Qh=Qc=0.;S0=ent(p);rows=[dict(step=0,kind='start',gap=e,p=p,U=e*p,S=ent(p),W=W,Qh=Qh,Qc=Qc,EP=0.,bath=0.)]
 for j,(k,new,b,r) in enumerate(ops,1):
  if k=='W':W+=(new-e)*p;e=new
  else:
   assert e==new;p1=(1-r)*p+r*expit(-b*e);q=e*(p1-p);p=p1
   if b==bh:Qh+=q
   else:assert b==bc;Qc+=q
  rows.append(dict(step=j,kind=k,gap=e,p=float(p),U=float(e*p),S=ent(p),W=float(W),Qh=float(Qh),Qc=float(Qc),EP=float(ent(p)-S0-bh*Qh-bc*Qc),bath=b))
 assert abs(p-p0)<1e-12 and abs(e-e0)<1e-12 and abs(W+Qh+Qc)<1e-12 and rows[-1]['EP']>=-1e-12
 return rows
def cycle_path(e0,ops,p0,states):
 e=e0;x=states[:,0];W=np.zeros(len(x));H=W.copy();C=W.copy();j=0
 for kind,new,b,r in ops:
  if kind=='W':W+=(new-e)*x;e=new
  else:
   j+=1;y=states[:,j];q=e*(y.astype(float)-x.astype(float))
   if b==bh:H+=q
   else:C+=q
   x=y
 assert j+1==states.shape[1];DU=e*x-e0*states[:,0]
 sig=np.log(np.where(states[:,0],p0,1-p0))-np.log(np.where(x,p0,1-p0))-bh*H-bc*C
 return W,H,C,DU,sig
def generate_cycle(e0,ops,p0,n,g):
 x=(g.random(n)<p0).astype(np.uint8);xs=[x.copy()]
 for kind,e,b,r in ops:
  if kind=='Q':x=np.where(g.random(n)<r,g.random(n)<expit(-b*e),x).astype(np.uint8);xs.append(x.copy())
 return np.stack(xs,1)
def cycle_prob(ops,p0,xs):
 x=xs[:,0];p=np.where(x,p0,1-p0).astype(float);j=0
 for kind,e,b,r in ops:
  if kind=='Q':
   j+=1;y=xs[:,j];p*= (1-r)*(x==y)+r*np.where(y,expit(-b*e),expit(b*e));x=y
 return p
def cycles():
 rr=[];raw={};exact_cases=0;words=0;mx=dict(first_law=0.,path_ratio=0.,cycle_closure=0.,ideal_otto=0.,exact_IFT=0.)
 def check(k,x,tol=1e-10):a=float(np.max(np.abs(x)));mx[k]=max(mx.get(k,0),a);assert a<tol,(k,a)
 jobs=[('otto',1,rh,rc) for rh in R['refresh'] for rc in R['refresh']]+[('carnot',M,r,r) for M in R['M'] for r in R['refresh']]
 for id,(kind,M,rh,rc) in enumerate(jobs):
  e0,ops=cycle_ops(kind,M,rh,rc);rev=reverse_ops(e0,ops);p0=period(e0,ops);rows=cycle_mean(e0,ops,p0);v=rows[-1];eta=-v['W']/v['Qh'] if v['W']<0 and v['Qh']>0 else None
  if eta is not None:assert eta<=1-bh/bc+1e-12
  if kind=='otto':
   pc=expit(-bc);ph=expit(-2*bh);x=(rc*pc+(1-rc)*rh*ph)/(rh+rc-rh*rc);y=(1-rh)*x+rh*ph
   check('ideal_otto',np.array([p0,v['W'],v['Qh'],v['Qc']])-np.array([x,-(y-x),2*(y-x),-(y-x)]))
  check('cycle_closure',[v['gap']-e0,v['p']-p0,v['W']+v['Qh']+v['Qc']])
  rec=dict(id=id,kind=kind,M=M,rh=rh,rc=rc,p0=p0,W=v['W'],Qh=v['Qh'],Qc=v['Qc'],EP=v['EP'],eta=eta,engine=eta is not None,stages=rows)
  if M==1:
   x=np.array(list(itertools.product([0,1],repeat=3)),np.uint8);pr=cycle_prob(ops,p0,x);prr=cycle_prob(rev,p0,x[:,::-1]);w,h,c,u,s=cycle_path(e0,ops,p0,x)
   check('first_law',w+h+c-u);check('path_ratio',np.log(pr/prr)-s);check('exact_IFT',pr@np.exp(-s)-1)
   check('exact_means',np.array([pr@w,pr@h,pr@c,pr@s])-np.array([v['W'],v['Qh'],v['Qc'],v['EP']]))
   rec['exact_path_moments']=weighted(pr,w);exact_cases+=1;words+=len(x)
  for direction,op in enumerate([ops,rev]):
   xb=np.stack([generate_cycle(e0,op,p0,R['cycle_samples_per_block'],rng(R['seed_cycles'],id,direction,k)) for k in range(Nblock)]);raw[f'c{id}_d{direction}']=xb;x=xb.reshape(-1,xb.shape[-1])
   w,h,c,u,s=cycle_path(e0,op,p0,x);check('first_law',w+h+c-u)
   # log probability evaluated additively, not via potentially underflowing products.
   def logp(op,x):
    z=np.log(np.where(x[:,0],p0,1-p0));j=0
    for k,e,b,r in op:
     if k=='Q':
      j+=1;z+=np.log((1-r)*(x[:,j-1]==x[:,j])+r*np.where(x[:,j],expit(-b*e),expit(b*e)))
    return z
   check('path_ratio',logp(op,x)-logp(rev if direction==0 else ops,x[:,::-1])-s)
   rec[['F','R'][direction]]=dict(W=stat(w.reshape(Nblock,-1).mean(1)),Qh=stat(h.reshape(Nblock,-1).mean(1)),Qc=stat(c.reshape(Nblock,-1).mean(1)),EP=stat(s.reshape(Nblock,-1).mean(1)),IFT=sample_stats(-s),varW=float(w.var()),final_p=float(x[:,-1].mean()))
  rr.append(rec)
 ds=ent(expit(-.5))-ent(expit(-2));ideal=dict(DeltaS=ds,Qh=ds/bh,Qc=-ds/bc,W=ds*(1/bc-1/bh),eta=1-bh/bc,EP=0.)
 np.savez_compressed(S/'CYCLE_PATHS132.npz',**raw);dump(S/'CYCLES132.json',dict(status='PASS_SCOPED',cases=rr,checks=mx,ideal_carnot=ideal,exact_cases=exact_cases,exact_words=words,samples_per_direction=len(rr)*Nblock*R['cycle_samples_per_block'],scope='Declared two-state periodic cycles. Reservoir labels fixed; reverse starts same periodic p0, boundary term included, no native metrology.'))
 print('CYCLES',len(rr),ideal,mx,flush=True)
 return rr
def contexts():
 out=[];err=0.;pmax=0.;gmax=0.
 for j,r in enumerate(R['raw_receipts']):
  assert sha(B/r['path'])==r['sha256']
  with gzip.open(B/r['path'],'rt') as f:t=json.load(f)['trace']
  l=next(e['root_selection']['law'] for e in t['events'] if e['root_selection']['law']['t']==16)
  c=next(c for c in t['cuts'] if c['k']==16);a=np.array(l['actions'],int);n=np.array(c['n'],np.float32)[a];w=np.array(c['w'],np.float32)[a];pr=np.array(c['prior'],np.float32)[a]
  Q=np.divide(w,n,out=np.zeros_like(w),where=n>0);U=np.float32(1.4)*pr*np.sqrt(np.float32(16))/(np.float32(1)+n);sc=(Q+U).astype(float)
  er=float(np.max(abs(sc-np.array(l['scores']))));pe=float(.5*np.sum(abs(gibbs(-sc,l['beta_p'])-l['p'])));err=max(err,er);pmax=max(pmax,pe);assert er<3e-6 and pe<1e-12
  features=np.stack([-E*Q.astype(float),-E*U.astype(float)],1);dif=features-features[0];pairs=itertools.combinations(sorted(range(1,len(a)),key=lambda i:a[i]),2)
  best=max(pairs,key=lambda ij:abs(dif[ij[0],0]*dif[ij[1],1]-dif[ij[0],1]*dif[ij[1],0]))
  ids=[0,*best];A=dif[ids,0];D=dif[ids,1];det=abs(A[1]*D[2]-A[2]*D[1]);assert det>1e-8
  pn=np.array(l['p'])[ids];pn/=pn.sum();pg=gibbs(A+D,b0);ge=float(.5*np.sum(abs(pg-pn)));gmax=max(gmax,ge);assert ge<1e-6
  out.append(dict(id=j,raw_path=r['path'],raw_sha=r['sha256'],family=r['family'],core=r['core'],clock=16,actions=a[ids].tolist(),A=A.tolist(),B=D.tolist(),det=det,conditional_native=pn.tolist(),reference_gibbs=pg.tolist(),gibbs_TV=ge))
 dump(S/'CONTEXTS132.json',dict(contexts=out,checks=dict(score=err,full_p_TV=pmax,conditional_gibbs_TV=gmax),scope='Frozen t16 score shapes; three selected legal actions, conditional native law only at baseline; declared controller, no physical calibration.'))
 return out
def shift(dp):
 y=np.zeros_like(dp);y[1:,:,0]=dp[:-1,:,0];y[:,1:,1]=dp[:,:-1,1];y[:,:,2]=dp[:,:,2];return y
def dp_work(energies,r,direction):
 M=len(energies)-1;dp=np.zeros((M+1,M+1,3));dp[0,0]=gibbs(energies[0 if direction==0 else -1],b0);prefix={}
 for k in range(1,M+1):
  j=k if direction==0 else M-k+1;K=kern(energies[j],b0,r)
  if direction==0:dp=shift(dp)@K
  else:dp=shift(dp@K)
  if k in sorted(set([1,max(1,M//4),max(1,M//2),max(1,3*M//4),M])):prefix[k]=dp.sum(-1)
 return dp.sum(-1),prefix,dp
def wc(A,B,M):
 n0,n1=np.indices((M+1,M+1));n2=M-n0-n1;sel=n2>=0;counts=np.stack([n0[sel],n1[sel],n2[sel]],1)
 return counts,(counts@A)*(.8/M),(counts@B)*(-.6/M),sel
def gen_work(energies,r,n,direction,g):
 M=len(energies)-1;p=gibbs(energies[0 if direction==0 else -1],b0);x=np.searchsorted(np.cumsum(p),g.random(n)).astype(np.uint8);xs=[x.copy()]
 for k in range(1,M+1):
  j=k if direction==0 else M-k+1;pi=gibbs(energies[j],b0);x=np.where(g.random(n)<r,np.searchsorted(np.cumsum(pi),g.random(n)),x).astype(np.uint8);xs.append(x.copy())
 return np.stack(xs,1)
def work_values(x,E,A,B,direction):
 M=len(E)-1
 if direction==1:x=x[:,::-1]
 wa=.8/M*A[x[:,:-1]].sum(1);wb=-.6/M*B[x[:,:-1]].sum(1);q=np.sum(E[1:][np.arange(M),x[:,1:]]-E[1:][np.arange(M),x[:,:-1]],1);du=E[-1,x[:,-1]]-E[0,x[:,0]]
 sign=1-2*direction
 return tuple(sign*v for v in [wa,wb,q,du])
def prob_log(x,E,r,direction):
 M=len(E)-1;pi=gibbs(E[0 if direction==0 else -1],b0);z=np.log(pi[x[:,0]])
 for k in range(1,M+1):
  j=k if direction==0 else M-k+1;K=kern(E[j],b0,r);z+=np.log(K[x[:,k-1],x[:,k]])
 return z
def work_all(ctx):
 rr=[];raw={};exact={};rate=[];prefix=[];checks={}
 def ck(k,x,tol=1e-10):
  a=float(np.max(np.abs(x)));checks[k]=max(checks.get(k,0),a);assert a<tol,(k,a)
 for z in ctx:
  A=np.array(z['A']);Bv=np.array(z['B'])
  for M in R['M']:
   id=z['id'];key=f'x{id}_m{M}';l=np.linspace(1,1.8,M+1);m=np.linspace(1,.4,M+1);e=l[:,None]*A+m[:,None]*Bv
   df=-(logsumexp(-b0*e[-1])-logsumexp(-b0*e[0]))/b0
   p,pref,dp=dp_work(e,R['work_refresh'],0);q,_,dr=dp_work(e,R['work_refresh'],1);cnt,wa,wb,sel=wc(A,Bv,M);p=p[sel];q=q[sel];W=wa+wb
   assert np.all(p>0) and np.all(q>0);ck('norm',[p.sum()-1,q.sum()-1]);ck('crooks_count',np.log(p/q)-b0*(W-df))
   wf=np.exp(-b0*(W-df));wr=np.exp(b0*(W-df));ck('JE',[p@wf-1,q@wr-1])
   mu=weighted(p,W);mr=weighted(q,-W);u=weighted(p,wa);v=weighted(p,wb);cov=float(p@((wa-u['mean'])*(wb-v['mean'])))
   ck('variance_split',mu['var']-u['var']-v['var']-2*cov)
   assert mu['mean']-df>=-1e-12 and mr['mean']+df>=-1e-12
   # Exact mean heat via independent end marginal from DP; initial and final energy.
   p_init=gibbs(e[0],b0);p_end=dp.sum((0,1));du=float(p_end@e[-1]-p_init@e[0]);heat=du-mu['mean']
   rec=dict(context=id,family=z['family'],core=z['core'],M=M,df=df,F=mu,R=mr,WA=u,WB=v,covAB=cov,exact_Q=heat,exact_DU=du,mean_sigma_F=b0*(mu['mean']-df),mean_sigma_R=b0*(mr['mean']+df),ess_fraction_F=float(1/(p@(wf*wf))),ess_fraction_R=float(1/(q@(wr*wr))),support=len(p))
   exact[key]=np.column_stack([cnt,wa,wb,p,q])
   for k,pp in pref.items():
    cnt0,wa0,wb0,sel0=wc(A,Bv,k);# wc uses k as denominator; actual increment denominator M.
    s=pp[:k+1,:k+1][sel0];W0=(wa0+wb0)*k/M;ck('prefix_norm',s.sum()-1)
    prefix.append(dict(context=id,M=M,k=k,metrics=weighted(s,W0)))
   for direction in [0,1]:
    xs=np.stack([gen_work(e,R['work_refresh'],R['work_samples_per_block'],direction,rng(R['seed_work'],id,M,direction,k)) for k in range(Nblock)]);raw[key+f'_d{direction}']=xs;x=xs.reshape(-1,M+1);a,b,h,de=work_values(x,e,A,Bv,direction);w=a+b;sg=b0*(w-(1-2*direction)*df)
    ck('sample_first_law',w+h-de);ck('sample_path_ratio',prob_log(x,e,R['work_refresh'],direction)-prob_log(x[:,::-1],e,R['work_refresh'],1-direction)-sg)
    y=np.exp(-sg);moms=sample_stats(-sg);moms['deltaF_estimate']=float((1-2*direction)*df-math.log(y.mean())/b0)
    mstats={f:stat(v.reshape(Nblock,-1).mean(1)) for f,v in [('W',w),('WA',a),('WB',b),('Q',h)]}
    var=stat(w.reshape(Nblock,-1).var(1,ddof=1));mstats['variance']=var
    mstats['JE']=moms;mstats['cumulants']=weighted(np.full(len(w),1/len(w)),w)
    # JE convergence per block; independent blocks, not trajectories treated as correlated.
    mstats['convergence']=[dict(n=n,estimate=stat(np.exp(-sg.reshape(Nblock,-1)[:,:n]).mean(1))) for n in [64,256,1024]]
    rec[['sampleF','sampleR'][direction]]=mstats
    if direction==0:
     # Store comparison of iid sample means of 16 paths; parametric rate computed from exact single-run law.
     av=w.reshape(-1,16).mean(1);rec['sample_mean16']=dict(mean=float(av.mean()),var=float(av.var()),exact_var=mu['var']/16)
   for t in np.linspace(-10,10,201):
    zz=logsumexp(np.log(p)+t*W);wt=np.exp(np.log(p)+t*W-zz);w=float(wt@W);rate.append(dict(context=id,M=M,t=float(t),w=w,I=float(t*w-zz)))
   rec['rate_endpoints']=[dict(w=float(vv),I=float(-math.log(p[W==vv].sum()))) for vv in [W.min(),W.max()]]
   rr.append(rec)
  print('WORK',z['id'],flush=True)
 np.savez_compressed(S/'WORK_PATHS132.npz',**raw);np.savez_compressed(S/'WORK_EXACT132.npz',**exact)
 write(S/'RATE132.csv',rate);dump(S/'WORK_PREFIX132.json',prefix)
 dump(S/'WORK132.json',dict(status='PASS_SCOPED',cases=rr,checks=checks,samples_per_direction=len(rr)*Nblock*R['work_samples_per_block'],scope='Single declared bath, independent reverse order, frozen native-conditioned shape, actual controller work. Count law stronger than work-marginal Crooks; no native reverse.'))
 return rr
def fdt(ctx):
 rr=[];dyn=[];raw={};checks={}
 def ck(k,x,tol=1e-9):
  a=float(np.max(np.abs(x)));checks[k]=max(checks.get(k,0),a);assert a<tol,(k,a)
 for z in ctx:
  A=np.array(z['A']);Bv=np.array(z['B']);F=-np.stack([A,Bv],1)
  for l in [.5,1.,1.5,2.]:
   m=1.;e=l*A+m*Bv;p=gibbs(e,b0);u=p@F;d=F-u;cov=(d*p[:,None]).T@d;resp=b0*cov;assert np.linalg.eigvalsh(resp).min()>-1e-12
   fd=[]
   for h in [1e-4,5e-5]:
    col=[(gibbs(e-h*F[:,k],b0)@F-gibbs(e+h*F[:,k],b0)@F)/(2*h) for k in range(2)];v=np.stack(col,1);fd.append(v.tolist())
   ck('FDT_FD',np.asarray(fd[-1])-resp,1e-6)
   h=.05;pp=gibbs(e-h*F[:,0],b0);pm=gibbs(e+h*F[:,0],b0);sec=(pp@F[:,0]-pm@F[:,0])/(2*h)
   id=z['id'];idx=int(l*2);samples=[]
   for k,p0 in enumerate([pm,p,pp]):
    arr=np.stack([rng(R['seed_fdt'],id,idx,k,j).choice(3,R['fdt_samples_per_block'],p=p0).astype(np.uint8) for j in range(Nblock)])
    raw[f'x{id}_l{idx}_d{k}']=arr;samples.append(F[arr,0])
   sec_sample=(samples[2].mean(1)-samples[0].mean(1))/(2*h);var_sample=b0*samples[1].var(1,ddof=1)
   rr.append(dict(context=id,lambdaA=l,muB=m,mean_force=u.tolist(),cov=cov.tolist(),response=resp.tolist(),FD=fd,finite_secant=float(sec),secant_bias=float(sec-resp[0,0]),sample_secant=stat(sec_sample),sample_beta_var=stat(var_sample),sample_difference=stat(sec_sample-var_sample)))
   K=kern(e,b0,R['work_refresh']);d0=F[:,0]-u[0];pstep=p.copy();pplus=p.copy();pminus=p.copy();kp=kern(e-h*F[:,0],b0,R['work_refresh']);km=kern(e+h*F[:,0],b0,R['work_refresh']);v=d0.copy()
   for k in range(17):
    C=float((p*d0)@v);pred=b0*(cov[0,0]-C);der=(pplus@F[:,0]-pminus@F[:,0])/(2*h);ck('correlation',C-(1-R['work_refresh'])**k*cov[0,0])
    dyn.append(dict(context=id,lambdaA=l,k=k,correlation=C,linear_response=pred,finite_secant=float(der),finite_bias=float(der-pred)))
    v=K@v;pplus=pplus@kp;pminus=pminus@km
 np.savez_compressed(S/'FDT_SAMPLES132.npz',**raw);write(S/'DYNAMIC_FDT132.csv',dyn)
 dump(S/'FDT132.json',dict(status='PASS_SCOPED',rows=rr,checks=checks,scope='Equilibrium conjugate-force response and finite step relaxation for declared Gibbs model, not generic work variance or native FDT. Independent +/- field samples.'))
 return rr
def main():
 st=time.monotonic();assert all(sha(B/k)==h for k,h in R['source_hashes'].items())
 ctx=contexts();c=cycles();w=work_all(ctx);f=fdt(ctx)
 old=stage(100,'SUMMARY100.json');old121=stage(121,'SUMMARY121.json');native=stage(100,'NATIVE100.json');blocker=stage(122,'THERMAL_SOURCE_AUDIT122.json')
 dump(S/'HISTORICAL132.json',dict(native_histories=native['paths'],native_draws=native['draws'],native_checks=native['checks'],prior_cycle_groups=old['cycles'],prior_work_groups=old['reference'],prior_reference_paths=old['reference_paths'],hidden_reservoir=old121['groups'],source_blocker=blocker['result'],scope='Existing source-authenticated summary; not physical work or actual native reverse.'))
 files=['CONTEXTS132.json','CYCLES132.json','CYCLE_PATHS132.npz','WORK132.json','WORK_PATHS132.npz','WORK_EXACT132.npz','WORK_PREFIX132.json','RATE132.csv','FDT132.json','FDT_SAMPLES132.npz','DYNAMIC_FDT132.csv','HISTORICAL132.json']
 out=dict(status='PASS_SCOPED_THERMAL_REFERENCE',cycle_cases=len(c),cycle_samples_per_direction=len(c)*Nblock*R['cycle_samples_per_block'],work_cases=len(w),work_samples_per_direction=len(w)*Nblock*R['work_samples_per_block'],work_support=sum(z['support'] for z in w),fdt_cases=len(f),fdt_samples=len(f)*3*Nblock*R['fdt_samples_per_block'],files={k:sha(S/k) for k in files},seconds=time.monotonic()-st)
 dump(S/'COMPUTATION132.json',out);print('COMPUTE',out,flush=True)
if __name__=='__main__':main()
