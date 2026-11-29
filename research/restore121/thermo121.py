from pathlib import Path
import numpy as np, json, gzip, hashlib, csv, time, itertools, math
from scipy.special import expit, logsumexp
from scipy.optimize import brentq
S=Path(__file__).resolve().parent;B=S.parent;R=json.load(open(S/'REGISTRATION.json'))
E=2.;bh,b0,bc=R['bath_betas'];betas=np.array([bh,bc]);beta_native=10/3
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for c in iter(lambda:f.read(4<<20),b''):h.update(c)
 return h.hexdigest()
def dump(n,x):(S/n).write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')
def write(n,rows):
 with open(S/n,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def tv(p,q):return float(.5*np.abs(p-q).sum())
def fermi(e,b):return expit(-np.asarray(e)*b)
def soft(z):
 z=np.asarray(z,float);p=np.exp(z-z.max());return p/p.sum()
def score(n,w,pr,t):
 F=np.float32;n=n.astype(F);w=w.astype(F);pr=pr.astype(F)
 q=np.divide(w,n,out=np.zeros_like(w),where=n>0)
 return (q+F(1.4)*pr*np.sqrt(F(t))/(F(1)+n)).astype(float)
def mix(e,bh=bh,b0=b0,bc=bc):
 e=np.asarray(e,float);h=fermi(e,bh);q=fermi(e,b0);c=fermi(e,bc);d=h-c
 w=np.divide(q-c,d,out=np.full_like(d,(bc-b0)/(bc-bh)),where=np.abs(d)>1e-13)
 assert np.all(w>=-1e-12) and np.all(w<=1+1e-12)
 return np.clip(w,0,1),h,q,c
def calib():
 rng=np.random.default_rng(R['seed_calibration']);n=4096;sig=.02;d=np.repeat(np.array([.25,.5,1.]),n)
 obs=-E*d+rng.normal(0,sig,len(d));est=-float(d@obs/(d@d));s2=float(np.sum((obs+est*d)**2)/(len(d)-1));se=math.sqrt(s2/(d@d))
 settings=np.array([-1.5,-1.,-.5,-.25,.25,.5,1.,1.5]);test=np.array([-1.25,-.75,.75,1.25]);N=32768;rr=[]
 for b in [bh,b0,bc]:
  y=rng.binomial(N,fermi(settings,b))
  f=lambda v:float(np.sum(settings*(N*fermi(settings,v)-y)))
  estb=brentq(f,.0001,10.,xtol=1e-14);q=fermi(settings,estb)
  seb=1/math.sqrt(float(np.sum(N*settings**2*q*(1-q))))
  yy=rng.binomial(N,fermi(test,b));pred=fermi(test,estb);truth=fermi(test,b)
  nll=lambda a:float(-np.sum(yy*np.log(a)+(N-yy)*np.log1p(-a))/(N*len(yy)))
  z=(yy-N*pred)/np.sqrt(N*pred*(1-pred)+(N*test*pred*(1-pred)*seb)**2)
  rr.append(dict(truth=b,estimate=estb,se=seb,calibration_counts=y.tolist(),heldout_counts=yy.tolist(),heldout_prediction=pred.tolist(),heldout_truth=truth.tolist(),heldout_z=z.tolist(),heldout_nll=nll(pred),true_nll=nll(truth)))
 np.savez_compressed(S/'ENERGY_METER121.npz',delta_lambda=d,work=obs)
 out=dict(energy_star_true=E,energy_star_estimate=est,energy_star_se=se,energy_meter_shots=len(d),bath_calibration_shots=3*len(settings)*N,bath_heldout_shots=3*len(test)*N,gaps=settings.tolist(),heldout_gaps=test.tolist(),shots_per_gap=N,baths=rr,scope='Independent software metrology with known generator, not physical instrument.')
 dump('CALIBRATION121.json',out);return out
def native():
 ctx=[];mx=0.;mp=0.;pairerr=0.;total_events=0
 for r in R['raw_receipts']:
  path=B/r['path'];assert sha(path)==r['sha256'];x=json.load(gzip.open(path,'rt'));j=x['input'];tr=x['trace'];assert j['seed']==r['seed'];events=tr['events'];n0=np.zeros(81,np.int64);w0=np.zeros(81);s2=np.zeros(81)
  prior=np.array(tr['cuts'][0]['prior'],np.float32);source=j['sources'];assert len(source)>=2
  for t in range(0,128,4):
   es=events[t:t+4];l=es[0]['root_selection']['law'];a=np.array(l['actions']);p=np.array(l['p']);assert l['kind']=='iid' and l['logit_h']==0 and abs(l['beta_p']-beta_native)<1e-14 and all(l['active'])
   sc=score(n0[a],w0[a],prior[a],t);d=float(np.max(abs(sc-np.array(l['scores']))));v=tv(soft(beta_native*sc),p);mx=max(mx,d);mp=max(mp,v);assert d<3e-6 and v<1e-12
   for ev in es:
    ll=ev['root_selection']['law'];assert np.array_equal(ll['actions'],a) and np.array_equal(ll['p'],p)
    k=a[min(np.searchsorted(np.cumsum(p),ll['u'],side='right'),len(a)-1)];assert k==ev['actions'][0]
   if t in (16,64):
    ix={int(k):i for i,k in enumerate(a)};alt=max((int(k) for k in a if k not in source),key=lambda k:float(prior[k]))
    for kind,b in [('source_pair',source[1]),('source_prior',alt)]:
     i=ix[source[0]];j0=ix[b];gap0=float(sc[j0]-sc[i]);q=float(p[i]/(p[i]+p[j0]));err=abs(q-fermi(E*gap0,b0));assert err<1e-12;pairerr=max(pairerr,err)
     ctx.append(dict(id=f"g{r['family']}_c{r['core']}_t{t}_{kind}",family=r['family'],core=r['core'],clock=t,pair=kind,actions=[source[0],b],score0=float(sc[j0]),score1=float(sc[i]),gap0=gap0,pair_q=q,raw_path=r['path']))
   for ev in es:
    i=ev['actions'][0];v=ev['root_value'];n0[i]+=1;w0[i]+=v;s2[i]+=v*v;total_events+=1
   for c in [z for z in tr['cuts'] if z['k']==t+4]:
    assert np.array_equal(n0,np.array(c['n'])) and np.array_equal(w0,np.array(c['w'])) and np.array_equal(s2,np.array(c['s2']))
 assert len(ctx)==96
 dump('NATIVE121.json',dict(contexts=ctx,histories=24,events_replayed=total_events,distinct_seed_values=len({r['seed'] for r in R['raw_receipts']}),max_native_score_error=mx,max_native_probability_tv=mp,max_pair_q_error=pairerr))
 return ctx
X=np.array(list(itertools.product((0,1),repeat=5)),np.int8);A=np.array(list(itertools.product((0,1),repeat=4)),np.int8)
XX=np.repeat(X,len(A),axis=0);AA=np.tile(A,(len(X),1));assert len(XX)==512
def bern(x,p):return np.where(x,p,1-p)
def calc(e):
 w,h,q,c=mix(e[1:]);r=np.stack([h,c],1);omega=np.stack([w,1-w],1)
 qinit=fermi(e[0],b0);qend=fermi(e[-1],b0);df=float((-np.logaddexp(0,-b0*e[-1])+np.logaddexp(0,-b0*e[0]))/b0)
 vF=bern(X[:,0],qinit)*np.prod(bern(X[:,1:],q),axis=1);vR=bern(X[:,-1],qend)*np.prod(bern(X[:,:-1],q),axis=1)
 ix=np.arange(4)[None,:];rr=r[ix,AA];ww=omega[ix,AA]
 PF=bern(XX[:,0],qinit)*np.prod(ww*bern(XX[:,1:],rr),axis=1);PR=bern(XX[:,-1],qend)*np.prod(ww*bern(XX[:,:-1],rr),axis=1)
 W=X[:,:-1]@np.diff(e);Wm=np.repeat(W,16);Q=(XX[:,1:]-XX[:,:-1])*e[1:];qh=np.sum(Q*(AA==0),axis=1);qc=np.sum(Q*(AA==1),axis=1)
 du=XX[:,-1]*e[-1]-XX[:,0]*e[0];sig=b0*(Wm-df)+(b0-bh)*qh+(b0-bc)*qc;vis=b0*(W-df)
 # Support is strictly positive for nonzero finite gap, including tangent weights.
 assert min(PF.min(),PR.min(),vF.min(),vR.min())>0
 res=dict(norm=max(abs(PF.sum()-1),abs(PR.sum()-1),abs(vF.sum()-1),abs(vR.sum()-1)),visible=max(tv(PF.reshape(-1,16).sum(1),vF),tv(PR.reshape(-1,16).sum(1),vR)),path_ratio=float(np.max(abs(np.log(PF/PR)-sig))),visible_ratio=float(np.max(abs(np.log(vF/vR)-vis))),first_law=float(np.max(abs(Wm+qh+qc-du))),jarzynski=abs(float(vF@np.exp(-vis))-1),reverse_jarzynski=abs(float(vR@np.exp(vis))-1),full_ift=abs(float(PF@np.exp(-sig))-1),reverse_full_ift=abs(float(PR@np.exp(sig))-1))
 full=float(PF@sig);obs=float(vF@vis);conditional=float(np.sum(PF*np.log((PF/np.repeat(vF,16))/(PR/np.repeat(vR,16)))));res['KL_chain']=abs(full-obs-conditional)
 assert max(res.values())<1e-11 and conditional>=-1e-12 and full>=-1e-12 and obs>=-1e-12
 # Work marginal ratio by exact grouping of the represented binary-state work values; tolerance rounding only.
 wt=np.round(W,12);_,inv=np.unique(wt,return_inverse=True);fm=np.bincount(inv,vF);rm=np.bincount(inv,vR);rep=np.array([W[np.flatnonzero(inv==i)[0]] for i in range(len(fm))])
 res['work_crooks']=float(np.max(abs(np.log(fm/rm)-b0*(rep-df))));assert res['work_crooks']<1e-10
 mu=float(vF@W);d=W-mu;var=float(vF@(d*d));k3=float(vF@(d**3));k4=float(vF@(d**4)-3*var**2)
 ss=np.array([Wm,qh,qc]);means=ss@PF;cov=(ss-means[:,None])*PF@(ss-means[:,None]).T
 heat=float(PF@(qh+qc));closure=abs(float(PF@du)-mu-heat)
 assert closure<1e-11
 metrics=dict(df=df,mean_work=mu,work_var=var,work_k3=k3,work_k4=k4,mean_heat_hot=float(PF@qh),mean_heat_cold=float(PF@qc),mean_heat_total=heat,mean_du=float(PF@du),mean_entropy_full=full,mean_entropy_visible=obs,hidden_entropy=conditional,mean_reverse_entropy_full=float(PR@(-sig)),mean_reverse_entropy_visible=float(vR@(-vis)),work_ess_fraction=float(1/(vF@np.exp(-2*vis))),full_ess_fraction=float(1/(PF@np.exp(-2*sig))),covariance=cov.tolist(),first_law_mean_residual=closure)
 return dict(PF=PF,PR=PR,vF=vF,vR=vR,W=Wm,sig=sig,qh=qh,qc=qc,df=df,vis=np.repeat(vis,16),qinit=qinit,qend=qend,q=q,r=r,omega=omega,res=res,metrics=metrics)
def draw(e,d,rng,reverse=False,n=4096):
 xx=np.zeros((n,5),np.int8);aa=np.zeros((n,4),np.int8)
 if reverse:xx[:,-1]=(rng.random(n)<d['qend'])
 else:xx[:,0]=(rng.random(n)<d['qinit'])
 order=range(3,-1,-1) if reverse else range(4)
 for k in order:
  a=(rng.random(n)>=d['omega'][k,0]).astype(np.int8);aa[:,k]=a
  xx[:,k if reverse else k+1]=(rng.random(n)<d['r'][k,a])
 # integer codes match lexicographic enumeration
 code=(xx@np.array([16,8,4,2,1]))*16+(aa@np.array([8,4,2,1]));return code.astype(np.uint16)
def main():
 st=time.monotonic();assert sha(S/'THEORY_REGISTERED121.md')==R['contract_sha']
 for p,h in R['source_hashes'].items():assert sha(B/p)==h,p
 cal=calib();ctx=native();rng=np.random.default_rng(R['seed_paths']);rr=[];controls=[];raw=[];exact=[];checks={}
 eb=cal['energy_star_estimate'];bhat=[x['estimate'] for x in cal['baths']]
 for z in ctx:
  gap0=z['gap0'];w0=float(mix(E*gap0)[0])
  for lam in [-.6,-.3,0.,.3,.6]:
   e=E*(gap0-lam);w,h,q,c=map(float,mix(e));fixed=w0*h+(1-w0)*c;pred=fermi(eb*(gap0-lam),bhat[1]);hh=fermi(eb*(gap0-lam),bhat[0]);cc=fermi(eb*(gap0-lam),bhat[2]);den=float(hh-cc)
   fit=None if abs(den)<1e-8 else float((q-cc)/den)
   J=w*(h-q)*e;sg=(bc-bh)*J
   assert sg>=-1e-14 and abs(w*h+(1-w)*c-q)<1e-12
   controls.append(dict(id=z['id'],family=z['family'],core=z['core'],clock=z['clock'],pair=z['pair'],lambda_=lam,gap=e,q=q,hot_fraction=w,fixed_hot_fraction=w0,fixed_q=fixed,fixed_error=abs(fixed-q),software_calibrated_q=float(pred),calibrated_q_error=abs(float(pred)-q),calibrated_mix_weight='' if fit is None else fit,calibrated_compatible=fit is not None and 0<=fit<=1,identifiable=fit is not None,condition_number='' if fit is None else 1/abs(den),stationary_heat_hot=J,stationary_entropy=sg))
  for name,lams in [('open',[-.6,-.3,0.,.3,.6]),('cycle',[0.,.6,0.,-.6,0.])]:
   e=E*(gap0-np.array(lams));d=calc(e)
   for k,v in d['res'].items():checks[k]=max(checks.get(k,0.),float(v))
   # F/R independently sampled marked paths, align reverse record to forward orientation.
   f=draw(e,d,rng);r=draw(e,d,rng,True);raw.append(np.stack([f,r]));exact.append(np.stack([d['PF'],d['PR']]))
   vis=d['vis'];sig=d['sig'];W=d['W'];m=d['metrics']
   def stats(a):
    val=np.exp(a);return float(val.mean()),float(val.sum()**2/np.sum(val**2)),float(val.std(ddof=1)/math.sqrt(len(val)))
   jf,ef,se=stats(-vis[f]);jr,er,sr=stats(vis[r]);sf,es,ss=stats(-sig[f]);sr0,ers,srs=stats(sig[r])
   row=dict(id=z['id'],family=z['family'],core=z['core'],clock=z['clock'],pair=z['pair'],protocol=name,gap0=gap0,**{k:v for k,v in m.items() if k!='covariance'},sample_J_F=jf,sample_J_R=jr,sample_J_F_ESS=ef,sample_J_R_ESS=er,sample_full_F=sf,sample_full_R=sr0,sample_full_F_ESS=es,sample_full_R_ESS=ers,sample_J_F_SE=se,sample_J_R_SE=sr,sample_full_F_SE=ss,sample_full_R_SE=srs,sample_mean_work=float(W[f].mean()),sample_mean_entropy=float(sig[f].mean()))
   if name=='cycle':assert abs(m['df'])<1e-12 and abs(m['mean_du'])<1e-12
   rr.append(row)
   # Store exact probabilities, work/heat covariance, numerical path ledger independently of sampled path codes.
   if len(rr)%48==0:print('PROTOCOLS',len(rr),'elapsed',time.monotonic()-st,flush=True)
 write('CONTROLS121.csv',controls);write('PROTOCOLS121.csv',rr)
 np.savez_compressed(S/'PATHS121.npz',codes=np.array(raw),probabilities=np.array(exact))
 groups=[]
 for k in ('open','cycle'):
  s=[x for x in rr if x['protocol']==k];keys=['mean_work','work_var','mean_heat_hot','mean_heat_cold','mean_entropy_full','mean_entropy_visible','hidden_entropy','work_ess_fraction','full_ess_fraction']
  groups.append(dict(protocol=k,cases=len(s),**{k:float(np.mean([z[k] for z in s])) for k in keys},max_hidden=max(z['hidden_entropy'] for z in s),min_hidden=min(z['hidden_entropy'] for z in s),min_sample_J_ESS=min(z['sample_J_F_ESS'] for z in s),min_sample_full_ESS=min(z['sample_full_F_ESS'] for z in s),sample_J_F_2se=sum(abs(z['sample_J_F']-1)<=2*z['sample_J_F_SE'] for z in s),sample_full_F_2se=sum(abs(z['sample_full_F']-1)<=2*z['sample_full_F_SE'] for z in s)))
 out=dict(status='PASS_BOUNDED',contexts=len(ctx),protocols=len(rr),control_rows=len(controls),exact_marked_paths_per_direction=len(rr)*512,independent_samples_per_direction=len(rr)*4096,checks=checks,groups=groups,fixed_error_mean=float(np.mean([x['fixed_error'] for x in controls if x['lambda_']!=0])),fixed_error_max=max(x['fixed_error'] for x in controls),fixed_nonzero=sum(x['fixed_error']>1e-10 for x in controls),calibrated_q_max=max(x['calibrated_q_error'] for x in controls),calibrated_compatible=sum(x['calibrated_compatible'] for x in controls),calibrated_identifiable=sum(x['identifiable'] for x in controls),max_condition=max(float(x['condition_number']) for x in controls if x['identifiable']),stationary_entropy_mean=float(np.mean([x['stationary_entropy'] for x in controls])),stationary_entropy_max=max(x['stationary_entropy'] for x in controls),native_new_searches=0,paths_sha=sha(S/'PATHS121.npz'),seconds=time.monotonic()-st)
 dump('SUMMARY121.json',out);print('RESULT',json.dumps(out),flush=True)
if __name__=='__main__':main()
