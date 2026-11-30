from pulse127 import *
from scipy.stats import norm
def schedule(B):return [1,1,2]+[4]*((B-4)//4)
def moments(n,k,w):
 q=1-1/n;a=-math.expm1(w*math.log1p(-1/n))
 c=q**(2*w)*math.expm1(w*math.log1p(-1/(n-1)**2))
 return k*a,k*a*(1-a)+k*(k-1)*c
def pmf(n,B):
 p=np.zeros(n+1);p[0]=1.;k=np.arange(n+1);h=(n-k)/n
 for t in range(B):
  a=p*(1-h);a[1:]+=p[:-1]*h[:-1];p=a
 return p
def summarize(K,M1,A1,M2,A2,B):
 return np.stack([K,M1,A1,M2,A2,M1*M1-A1,(M2*M2-A2)/B],axis=-1)
def simulated(n,B,P,seed):
 rng=np.random.Generator(np.random.PCG64(seed));K=np.zeros(P,np.int16);M1=np.zeros(P);A1=M1.copy();M2=M1.copy();A2=M1.copy();t=0;q=1-1/n
 for w in schedule(B):
  mu,var=moments(n,n-K.astype(float),w);old=K.copy()
  for j in range(w):K+=rng.random(P)<(n-K)/n
  diff=K-old-mu;v=q**(B-t-w)
  M1+=diff;A1+=var;M2+=v*diff;A2+=v*v*var;t+=w
 assert t==B and np.max(abs(M2-(K-n*hit(np.array([1/n]),B)[0])))<1e-10
 return summarize(K,M1,A1,M2,A2,B)
def from_categorical(n,B,P,seed):
 rng=np.random.default_rng(seed);out=[];q=np.longdouble(1)-np.longdouble(1)/n
 for start in range(0,P,256):
  size=min(256,P-start);a=rng.integers(0,n,size=(size,B));first=np.full((size,n),B,np.int16)
  np.minimum.at(first,(np.arange(size)[:,None],a),np.arange(B)[None,:])
  K=np.zeros(size);M1=np.zeros(size);A1=M1.copy();M2=M1.copy();A2=M1.copy();t=0
  for w in schedule(B):
   k=n-K;mu=k*float(1-q**w);va=k*float((1-q**w)*q**w)+k*(k-1)*float((1-2*(1-q))**w-q**(2*w))
   nex=(first<t+w).sum(1);diff=nex-K-mu;v=float(q**(B-t-w))
   M1+=diff;A1+=va;M2+=v*diff;A2+=v*v*va;K=nex;t+=w
  out.append(summarize(K,M1,A1,M2,A2,B))
 return np.concatenate(out)
def historical():
 p=B/'mqft_restore122_20261130';q=B/'mqft_restore126_20261130'
 with (p/'NATIVE_PATHS122.csv').open() as f:rr=[r for r in csv.DictReader(f) if r['L']=='21' and r['beta_index']=='0']
 with (p/'NATIVE_WAVES122.csv').open() as f:ww=collections.defaultdict(list);[ww[r['id']].append(r) for r in csv.DictReader(f) if r['L']=='21' and r['beta_index']=='0']
 meta=read(q/'PATH_META126.json');dat=np.load(q/'SPATIAL_PATHS126.npz');ix={r['id']:i for i,r in enumerate(meta)}
 out=[];ids=[];maxerr=0.
 for r in sorted(rr,key=lambda z:(int(z['core']),int(z['rep']))):
  id=r['id'];i=ix[id];assert int(r['n'])==415 and int(r['budget'])==412 and meta[i]['h']==0.
  b=412;n=415;K=0;M1=A1=M2=A2=0.;q0=1-1/n;t=0
  for z in ww[id]:
   w=int(z['width']);assert int(z['t'])==t and int(z['K_before'])==K
   mu,var=moments(n,n-K,w);D=int(z['D_actual']);K+=D;v=q0**(b-t-w)
   M1+=D-mu;A1+=var;M2+=v*(D-mu);A2+=v*v*var;t+=w
  assert t==b
  err=max(abs(M1-float(r['martingale'])),abs(A1-float(r['predictable_bracket'])),abs(M2-dat['M'][i,0]),abs(A2-dat['A'][i,0,0]));assert err<1e-8
  maxerr=max(maxerr,err);out.append(summarize(K,M1,A1,M2,A2,b));ids.append(id)
 assert len(out)==16
 return np.array(out),ids,maxerr
def cohort_stats(x):
 # 16 histories grouped by 8 independent pairs, consistent with historical block statistic
 a=x.reshape(-1,8,2,7)[:,:,:,5:].mean(2);mean=a.mean(1);se=a.std(1,ddof=1)/math.sqrt(8)
 t=np.divide(mean,se,out=np.zeros_like(mean),where=se>0);assert np.all(se>0)
 return np.concatenate([mean,t],axis=1)
def wilson(k,n):
 p=k/n;z=1.959963984540054;d=1+z*z/n;c=(p+z*z/(2*n))/d;r=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
 return dict(count=int(k),total=int(n),frequency=float(p),wilson95=[max(0.,c-r),min(1.,c+r)])
def main():
 st=time.monotonic();n=R['null_n'];b=R['null_B'];P=R['cohorts_per_batch']*16
 obs,ids,er=historical();v0=cohort_stats(obs)[0];batch=[];summary=[]
 p=pmf(n,b);k=np.arange(n+1);q=1-1/n;mu=n*hit(np.array([1/n]),b)[0];_,var=moments(n,n,b)
 assert abs(p.sum()-1)<1e-12 and abs(k@p-mu)<1e-9 and abs((k-mu)**2@p-var)<1e-8
 for seed in R['null_seeds']:
  x=simulated(n,b,P,seed);batch.append(x);v=cohort_stats(x)
  summary.append(dict(seed=seed,paths=P,means=x.mean(0).tolist(),cohort_means=v.mean(0).tolist(),tails=[wilson(int((v[:,j]<=v0[j]).sum()),len(v)) for j in range(4)]))
  print('NULL BATCH',seed,len(x),time.monotonic()-st,flush=True)
 x=np.concatenate(batch);v=cohort_stats(x);qpm=np.bincount(x[:,0].astype(int),minlength=n+1)/len(x)
 # Independent explicit categorical simulation, separate stream.
 y=from_categorical(n,b,R['categorical_paths'],R['categorical_seed']);ypm=np.bincount(y[:,0].astype(int),minlength=n+1)/len(y)
 se=x.std(0,ddof=1)/math.sqrt(len(x));y_se=y.std(0,ddof=1)/math.sqrt(len(y));mean=x.mean(0)
 assert abs(mean[0]-mu)<6*se[0] and abs(np.var(x[:,0])-var)<6*np.std((x[:,0]-mu)**2,ddof=1)/math.sqrt(len(x))
 # Exact null means M=0, M²-A=0; sampled residuals retained, not forced zero.
 np.savez_compressed(S/'UNIFORM127.npz',simulated_paths=x,cohort_stats=v,observed_paths=obs,observed_stats=v0,pmf=p,sim_pmf=qpm,categorical_paths=y,categorical_pmf=ypm)
 res=dict(status='PASS_SCOPED_NULL_CALIBRATION',n=n,budget=b,cohorts=len(v),paths=len(x),draws=len(x)*b,categorical_paths=len(y),categorical_draws=len(y)*b,observed_ids=ids,observed_stats=v0.tolist(),historical_replay_max_error=er,exact_mean=mu,exact_variance=var,sim_mean=float(mean[0]),sim_variance=float(np.var(x[:,0])),sim_pmf_tv=float(.5*abs(qpm-p).sum()),categorical_pmf_tv=float(.5*abs(ypm-p).sum()),path_means=mean.tolist(),path_se=se.tolist(),categorical_means=y.mean(0).tolist(),categorical_se=y_se.tolist(),marginal_lower_tails=[wilson(int((v[:,j]<=v0[j]).sum()),len(v)) for j in range(4)],joint_mean_lower=wilson(int(np.all(v[:,:2]<=v0[:2],axis=1).sum()),len(v)),joint_t_lower=wilson(int(np.all(v[:,2:]<=v0[2:],axis=1).sum()),len(v)),cohort_correlation=np.corrcoef(v.T).tolist(),batches=summary,seconds=time.monotonic()-st,files={'UNIFORM127.npz':sha(S/'UNIFORM127.npz')},scope='Retrospective fixed thresholds, iid uniform count-law simulation, not independent native RNG certification or confirmatory p-values.')
 dump(S/'UNIFORM127.json',res);print('UNIFORM',json.dumps(res),flush=True)
if __name__=='__main__':main()
