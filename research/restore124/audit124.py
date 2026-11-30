from acquire124 import S,B,R,sha,read,dump
from control124 import wave_kernel,finite,marginal,limit_critical
import numpy as np,math,gzip,csv,json,sys,itertools,collections,time
from fractions import Fraction as F
from scipy.stats import poisson
sys.path.insert(0,str(B/'mqft_restore123_20261130'))
import common123 as C
def main():
 st=time.monotonic();checks=collections.defaultdict(float);counts=collections.Counter()
 def ck(n,a,b,tol=1e-10):
  d=float(np.max(np.abs(np.asarray(a,dtype=float)-np.asarray(b,dtype=float)),initial=0));checks[n]=max(checks[n],d);assert d<=tol,(n,d,tol)
 # Direct enumeration of ordered action words for each small frozen-wave start.
 n=4;types=[0,0,1,1];a=[F(2),F(1)];r=[F(3),F(1,3)]
 for i,j in itertools.product(range(3),repeat=2):
  visited={*range(i),*range(2,2+j)}
  weights=[a[g]*(r[g] if k in visited else 1) for k,g in enumerate(types)];Z=sum(weights);p=[z/Z for z in weights]
  for w in [1,2,4]:
   out=collections.defaultdict(F)
   for word in itertools.product(range(4),repeat=w):
    v=F(1)
    for k in word:v*=p[k]
    unseen=set(word)-visited;d=sum(types[k]==0 for k in unseen);e=len(unseen)-d
    out[d,e]+=v;counts['wave_words']+=1
   for k,v in wave_kernel(2,2,2.,1.,3.,1/3,w).items():ck('fraction_wave',v[i,j],float(out[k]))
   counts['wave_cases']+=1
 # Whole ordered history under sequential state feedback.
 out=np.zeros((3,3));qf=collections.defaultdict(F)
 for word in itertools.product(range(4),repeat=4):
  seen=set();p=F(1)
  for k in word:
   z=[a[g]*(r[g] if z in seen else 1) for z,g in enumerate(types)];p*=z[k]/sum(z);seen.add(k)
  i=sum(types[k]==0 for k in seen);qf[i,len(seen)-i]+=p
  counts['sequential_words']+=1
 for k,v in qf.items():out[k]=float(v)
 ck('fraction_sequential',out,finite(2,2,2.,1.,3.,1/3,4,1))
 # Independent positive uniformization of critical cap distribution.
 for f in [.25,.5]:
  abar=1+f;omega=2*f/abar;lam=abar/2;cap=80
  v=np.zeros((cap+1,cap+1));overflow=(1-omega)**cap
  for j in range(cap):v[1,j]=omega*(1-omega)**j
  def project(v,over):
   m=np.zeros(cap+2);ii,jj=np.indices(v.shape);np.add.at(m,(ii+jj).ravel().clip(0,cap+1),v.ravel());m[-1]+=over;return m
  pm=math.exp(-lam)*project(v,overflow);w=math.exp(-lam);N=40
  for k in range(1,N+1):
   vv=np.zeros_like(v);oo=overflow
   for i in range(1,cap+1):
    for j in range(cap-i+1):
     x=v[i,j];p=1/i;vv[i,j]+=x*(1-p)
     if i+j<cap:vv[i+1,j]+=x*p*omega;vv[i,j+1]+=x*p*(1-omega)
     else:oo+=x*p
   v,overflow=vv,oo;w*=lam/k;pm+=w*project(v,overflow)
  assert poisson.sf(N,lam)<1e-15;ck('uniformization',pm,limit_critical(omega,lam,1.)[0]);counts['critical_controls']+=1
 # Independently reconstruct first field marks from raw evaluation, not predicted data.
 fr=read(S/'FIELD_RECEIPT124.json');ac=read(S/'ACQUISITION124.json');ex=read(S/'EXTRACT124.json');fo=read(S/'FORECAST_RECEIPT124.json');ev=read(S/'EVALUATION124.json')
 assert sha(S/'FIELD_RECEIPT124.json')==ac['field_receipt_sha'] and sha(S/'FORECAST124.npz')==fo['output_sha']
 assert all(sha(S/k)==h for k,h in ex['files'].items())
 f=np.load(S/'FIELD124.npz')['mark'];field_seed=set();field_samples=set();raw_fields=set();extra=0;eval_total=0;sample_total=0
 for rr in fr['rows']:
  assert sha(S/rr['path'])==rr['sha256']
  with gzip.open(S/rr['path'],'rt') as h:
   for line in h:
    z=json.loads(line);j=z['job'];key=(j['g'],j['a'],j['rep']);assert key not in raw_fields;raw_fields.add(key)
    assert j['seed'] not in field_seed;field_seed.add(j['seed'])
    if z['trace'] is not None:
     rep=z['trace']['replicas'][0];e=next(e for e in rep['evaluations'] if e['id']==0)
     m=-float(np.float32(math.fsum(x['value'] for x in e['samples'])/4));extra+=len(rep['events']);eval_total+=len(rep['evaluations']);sample_total+=sum(len(x['samples']) for x in rep['evaluations'])
     for x in e['samples']:assert x['seed'] not in field_samples;field_samples.add(x['seed'])
    else:m=float(0 if z['child']['winner'] is None else z['child']['winner'])
    ck('field_raw_mark',f[key],m,0);counts['field_raw_rows']+=1
 assert raw_fields=={(j['g'],j['a'],j['rep']) for j in R['query_jobs']} and extra==2540
 # Native first-discovery marks and targets from fresh trace paths, independent event slicing.
 prefixes=read(S/'PREFIXES124.json');targets={r['key']:r for r in read(S/'TARGETS124.json')};states=np.load(S/'PREFIX_STATES124.npz')
 actual_rows={}
 for idx,rc in enumerate(ac['native_receipts']):
  assert sha(S/rc['path'])==rc['sha256'];raw=json.load(gzip.open(S/rc['path'],'rt'));job=raw['job'];assert job['seed'] not in field_seed
  tr=raw['trace'];rep=tr['replicas'][0];es=sorted(rep['events'],key=lambda e:e['root_selection']['law']['t']);seen=set()
  for t,e in enumerate(es):
   a=e['actions'][0]
   if a not in seen:actual_rows[job['g'],job['beta_index'],job['rep'],a]=e['root_value'];seen.add(a)
  for x in [x for x in prefixes if x['idx']==idx]:
   k=x['key'];legal=states[k+'_legal'];i={a:j for j,a in enumerate(legal)};N=np.zeros(len(legal),int);W=np.zeros(len(legal))
   for e in es[:x['t']]:j=i[e['actions'][0]];N[j]+=1;W[j]+=e['root_value']
   ck('native_prefix_N',N,states[k+'_N'],0);ck('native_prefix_W',W,states[k+'_W'],0)
   for h,y in zip(R['horizons'],targets[k]['D']):assert y==len({e['actions'][0] for e in es[x['t']:x['t']+4*h] if N[i[e['actions'][0]]]==0})
   counts['native_prefixes']+=1
 with (S/'FIRST_MARKS124.csv').open() as h:
  for r in csv.DictReader(h):
   key=tuple(int(r[k]) for k in ['g','beta_index','rep','action']);ck('first_raw_mark',float(r['observed']),actual_rows.pop(key),0);counts['first_mark_rows']+=1
 assert not actual_rows
 d=np.load(S/'FORECAST124.npz');hist=d['hist'];models=d['models'];base=d['baseline'];assert hist.shape==(32,2,2,3,17)
 assert np.all(hist.sum(-1)==R['particles'])
 tv=.5*np.abs(hist[:,:,0]/R['particles']-hist[:,:,1]/R['particles']).sum(-1)
 for i,x in enumerate(prefixes):
  key=x['key'];p=states[key+'_p'];N=states[key+'_N'];U=p[N==0]
  mu=float(np.sum(1-(1-U)**4));f2=sum(1-(1-u)**4-(1-v)**4+(1-u-v)**4 for k,u in enumerate(U) for v in U[k+1:])*2
  m=float(np.arange(17)@base[i,0]);v=float(np.arange(17)**2@base[i,0]-m*m)
  ck('one_wave_mean',m,mu);ck('one_wave_variance',v,f2+mu-mu*mu,1e-10)
  ck('one_wave_exact',models[i,:,0],np.tile(base[i,0],(2,1)),0)
  ck('pmf_hist_readback',models[i,:,1:],hist[i,:,:,1:].sum(1)/(2*R['particles']),0)
  counts['prefix_pmf_checks']+=1
 assert ev['finite_passes']==1 and ev['robust_passes']==0
 dump(S/'AUDIT124.json',dict(status='PASS_SCOPED_SAME_AGENT_AUDIT',checks=dict(checks),counts=dict(counts),field_wrapper_backups=extra,field_wrapper_evaluations=eval_total,field_wrapper_all_samples=sample_total,independent_field_root_samples=len(field_samples),batch_tv_mean=tv.mean(0).tolist(),batch_tv_max=tv.max(0).tolist(),seconds=time.monotonic()-st,scope='Separate exact word enumeration, positive uniformization, full field root raw readback, all native prefixes and PMF moments; same agent, no independent subagent.'))
 print(read(S/'AUDIT124.json'),flush=True)
if __name__=='__main__':main()
