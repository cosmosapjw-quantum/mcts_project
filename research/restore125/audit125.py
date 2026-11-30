from wave125 import *
from fractions import Fraction as F
from itertools import product
from collections import defaultdict,Counter
from scipy.stats import poisson
def main():
 st=time.monotonic();checks=defaultdict(float);counts=Counter()
 def ck(name,a,b,tol=1e-10):
  d=float(np.max(np.abs(np.asarray(a,dtype=float)-np.asarray(b,dtype=float)),initial=0))
  checks[name]=max(checks[name],d);assert d<=tol,(name,d,tol)
 w=read(S/'WAVE125.json');assert all(sha(S/f)==h for f,h in w['files'].items())
 data=np.load(S/'WAVE_PMFS125.npz');assert np.array_equal(data['states'],np.array(ST))
 # Exact rational words through 12 draws, including stopping within first successful wave.
 for q in [F(3,5),F(1,3)]:
  omega=1-q
  for mode in ['seq','native','all4']:
   ws=widths(mode,12);bs=np.cumsum(ws);prob=defaultdict(F);unhit=F(0)
   for word in product([0,1],repeat=12):
    p=omega**sum(word)*q**(12-sum(word))
    first=next((i for i,v in enumerate(word) if v),None)
    if first is None:unhit+=p
    else:
     b=int(bs[np.searchsorted(bs,first+1)]);i=sum(word[:b]);prob[i,b-i]+=p
    counts['startup_words']+=1
   v=startup(mode,float(omega))
   for (i,j),p in prob.items():ck('startup_fraction',v[IDX[i,j]],float(p))
   ck('startup_tail',sum(v[:-1][K>12])+v[-1],float(unhit))
   assert sum(prob.values())+unhit==1
   counts['startup_cases']+=1
 # exact Wolfram PGF moment checks and limits omega=1.
 for omega,vals in [(F(2,5),[F(9913,3400),F(9913,8500),F(1773,6800),F(5769,42500)]),(F(2,3),[F(289,180),F(289,270),F(31,360),F(49,810)])]:
  ck('Wolfram_PGF',startup_moments(float(omega),'native'),[float(v) for v in vals])
 for mode in ['seq','native','all4']:
  v=startup(mode,1.);target=4 if mode=='all4' else 1
  assert v[IDX[target,0]]==1 and v.sum()==1
  counts['degenerate_omega1']+=1
 # Direct action-word probability under small exact finite wave law, with separately tracked first refresh.
 for mode in ['seq','native','all4']:
  ws=widths(mode,4);qf=defaultdict(F);sf=defaultdict(F);types=[0,0,1,1]
  for word in product(range(4),repeat=4):
   seen=set();start=None;pr=F(1);t=0
   for z in ws:
    weights=[(F(2) if g==0 else F(1))*(F(3) if g==0 else F(1,3)) if k in seen else (F(2) if g==0 else F(1)) for k,g in enumerate(types)]
    for k in word[t:t+z]:pr*=weights[k]/sum(weights)
    seen.update(word[t:t+z]);t+=z
    kp=sum(types[k]==0 for k in seen);km=len(seen)-kp
    if start is None and kp:start=(kp,km)
   qf[kp,km]+=pr;sf[start if start is not None else (kp,km)]+=pr
   counts['finite_action_words']+=1
  P=np.zeros(N);P[IDX[0,0]]=1.;A=P.copy()
  for z in ws:
   P=matrix(2,2,2.,1.,3.,1/3,z)@P;A=matrix(2,2,2.,1.,3.,1/3,z,stop=True)@A
  e=np.zeros(N);v=np.zeros(N)
  for k,p in qf.items():e[IDX[k]]=float(p)
  for k,p in sf.items():v[IDX[k]]=float(p)
  ck('finite_word',P,e);ck('finite_stop_word',A,v);counts['finite_action_cases']+=1
 # Positive uniformization with independent grid shifts (no sparse generator call).
 def uniform(init,omega,lam,rho):
  a=np.zeros((CAP+1,CAP+1));a[I,J]=init[:-1];over=init[-1];mu=lam*rho;weight=math.exp(-mu)
  result=weight*a;resover=weight*over
  ii,jj=np.indices(a.shape);valid=ii+jj<=CAP;rate=np.divide(1.,ii,out=np.zeros_like(a),where=ii>0)*valid
  for k in range(1,65):
   hit=a*rate;nexta=a-hit
   nexta[1:,:]+=omega*hit[:-1,:];nexta[:,1:]+=(1-omega)*hit[:,:-1]
   over+=float(hit[(ii+jj)==CAP].sum())
   nexta[~valid]=0.;a=nexta
   weight*=mu/k;result+=weight*a;resover+=weight*over
  assert poisson.sf(64,mu)<1e-14
  return np.r_[result[I,J],resover]
 with (S/'WAVE_CASES125.csv').open() as f:rows=list(csv.DictReader(f))
 old=np.load(O/'CONTROL_PMFS124.npz');seen=set()
 for r in rows:
  k=r['key'];P,A,L,seq,init=[data[k+s] for s in ['', '_startup','_limit','_seq','_startup_limit']]
  n=int(r['n']);f=float(r['f']);alpha=float(r['alpha']);theta=float(r['theta']);rho=float(r['rho']);mode=r['schedule'];om=float(r['omega']);lam=float(r['lam'])
  ck('readback_joint_tv',tv(P,L),float(r['joint_tv']));ck('readback_startup_tv',tv(A,init),float(r['startup_tv']));ck('readback_total_tv',tv(marginal(P),marginal(L)),float(r['total_tv']))
  ck('readback_wrong_seq',tv(P,seq),float(r['wrong_seq_joint_tv']))
  for p in [P,A,L,seq,init]:
   assert np.min(p)>=-1e-14;ck('prob_normalization',sum(p),1.)
  assert tv(P,L)<=float(r['uncapped_analytic_bound'])+1e-10 and tv(A,init)<=float(r['startup_bound'])+1e-10
  assert float(r['uncapped_tv_upper'])>=tv(P,L)-1e-14
  if alpha==2:
   key=(f,theta,rho,mode)
   if key not in seen:
    ck('positive_uniformization',uniform(init,om,lam,rho),L);seen.add(key);counts['critical_limit_cases']+=1
   if mode in ['seq','native']:ck('critical_one_probability',marginal(L)[1],om*math.exp(-lam*rho))
  if theta==0 and rho==1 and mode in ['seq','native']:
   oldkey=f'n{n}_f{int(f*100)}_a{alpha}_w{1 if mode=="seq" else 4}_joint'
   if oldkey in old:
    full=old[oldkey];v=np.zeros(N);overflow=0.
    for i,j in np.ndindex(full.shape):
     if i+j<=CAP:v[IDX[i,j]]=full[i,j]
     else:overflow+=full[i,j]
    v[-1]=overflow;ck('R124_exact_DP_regression',P,v);counts['prior_full_DP_cases']+=1
  counts['pmf_cases']+=1
 # Verify exact bound on omitted tail in critical laws, with cap80.
 for r in rows:
  if float(r['alpha'])!=2:continue
  rho=float(r['rho']);om=float(r['omega']);lam=float(r['lam']);mode=r['schedule']
  tail=(1-om)**boundary_floor(mode,CAP//2)+float(poisson.sf(CAP//2-1,lam*rho))
  assert float(r['limit_overflow'])<=tail+1e-13
  counts['tail_checks']+=1
 out=dict(status='PASS_SCOPED_SAME_AGENT_AUDIT',counts=dict(counts),checks=dict(checks),seconds=time.monotonic()-st,scope='Independent exact type/action words, positive grid uniformization, saved R124 full DP comparison and all current PMF readbacks; same agent; no native subagent.',inputs={f:sha(S/f) for f in ['REGISTRATION.json','THEORY_REGISTERED125.md','WAVE125.json','WAVE_PMFS125.npz','WAVE_CASES125.csv']})
 dump(S/'AUDIT125.json',out);print('AUDIT',json.dumps(out),flush=True)
if __name__=='__main__':main()
