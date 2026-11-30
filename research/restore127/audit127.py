from pulse127 import *
from uniform127 import pmf,moments,cohort_stats
from fractions import Fraction as Q
from itertools import product
from collections import defaultdict,Counter
def main():
 st=time.monotonic();ch=defaultdict(float);cnt=Counter()
 def ck(k,a,b,tol=1e-10):
  e=float(np.max(abs(np.asarray(a,float)-np.asarray(b,float)),initial=0));ch[k]=max(ch[k],e);assert e<=tol,(k,e,tol)
 # Exact 3 categories, 2 pulse draws, 3 continuation draws. Fixed/adaptive continuation.
 p=[Q(1,5),Q(3,10),Q(1,2)];f=[Q(1),Q(-1),Q(0)];U=[1,1,0];w=2;mm=3
 allout=[]
 for adapt in [False,True]:
  vals={}
  for tilt0 in [Q(1),Q(2),Q(1,2)]:
   z=[p[i]*(tilt0 if i==0 else 1) for i in range(3)];ph=[x/sum(z) for x in z]
   mu=[U[i]*(1-ph[i])**w*(1-(1-p[i])**mm) for i in range(3)];ref=sum(f[i]*mu[i] for i in range(3))
   accum={k:Q(0) for k in ['mass','F','H36','D','M','SM','SF','SD','LRpF','LRmF','LRpD','LRmD','LRpM','LRmM']}
   immediate=[Q(0)]*3;delayed=[Q(0)]*3
   for word in product(range(3),repeat=5):
    a=word[:w];b=word[w:];s=set(a);s1=set(b);prob=math.prod(ph[i] for i in a)
    pp=[p[i]*(2 if adapt and i in s else 1) for i in range(3)];pp=[x/sum(pp) for x in pp];prob*=math.prod(pp[i] for i in b)
    uu=[U[i]*int(i not in s) for i in range(3)];I=[uu[i]*int(i in s1) for i in range(3)]
    F0=sum(f[i]*I[i] for i in range(3));H0=sum(f[i]*uu[i]*(1-(1-p[i])**mm) for i in range(3))
    D=sum(f[i]*uu[i]*((1-p[i])**mm-(1-pp[i])**mm) for i in range(3))
    M=sum(f[i]*(I[i]-uu[i]*(1-(1-pp[i])**mm)) for i in range(3));assert F0==H0+D+M
    if not adapt:assert D==0
    S0=a.count(0)-w*p[0];lrp=Q(2)**a.count(0)/(1+p[0])**w;lrm=Q(1,2)**a.count(0)/(1-p[0]/2)**w
    x=dict(mass=Q(1),F=F0,H36=H0,D=D,M=M,SM=S0*M,SF=S0*F0,SD=S0*D,LRpF=lrp*F0,LRmF=lrm*F0,LRpD=lrp*D,LRmD=lrm*D,LRpM=lrp*M,LRmM=lrm*M)
    for k,v in x.items():accum[k]+=prob*v
    for i in range(3):immediate[i]+=prob*U[i]*int(i in s);delayed[i]+=prob*I[i]
    cnt['exact_pulse_words']+=1
   assert accum['mass']==1 and accum['H36']==ref and accum['M']==accum['SM']==accum['LRpM']==accum['LRmM']==0
   if not adapt:
    assert delayed==mu
    if tilt0==2:assert immediate==[Q(5,9),Q(7,16),0] and delayed==[Q(244,1125),Q(5913,16000),0]
   vals[tilt0]=(accum,ref);cnt['exact_pulse_cases']+=1
  base,ref0=vals[1];plus,refp=vals[2];minus,refm=vals[Q(1,2)]
  der=sum(-f[i]*U[i]*w*p[i]*(1-p[i])**(w-1)*(int(i==0)-p[0])*(1-(1-p[i])**mm) for i in range(3))
  assert base['SF']==der+base['SD']
  assert plus['F']==base['LRpF']==refp+base['LRpD']
  assert minus['F']==base['LRmF']==refm+base['LRmD']
  allout.append(dict(adaptive=adapt,exact_derivative=str(base['SF']),reference_derivative=str(der),exact_plus_minus=str(plus['F']-minus['F']),reference_plus_minus=str(refp-refm)))
 # Exact occupancy PMF and both martingale second moments on explicit words.
 n=3;B0=4;q=Q(2,3);hist=[Q(0)]*(n+1);a0=[Q(0)]*4
 for word in product(range(n),repeat=B0):
  seen=set();t=0;M1=A1=M2=A2=Q(0)
  for w in [1,1,2]:
   k=n-len(seen);new=set(word[t:t+w])-seen;v=q**(B0-t-w)
   mu=k*(1-q**w);va=k*(1-q**w)*q**w+k*(k-1)*(Q(1,3)**w-q**(2*w))
   d=len(new)-mu;M1+=d;A1+=va;M2+=v*d;A2+=v*v*va;seen.update(new);t+=w
   x,y=moments(n,k,w);ck('uniform_moments',[mu,va],[x,y])
  assert M2==len(seen)-n*(1-q**B0);hist[len(seen)]+=Q(1,n**B0)
  for j,v in enumerate([M1,M2,M1*M1-A1,M2*M2-A2]):a0[j]+=v/Q(n**B0)
  cnt['exact_null_words']+=1
 assert all(x==0 for x in a0);ck('uniform_exact_pmf',hist,pmf(n,B0))
 # Independently reconstruct 36 raw trajectories, first-hit times and direct dense survival algebra.
 meta=read(S/'PULSE_META127.json');d=np.load(S/'PULSE_PATHS127.npz');rec=read(S/'PULSE127.json');null=read(S/'UNIFORM127.json');ev=read(S/'EVALUATION127.json')
 assert all(sha(S/k)==h for k,h in {**rec['files'],**null['files'],**ev['files']}.items())
 for i,r in enumerate(meta):
  if r['core']!=0 or r['rep']>=4:continue
  pth=B/r['path'];assert sha(pth)==r['sha256'];x=read_gzip(pth);es=x['trace']['events'];leg=np.array(sorted(es[32]['root_selection']['law']['actions']));n=len(leg);loc={a:j for j,a in enumerate(leg)};s=loc[r['source']]
  V=modes(r['L'],leg,r['source']);first=np.full(n,129,int)
  for t,e in enumerate(es):a=loc[e['actions'][0]];first[a]=min(first[a],t)
  U=first>=32;I=U&(first<36);U36=first>=36;ck('raw_immediate',V@I,d['imm'][i],0)
  law=es[32]['root_selection']['law'];p=np.zeros(n)
  for a,v in zip(law['actions'],law['p']):p[loc[a]]=v
  p0=tilt(p,s,-[0.,H,-H][r['arm']]);ck('raw_ps',p0[s],d['ps'][i])
  for j,t in enumerate(T):
   m=t-36;F0=V@(U36&(first<t));hh=V@(U36*(1-(1-p0)**m));ck('raw_delay',F0,d['delay'][i,j],1e-12);ck('raw_H36',hh,d['H36'][i,j])
   drift=np.zeros(len(MODES))
   for ti in range(36,t,4):
    law=es[ti]['root_selection']['law'];pp=np.zeros(n)
    for a,v in zip(law['actions'],law['p']):pp[loc[a]]=v
    drift+=V@((first>=ti)*(1-p0)**(t-ti-4)*((1-p0)**4-(1-pp)**4))
   ck('raw_D',drift,d['D'][i,j],1e-9);ck('raw_M',F0-hh-drift,d['M'][i,j],1e-9)
  cnt['raw_pulse_paths']+=1
 assert cnt['raw_pulse_paths']==36
 u=np.load(S/'UNIFORM127.npz');ck('cohort_readback',cohort_stats(u['simulated_paths']),u['cohort_stats']);ck('historical_stat',cohort_stats(u['observed_paths'])[0],u['observed_stats'])
 for j in range(4):assert int((u['cohort_stats'][:,j]<=u['observed_stats'][j]).sum())==null['marginal_lower_tails'][j]['count']
 assert int(np.all(u['cohort_stats'][:,:2]<=u['observed_stats'][:2],axis=1).sum())==null['joint_mean_lower']['count']
 # exact expected full-budget count from DP, compare independent categorical estimate.
 n=R['null_n'];B0=R['null_B'];p=u['pmf'];k=np.arange(n+1);mu=k@p;var=(k-mu)**2@p
 ck('null_dp_mean',mu,null['exact_mean'],1e-9);ck('null_dp_var',var,null['exact_variance'],1e-8)
 for arr in [u['simulated_paths'],u['categorical_paths']]:
  se=arr.std(0,ddof=1)/np.sqrt(len(arr));assert abs(arr[:,0].mean()-mu)<6*se[0]
  assert np.max(abs(arr[:,[1,3,5,6]].mean(0))/se[[1,3,5,6]])<6
  cnt['independent_sample_checks']+=1
 out=dict(status='PASS_SCOPED_SAME_AGENT_AUDIT',counts=dict(cnt),checks=dict(ch),exact_controls=allout,inputs={f:sha(S/f) for f in ['REGISTRATION.json','PULSE127.json','UNIFORM127.json','EVALUATION127.json','PULSE_PATHS127.npz','UNIFORM127.npz']},seconds=time.monotonic()-st,scope='Fraction exact fixed/adaptive pulse words and occupancy paths, direct first-hit replay and separate categorical simulation; same agent, not native RNG certification.')
 dump(S/'AUDIT127.json',out);print('AUDIT',json.dumps(out),flush=True)
if __name__=='__main__':main()
