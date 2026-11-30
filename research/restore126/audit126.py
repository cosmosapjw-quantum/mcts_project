from spatial126 import *
from fractions import Fraction as Q
from itertools import product
from collections import defaultdict,Counter
from scipy.stats import t as student
def main():
 st=time.monotonic();checks=defaultdict(float);counts=Counter()
 def ck(k,a,b,tol=1e-10):
  err=float(np.max(np.abs(np.asarray(a,float)-np.asarray(b,float)),initial=0));checks[k]=max(checks[k],err);assert err<=tol,(k,err,tol)
 p=[Q(1,5),Q(3,10),Q(1,2)]
 for w in [1,2,4]:
  for U in product([0,1],repeat=3):
   mu=[Q(0)]*3;mom=[[Q(0) for _ in p] for _ in p];cross=[[Q(0) for _ in p] for _ in p]
   for a in product(range(3),repeat=w):
    pr=math.prod(p[x] for x in a);v=[U[i]*int(i in a) for i in range(3)]
    for i in range(3):
     mu[i]+=pr*v[i]
     for j in range(3):mom[i][j]+=pr*v[i]*v[j];cross[i][j]+=pr*v[i]*a.count(j)
    counts['fraction_wave_words']+=1
   C=[[mom[i][j]-mu[i]*mu[j] for j in range(3)] for i in range(3)]
   J=[[cross[i][j]-mu[i]*w*p[j] for j in range(3)] for i in range(3)]
   ex=[[Q(U[i])*w*p[i]*(1-p[i])**(w-1)*(int(i==j)-p[j]) for j in range(3)] for i in range(3)]
   assert J==ex
   ck('exact_mu',mu,np.array(U)*hit(np.array(p,float),w))
   ck('exact_cov',C,covproject(np.array(p,float),np.array(U),np.eye(3),w))
   if w==4 and U==(1,1,0):
    assert C[0][1]==-Q(224031,6250000) and C[0][0]+C[1][1]-2*C[0][1]==Q(1983879,4000000)
    assert J[0][1]-J[1][1]==-Q(411,1000) and J[0][1]-J[1][0]==-Q(507,12500)
   counts['fraction_wave_cases']+=1
 # Exact adaptive and fixed terminal potential, all ordered trajectories.
 f=[Q(1),Q(-1),Q(0)];B0=4;wds=[1,1,2];r=[1-x for x in p]
 H0=sum(f[i]*(1-r[i]**B0) for i in range(3))
 ctl=[]
 for adaptive in [False,True]:
  mass=EM=EM2=EA=EF=EF2=ED=ES=EFS=Q(0)
  for word in product(range(3),repeat=B0):
   t=0;seen=set();prob=Q(1);D=M=A=score=Q(0)
   for w in wds:
    z=[p[i]*(2 if adaptive and i in seen else 1) for i in range(3)];q=[x/sum(z) for x in z]
    a=word[t:t+w];prob*=math.prod(q[i] for i in a)
    U=[int(i not in seen) for i in range(3)];v=[f[i]*r[i]**(B0-t-w) for i in range(3)]
    mu=[U[i]*(1-(1-q[i])**w) for i in range(3)];mu0=[U[i]*(1-r[i]**w) for i in range(3)]
    obs=[U[i]*int(i in a) for i in range(3)]
    M+=sum(v[i]*(obs[i]-mu[i]) for i in range(3));D+=sum(v[i]*(mu[i]-mu0[i]) for i in range(3))
    for i in range(3):
     for j in range(3):
      c=mu[i]*(1-mu[i]) if i==j else U[i]*U[j]*((1-q[i]-q[j])**w-(1-q[i])**w*(1-q[j])**w)
      A+=v[i]*v[j]*c
    score+=a.count(0)-w*q[0];seen.update(a);t+=w
   F=sum(f[i] for i in seen);assert F==H0+D+M
   if not adaptive:assert D==0
   mass+=prob;EM+=prob*M;EM2+=prob*M*M;EA+=prob*A;EF+=prob*F;EF2+=prob*F*F;ED+=prob*D;ES+=prob*score;EFS+=prob*F*score
   counts['terminal_words']+=1
  assert mass==1 and EM==0 and EM2==EA and ES==0 and EF==H0+ED
  if not adaptive:assert EF2-EF*EF==EA
  # Independent finite difference of exact word probability under shifted source.
  def expect(h):
   out=0.
   for word in product(range(3),repeat=4):
    seen=set();t=0;pr=1.
    for w in wds:
     z=[float(p[i])*(2 if adaptive and i in seen else 1)*math.exp(h*(i==0)) for i in range(3)];q=[x/sum(z) for x in z];a=word[t:t+w]
     pr*=math.prod(q[i] for i in a);seen.update(a);t+=w
    out+=pr*sum(float(f[i]) for i in seen)
   return out
  ck('path_derivative',float(EFS),(expect(1e-5)-expect(-1e-5))/2e-5,2e-9)
  ctl.append(dict(adaptive=adaptive,EM=str(EM),EM2=str(EM2),EA=str(EA),ED=str(ED),EF=str(EF),variance=str(EF2-EF*EF),response=str(EFS)))
 # Separate dense long-double formula on registered states, and all saved identities.
 sp=read(S/'SPATIAL126.json');ev=read(S/'EVALUATION126.json')
 assert all(sha(S/k)==h for k,h in {**sp['files'],**ev['files']}.items())
 for z in read(S/'DENSE_STATES126.json'):
  p0=np.array(z['p'],np.longdouble);U=np.array(z['U'],bool);V=np.array(z['V'],np.longdouble);w=z['w'];mu=U*(1-(1-p0)**w)
  C=np.zeros((len(U),len(U)),np.longdouble)
  for i in np.flatnonzero(U):
   C[i,i]=mu[i]*(1-mu[i])
   for j in np.flatnonzero(U[:i]):
    C[i,j]=C[j,i]=(1-p0[i]-p0[j])**w-((1-p0[i])*(1-p0[j]))**w
  assert np.max(C-np.diag(np.diag(C)))<=1e-16
  ck('longdouble_dense',V@C@V.T,z['C']);counts['dense_states']+=1
 d=np.load(S/'SPATIAL_PATHS126.npz');meta=read(S/'PATH_META126.json')
 ck('readback_endpoint',d['F'],d['H0']+d['D']+d['M'],1e-9)
 assert len(meta)==560
 for i,m in enumerate(meta):
  w=d['wave'][d['offset'][i]:d['offset'][i+1]]
  assert w[:,1].sum()==m['budget']
  ck('readback_novelty',w[:,2].sum(),d['F'][i,0]);ck('readback_M',w[:,5].sum(),d['M'][i,0]);ck('readback_A',w[:,6].sum(),d['A'][i,0,0]);counts['paths']+=1
 # Source-only perturbation contract: all three arm specs identical except logit_h, same opening/seed.
 ix={}
 for z in meta:
  path=B/z['path'];assert sha(path)==z['sha256']
  with gzip.open(path,'rt') as f:h=json.loads(next(f))
  j=h['job'];spec=j['spec'];assert spec['source_h']==0 and spec['root_law']['logit_h']==z['h']
  spec['root_law']['logit_h']=0.
  k=(z['L'],z['core'],z['beta_index'],z['rep'])
  a=(j['opening'],spec)
  assert ix.get(k,a)==a;ix[k]=a;counts['raw_headers']+=1
 assert len(ix)==240
 # Explicit post-registered control variate: same fixed h0 potential, expectation unchanged if LR normalized.
 # It does not replace or tune registered response.
 ids={(r['L'],r['beta_index'],r['h'],r['core'],r['rep']):i for i,r in enumerate(meta)}
 centered=[]
 for L in [13,15,17,19,21]:
  for bi in [1,2]:
   rr=[]
   for g in range(8):
    b=np.array([ids[L,bi,0.,g,r] for r in range(2)]);mi=np.array([ids[L,bi,-.5,g,r] for r in range(2)]);pl=np.array([ids[L,bi,.5,g,r] for r in range(2)])
    lr=np.array([meta[i]['lr_plus']-meta[i]['lr_minus'] for i in b])
    raw=(lr[:,None]*d['F'][b]).mean(0);cv=(lr[:,None]*(d['F'][b]-d['H0'][b])).mean(0);obs=(d['F'][pl]-d['F'][mi]).mean(0)
    ck('centered_lr_identity',raw-cv,(lr[:,None]*d['H0'][b]).mean(0));rr.append((raw,cv,obs))
   a=np.array(rr)
   for j,n in enumerate(MODES):
    x=a[:,:,j];mu=x.mean(0);se=x.std(0,ddof=1)/math.sqrt(8)
    centered.append(dict(L=L,beta_index=bi,mode=n,raw_mean=float(mu[0]),centered_mean=float(mu[1]),actual_mean=float(mu[2]),raw_se=float(se[0]),centered_se=float(se[1]),actual_se=float(se[2])))
 write(S/'CENTERED_LR126.csv',centered)
 out=dict(status='PASS_SCOPED_SAME_AGENT_AUDIT',counts=dict(counts),checks=dict(checks),exact_terminal_controls=ctl,centered_LR_rows=len(centered),centered_LR_se_reduced=sum(x['centered_se']<x['raw_se'] for x in centered),files={'CENTERED_LR126.csv':sha(S/'CENTERED_LR126.csv')},seconds=time.monotonic()-st,scope='Exact Fraction and independent dense and raw header/endpoint checks; post-registered centered LR diagnostic only; same-agent.')
 dump(S/'AUDIT126.json',out);print('AUDIT',out,flush=True)
if __name__=='__main__':main()
