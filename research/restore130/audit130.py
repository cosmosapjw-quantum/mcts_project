from reference130 import *
from fractions import Fraction as Q
from itertools import product
from collections import defaultdict,Counter
def main():
 st=time.monotonic();err=defaultdict(float);cnt=Counter()
 def ck(k,a,b,tol=1e-9):
  e=float(np.max(abs(np.asarray(a,float)-np.asarray(b,float)),initial=0));err[k]=max(err[k],e);assert e<=tol,(k,e,tol)
 c=read(S/'COMPUTATION130.json');assert all(sha(S/k)==h for k,h in c['files'].items())
 for r in R['input_receipts']:
  assert sha(B/r['path'])==r['sha256'] and sha(B/r['manifest'])==r['manifest_sha']
  m=read(B/r['manifest']);assert m['files'][str(Path(r['path']).relative_to(Path(r['manifest']).parent))]==r['sha256'];cnt['published_inputs']+=1
 # Exact rational transfer trace = square partition function, including periodic duplicate bonds L2.
 s=list(product([-1,1],repeat=2));dot=lambda a,b:sum(x*y for x,y in zip(a,b))
 row=lambda a:2*a[0]*a[1]
 T=[[Q(2)**((row(a)+row(b))//2+dot(a,b)) for b in s] for a in s]
 z=sum(T[i][j]*T[j][i] for i,j in product(range(4),repeat=2));assert z==Q(67073,128)
 Z=E=EB=EMB=Q(0)
 for a in product([-1,1],repeat=4):
  b=2*(a[0]*a[1]+a[2]*a[3]+a[0]*a[2]+a[1]*a[3]);w=Q(2)**b;m=Q(sum(a),4)**2
  Z+=w;E+=w*m;EB+=w*b;EMB+=w*m*b;cnt['exact_spin_states']+=1
 assert Z==z and E/Z==Q(65792,67073) and EMB/Z-E*EB/Z**2==Q(672139264,4498787329)
 # Independent dense transfer and exact conditional stationary row entropy, field derivative.
 def dense(L,K,H=0.):
  a=np.array(list(product([-1,1],repeat=L)),float);m=a.sum(1);b=(a*np.roll(a,-1,axis=1)).sum(1)
  energy=(b[:,None]+b[None,:])/2+a@a.T;T=np.exp(K*energy+H*(m[:,None]+m[None,:])/2)
  return T,energy,m,a
 for L in [2,4,6]:
  for K in ([math.log(2)] if L==2 else R['transfer_K']):
   T,E,M,a=dense(L,K);ev,u=np.linalg.eigh(T);v=u[:,-1]*np.sign(u[:,-1].sum());l=ev[-1]
   p=T*v[:,None]*v[None,:]/l;P=T*v[None,:]/(l*v[:,None])
   ck('row_stochastic',P.sum(1),1);ck('row_detailed_balance',p,p.T);ck('row_stationary',p.sum(0),v*v)
   Hrate=-np.sum(p*np.log(P))/L
   ck('row_entropy',Hrate,(math.log(l)-K*np.sum(p*E))/L)
   deriv=.5*(M[:,None]+M[None,:])*T;b=deriv@v
   ch=(v@(.25*(M[:,None]+M[None,:])**2*T)@v+2*np.sum((u[:,:-1].T@b)**2/(l-ev[:-1])))/(l*L)
   r=solve(L,K)
   ck('dense_loglambda',math.log(l),r['log_lambda']);ck('dense_gap',math.log(l/ev[-2]),r['transfer_gap'])
   ck('dense_entropy',Hrate,r['entropy_rate_per_site']);ck('dense_susceptibility',ch,r['chi'],1e-7)
   # Independent field and coupling finite difference of dense eigenvalues.
   d=1e-5
   ff=lambda k,h:math.log(np.linalg.eigvalsh(dense(L,k,h)[0])[-1])
   dk=(ff(K+d,0)-ff(K-d,0))/(2*d)
   fd=(ff(K,d)-2*ff(K,0)+ff(K,-d))/(d*d*L)
   ck('coupling_fd',dk,r['mean_bond_per_row'],2e-6)
   ck('field_fd_relative',fd/r['chi'],1,2e-5)
   cnt['dense_cases']+=1
 # Independent Walsh-Hadamard multiplication for all saved PF states.
 def had(x):
  a=np.array(x,float,copy=True);h=1
  while h<len(a):
   z=a.reshape(-1,2*h);l=z[:,:h].copy();r=z[:,h:].copy();z[:,:h]=l+r;z[:,h:]=l-r;h*=2
  return a
 import csv
 stt=np.load(S/'TRANSFER_STATES130.npz')
 rr=list(csv.DictReader(open(S/'TRANSFER130.csv')))
 for r in rr:
  L=int(r['L']);K=float(r['K']);v=stt[f'L{L}_K{K:.12g}'];s=spin(L);h=(s*np.roll(s,-1,axis=1)).sum(1);D=np.exp(K*(h-L)/2);w=np.array([i.bit_count() for i in range(2**L)]);a=math.exp(-2*K);e=(1+a)**(L-w)*(1-a)**w
  z=D*had(e*had(D*v))/len(v);l=math.exp(float(r['log_lambda'])-2*K*L)
  ck('walsh_pf_relative',np.linalg.norm(z-l*v)/l,0,1e-10);ck('pf_normalization',v@v,1);assert v.min()>0
  cnt['walsh_cases']+=1
 # Exact periodic 2x2 SW transition, multiedges retained, direct bond subset enumeration.
 K=.35;L=2;n=4;s=np.array(list(product([-1,1],repeat=n)));edges=[]
 for y in range(L):
  for x in range(L):i=y*L+x;edges.extend([(i,y*L+(x+1)%L),(i,((y+1)%L)*L+x)])
 E=np.array(edges);p=np.exp(K*np.sum(s[:,E[:,0]]*s[:,E[:,1]],axis=1));p/=p.sum();T=np.zeros((16,16));prob=-math.expm1(-2*K)
 for i,si in enumerate(s):
  eligible=[(a,b) for a,b in edges if si[a]==si[b]]
  for mask in range(2**len(eligible)):
   comp=[{j} for j in range(n)]
   for k,(a,b) in enumerate(eligible):
    if mask>>k&1:
     A=next(z for z in comp if a in z);B0=next(z for z in comp if b in z)
     if A is not B0:comp.remove(A);comp.remove(B0);comp.append(A|B0)
   valid=[j for j,sj in enumerate(s) if all(len({sj[k] for k in z})==1 for z in comp)]
   assert len(valid)==2**len(comp)
   w=prob**mask.bit_count()*(1-prob)**(len(eligible)-mask.bit_count())/len(valid)
   T[i,valid]+=w;cnt['SW_bond_patterns']+=1
 ck('SW_rows',T.sum(1),1);ck('SW_DB',p[:,None]*T,p[None,:]*T.T);ck('SW_stationary',p@T,p)
 ep=float(np.sum(p[:,None]*T*np.log((p[:,None]*T)/(p[None,:]*T.T))))
 ck('SW_entropy_production',ep,0)
 # All raw dynamic series and both windows: direct dot products independent from FFT.
 d=read(S/'DYNAMIC130.json');raw=np.fromfile(S/'DYNAMIC_RAW130.bin',dtype=np.int32).reshape(66,8192,2);v=np.load(S/'DYNAMIC_SERIES130.npz')['raw'];assert np.array_equal(raw,v)
 for r in d['chains']:
  a=raw[r['id']];n=r['L']**2;x=a[:,1]/n if r['observable']=='bond' else (a[:,0]/n)**2
  z=x-x.mean();c0=z@z/len(z);rho=[1.]+[float(z[k:]@z[:-k]/(len(z)-k)/c0) for k in range(1,65)]
  ck('scalar_acf',rho,r['acf']);ck('tau32',.5+sum(rho[1:33]),r['tau32']);ck('tau64',.5+sum(rho[1:]),r['tau64']);cnt['dynamic_chain_observables']+=1
 # Fresh dynamic equilibrium comparison with prior independent critical square data.
 refs=read(S/'REFERENCE130.json')['critical_rows'];prior=read(pin(U/'MC_STATS115.json'))['rows'];compare=[]
 for g in d['groups']:
  if g['K']!=R['KC']:continue
  p0=next(r for r in prior if r['role']=='uniform' and r['x']==0 and r['L']==g['L'])
  mu=p0['obs']['bond'] if g['observable']=='bond' else p0['obs']['chi']/g['L']**2
  a=g['metrics']['mean'];compare.append(dict(L=g['L'],observable=g['observable'],prior=mu,fresh=a['mean'],lo=a['lo'],hi=a['hi'],prior_inside_fresh_interval=bool(a['lo']<=mu<=a['hi'])))
 dump(S/'DYNAMIC_COMPARISON130.json',compare)
 # No reinterpretation of original physical claim.
 out=dict(status='PASS_SCOPED_SAME_AGENT_AUDIT',counts=dict(cnt),checks=dict(err),SW_EP=ep,dynamic_comparisons=len(compare),dynamic_prior_inside=sum(z['prior_inside_fresh_interval'] for z in compare),files={'DYNAMIC_COMPARISON130.json':sha(S/'DYNAMIC_COMPARISON130.json')},inputs={k:sha(S/k) for k in ['REGISTRATION.json','COMPUTATION130.json','REFERENCE130.json','TRANSFER130.csv','TRANSFER_STATES130.npz','DYNAMIC130.json','DYNAMIC_SERIES130.npz']},seconds=time.monotonic()-st,scope='Separate exact rational trace/partition, dense transfer response, Walsh transform, exact SW DB and direct scalar autocorrelation; same agent. No native physical certification.')
 dump(S/'AUDIT130.json',out);print('AUDIT',out,flush=True)
if __name__=='__main__':main()
