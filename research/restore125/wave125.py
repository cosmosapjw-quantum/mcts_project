from pathlib import Path
import numpy as np, math, json, csv, hashlib,time
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import expm_multiply
from scipy.stats import poisson
S=Path(__file__).resolve().parent;B=S.parent;O=B/'mqft_restore124_20261130'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for c in iter(lambda:f.read(8<<20),b''):h.update(c)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def write(p,rows):
 with Path(p).open('w',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');wr.writeheader();wr.writerows(rows)
R=read(S/'REGISTRATION.json');CAP=R['cap']
assert sha(S/'THEORY_REGISTERED125.md')==R['contract_sha']
ST=[(i,j) for i in range(CAP+1) for j in range(CAP+1-i)]
I,J=np.array(ST).T;K=I+J;IDX={s:k for k,s in enumerate(ST)};OVER=len(ST);N=OVER+1
def widths(mode,B):
 out=[];t=0
 while t<B:
  w=1 if mode=='seq' else (4 if mode=='all4' else (1,1,2)[len(out)] if len(out)<3 else 4)
  w=min(w,B-t);out.append(w);t+=w
 return out
def boundary_floor(mode,M):
 t=0;j=0
 while True:
  w=1 if mode=='seq' else (4 if mode=='all4' else (1,1,2)[j] if j<3 else 4)
  if t+w>M:return t
  t+=w;j+=1
def startup(mode,omega,cap=CAP):
 q=1-omega;v=np.zeros(N);m=0;j=0
 while True:
  w=1 if mode=='seq' else (4 if mode=='all4' else (1,1,2)[j] if j<3 else 4)
  if m+w>cap:
   v[-1]=q**m;break
  for i in range(1,w+1):v[IDX[i,m+w-i]]=q**m*math.comb(w,i)*omega**i*q**(w-i)
  m+=w;j+=1
 assert abs(v.sum()-1)<1e-13
 return v
def marginal(v):
 p=np.zeros(CAP+2);np.add.at(p,K,v[:-1]);p[-1]=v[-1];return p
def tv(a,b):return float(.5*np.abs(a-b).sum())
def matrix(nplus,nminus,ap,am,rp,rm,w,stop=False):
 valid=(I<=nplus)&(J<=nminus);idx=np.flatnonzero(valid);i=I[idx];j=J[idx]
 u=ap*(nplus-i);v=am*(nminus-j);Z=u+v+ap*rp*i+am*rm*j
 assert np.min(Z)>0
 d={(0,0):np.ones_like(Z)}
 for l in range(w):
  new={}
  def add(k,x):
   if k not in new:new[k]=np.zeros_like(Z)
   new[k]+=x
  for (a,b),p in d.items():
   x=np.maximum(u-ap*a,0)/Z;y=np.maximum(v-am*b,0)/Z
   assert np.max(x+y)<=1+1e-12
   add((a,b),p*np.maximum(0,1-x-y));add((a+1,b),p*x);add((a,b+1),p*y)
  d=new
 rows=[];cols=[];data=[]
 for (a,b),p in d.items():
  mask=p>0
  if stop:mask&=i==0
  ii=i[mask]+a;jj=j[mask]+b
  assert np.all(ii<=nplus) and np.all(jj<=nminus)
  dst=np.array([IDX.get((int(x),int(y)),OVER) for x,y in zip(ii,jj)],dtype=np.int32)
  rows.extend(dst);cols.extend(idx[mask]);data.extend(p[mask])
 stay=np.flatnonzero(~valid | ((I>0) if stop else False));stay=np.r_[stay,OVER]
 rows.extend(stay);cols.extend(stay);data.extend(np.ones(len(stay)))
 M=coo_matrix((data,(rows,cols)),shape=(N,N)).tocsr()
 assert np.max(abs(np.asarray(M.sum(0)).ravel()-1))<1e-12
 return M
def finite(n,f,alpha,theta,rho,mode):
 np0=int(round(f*n));nm=n-np0;ap=2.;am=1.;rp=n**alpha*math.exp(theta);rm=1/rp;B0=int(math.floor(rho*n));ws=widths(mode,B0)
 P=np.zeros(N);P[IDX[0,0]]=1.;A=P.copy()
 mats={w:matrix(np0,nm,ap,am,rp,rm,w) for w in set(ws)}
 stops={w:matrix(np0,nm,ap,am,rp,rm,w,stop=True) for w in set(ws)}
 for w in ws:P=mats[w]@P;A=stops[w]@A
 assert min(P.min(),A.min())>=0 and max(abs(P.sum()-1),abs(A.sum()-1))<1e-10
 return P,A
def gen(omega,lam):
 rows=[];cols=[];vals=[]
 for k,(i,j) in enumerate(ST):
  if i==0:continue
  q=lam/i;rows.extend([k,IDX.get((i+1,j),OVER),IDX.get((i,j+1),OVER)]);cols.extend([k,k,k]);vals.extend([-q,q*omega,q*(1-omega)])
 Q=coo_matrix((vals,(rows,cols)),shape=(N,N)).tocsr()
 assert np.max(abs(np.asarray(Q.sum(0)).ravel()))<1e-12
 return Q
def lim(omega,lam,rho,mode,alpha):
 v=startup(mode,omega)
 if alpha==2:v=expm_multiply(rho*gen(omega,lam),v)
 assert np.min(v)>=-1e-14 and abs(v.sum()-1)<1e-12
 return v
def bound(n,f,alpha,theta,rho,mode):
 # Explicit conservative uncapped TV upper bound, not fitted to measured TV.
 aplus=2.;amin=1.;np0=int(round(f*n));nm=n-np0;A=aplus*np0+amin*nm;abar=aplus*f+amin*(1-f)
 omega=aplus*f/abar;on=aplus*np0/A;q=1-omega;rp=n**alpha*math.exp(theta);rm=1/rp
 W=1 if mode=='seq' else 4;B0=int(math.floor(rho*n));Cn=A/n*math.exp(-theta)/aplus;lam=abar*math.exp(-theta)/aplus
 best=1.;best_start=1.;detail=None
 for M in [4,8,12,16,24,32]:
  if M>B0 or boundary_floor(mode,M)!=M:continue
  es=q**M+aplus*M*(M-1)/A+M*abs(on-omega)
  best_start=min(best_start,es)
  if alpha>2:
   e=es+B0*A/(aplus*rp)
   if e<best:best=e;detail=dict(M=M,cap=None,startup=es,post=B0*A/(aplus*rp),tail=0.)
  elif W*max(Cn,lam)/n<=1:
   for cap in [8,16,32,64]:
    if cap>min(np0,nm):continue
    i,j=np.indices((cap+1,cap+1));ok=(i>=1)&(i+j<=cap);i=i[ok];j=j[ok]
    u=aplus*(np0-i);v=amin*(nm-j);Z=u+v+aplus*rp*i+amin*rm*j
    eps=float(np.max(abs(n*u/Z-lam*omega/i)+abs(n*v/Z-lam*(1-omega)/i)))
    post=(B0/n)*eps+(B0/n)*W*(Cn**2+lam**2)/n+lam*(M+1)/n
    tail=q**boundary_floor(mode,cap//2)+float(poisson.sf(cap//2-1,lam*rho))
    e=es+post+tail
    if e<best:best=e;detail=dict(M=M,cap=cap,startup=es,post=post,tail=tail,eps=eps)
 return min(1.,best),min(1.,best_start),detail
def startup_moments(omega,mode):
 q=1-omega
 if mode=='seq':mu=1/omega;tv0=0.;multi=0.
 elif mode=='all4':mu=4/(1-q**4);tv0=1-omega*q**3/(1-q**4);multi=(1-q**4-4*omega*q**3)/(1-q**4)
 else:mu=1+q+2*q*q+4*q**4/(1-q**4);tv0=1-omega*(1+q+q**3/(1-q**4));multi=q*q*omega**2+q**4*(1-q**4-4*omega*q**3)/(1-q**4)
 return mu,omega*mu,tv0,multi
def main():
 st=time.monotonic();assert all(sha(B/k)==h for k,h in R['source_hashes'].items())
 cases=[]
 for n in [32,128,512,2048]:
  for f in [.25,.5]:
   for alpha in [2.,2.5]:
    for mode in ['seq','native','all4']:cases.append((n,f,alpha,0.,1.,mode))
 for n in [128,512]:
  for f in [.25,.5]:
   for theta in [-1.,1.]:
    for rho in [.5,2.]:cases.append((n,f,2.,theta,rho,'native'))
 assert len(cases)==64 and len(set(cases))==64
 rr=[];arrays={};limcache={};maxnorm=0.;nb=0
 for n,f,alpha,theta,rho,mode in cases:
  omega=2*f/(1+f);lam=(1+f)*math.exp(-theta)/2
  def get(mode):
   key=(f,alpha,theta,rho,mode)
   if key not in limcache:limcache[key]=lim(omega,lam,rho,mode,alpha)
   return limcache[key]
  P,A=finite(n,f,alpha,theta,rho,mode);L=get(mode);seq=get('seq');a=startup(mode,omega)
  b,b0,detail=bound(n,f,alpha,theta,rho,mode);err=tv(P,L);e0=tv(A,a)
  assert err<=b+1e-10 and e0<=b0+1e-10,(n,f,alpha,theta,rho,mode,err,b,e0,b0)
  key=f'c{len(rr):02d}';arrays[key]=P;arrays[key+'_startup']=A;arrays[key+'_limit']=L;arrays[key+'_seq']=seq;arrays[key+'_startup_limit']=a
  maxnorm=max(maxnorm,*(abs(x.sum()-1) for x in [P,A,L,seq,a]))
  m=marginal(P);l=marginal(L);s=marginal(seq)
  rr.append(dict(key=key,n=n,f=f,alpha=alpha,theta=theta,rho=rho,schedule=mode,omega=omega,lam=lam,startup_tv=e0,joint_tv=err,total_tv=tv(m,l),wrong_seq_joint_tv=tv(P,seq),wrong_seq_total_tv=tv(m,s),limit_seq_joint_tv=tv(L,seq),limit_seq_total_tv=tv(l,s),finite_overflow=float(P[-1]),limit_overflow=float(L[-1]),uncapped_tv_upper=err+min(float(P[-1]),float(L[-1])),startup_bound=b0,uncapped_analytic_bound=b,bound_details=json.dumps(detail,sort_keys=True),p_one=float(m[1]),limit_p_one=float(l[1]),mean_lower=float(K@P[:-1]+(CAP+1)*P[-1]),limit_mean_lower=float(K@L[:-1]+(CAP+1)*L[-1]),initial_multi_positive_lower=float(A[:-1][I>=2].sum()),limit_initial_multi_positive=float(startup_moments(omega,mode)[3]),unfinished_initial=float(A[:-1][I==0].sum())))
  nb+=int(b<1)
  if len(rr)%16==0:print('CASES',len(rr),'seconds',time.monotonic()-st,flush=True)
 np.savez_compressed(S/'WAVE_PMFS125.npz',states=np.array(ST),**arrays);write(S/'WAVE_CASES125.csv',rr)
 sr=[]
 for f in [.25,.5]:
  omega=2*f/(1+f)
  for mode in ['seq','native','all4']:
   mu,mi,d,multi=startup_moments(omega,mode);v=startup(mode,omega);tv0=tv(v,startup('seq',omega))
   assert abs(tv0-d)<=1e-10 and abs(float(v[:-1][I>=2].sum())-multi)<=1e-10
   sr.append(dict(f=f,omega=omega,schedule=mode,mean_total=mu,mean_positive=mi,tv_seq=d,multi_positive=multi,tail=float(v[-1])))
 write(S/'STARTUP125.csv',sr)
 # Growing width counterexample: exact expected distinct and collision upper bound.
 gr=[]
 for n in [128,512,2048,8192,32768]:
  f=.25;np0=n//4;nm=n-np0;A=2*np0+nm
  for gamma in [1/3,.4]:
   w=int(n**gamma);u=2/A;v=1/A
   m=np0*(-math.expm1(w*math.log1p(-u)))+nm*(-math.expm1(w*math.log1p(-v)))
   mp=np0*(-math.expm1(w*math.log1p(-u)))
   col=math.comb(w,2)*(np0*u*u+nm*v*v)
   gr.append(dict(n=n,gamma=gamma,w=w,expected_distinct=m,expected_positive=mp,mean_fraction=m/w,positive_fraction=mp/w,collision_bound=min(1.,col),no_positive=(1-.4)**w))
 write(S/'GROWING_WIDTH125.csv',gr)
 out=dict(status='PASS_SCOPED',cases=len(rr),normalization_max=float(maxnorm),analytic_nontrivial_bounds=nb,max_startup_tv=max(x['startup_tv'] for x in rr),max_joint_tv=max(x['joint_tv'] for x in rr),max_tail=max(max(x['finite_overflow'],x['limit_overflow']) for x in rr),startup_moments=sr,growing_controls=len(gr),files={k:sha(S/k) for k in ['WAVE_PMFS125.npz','WAVE_CASES125.csv','STARTUP125.csv','GROWING_WIDTH125.csv']},seconds=time.monotonic()-st,scope='Exact finite capped laws and derived joint limits; no native MCTS or physical temperature claim.')
 dump(S/'WAVE125.json',out);print('COMPLETE',json.dumps(out),flush=True)
if __name__=='__main__':main()
