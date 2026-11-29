from common117 import *
from instrument81 import *
from itertools import product
from scipy.special import roots_hermite
from scipy.optimize import brentq
from scipy.integrate import quad
import gzip
REG=read(S/'REGISTRATION.json')
G=np.array(list(product(range(3),repeat=4)),int);act=(np.array([1,-1,0])[G]).sum(1);n=len(G)
F=np.exp(-2j*np.pi*np.arange(n)[:,None]*np.arange(n)[None,:]/n)/np.sqrt(n)
def process(r,e):
 p=B/r['path'];assert sha(p)==r['sha256'] and p.stat().st_size==r['bytes']
 with gzip.open(p,'rt') as z:d=json.load(z)
 es=d['trace']['events'];m=d['input'];assert len(es)==128 and m['rep']==0 and m['arm']==ARMS[r['arm']] and m['sources']==r['sources']
 state=RHO0.copy();blocks=[];obs=[];P0=None
 for t in range(32,36):
  l=es[t]['root_selection']['law'];ph=l['phase65'];assert l['t']==t and ph['sources']==r['sources']
  base=soft((10/3)*np.array(l['scores']));ac=np.array(l['actions']);ia=int(np.flatnonzero(ac==r['sources'][0])[0]);ib=int(np.flatnonzero(ac==r['sources'][1])[0])
  if P0 is None:P0=base
  else:ck(e,'frozen_base',base,P0)
  axis,lam,theta,eta,erase=schedule(m['arm'],t);assert not erase
  q,v,meta,err,norm=matrix_step(m['arm'],t,state,base,ia,ib,l['picked']);ck(e,'actual_prob',q,l['p']);ck(e,'actual_post',bloch(v),ph['post']);ck(e,'actual_pre',bloch(state),ph['pre']);ck(e,'actual_prep',meta['prepared'],ph['prepared'])
  q0,v0=scalar_step(m['arm'],t,bloch(state),base,ia,ib,l['picked']);ck(e,'scalar_prob',q0,q);ck(e,'scalar_state',v0,bloch(v))
  K=operators(base[ia]+base[ib],base[ia]/(base[ia]+base[ib]),axis,lam)[:3];U=np.diag([np.exp(-.5j*theta),np.exp(.5j*theta)])
  prep=[np.sqrt((1+eta)/2)*U,np.sqrt((1-eta)/2)*Z@U] if t==32 else [U]
  ks=[[a@u for a in K] for u in prep];ck(e,'Kraus_complete',sum(adj(a)@a for row in ks for a in row),I)
  blocks.append(ks);obs.append(0 if l['picked']==ia else 1 if l['picked']==ib else 2);state=v
 # Kraus path amplitudes with unobserved preparation flag, and purification of mixed input.
 v,U=np.linalg.eigh(RHO0);sqrtR=(U*np.sqrt(v))@adj(U);amp=[]
 for flag in range(2):
  row=[]
  for g in G:
   K=blocks[0][flag][g[0]]
   for t in range(1,4):K=blocks[t][0][g[t]]@K
   row.append((K@sqrtR).ravel())
  amp.append(row)
 A=np.array(amp).transpose(1,0,2).reshape(n,-1)
 R=A@adj(A);p=R.diagonal().real;ck(e,'trace',p.sum(),1);ck(e,'Hermiticity',R,adj(R));assert np.linalg.eigvalsh(R).min()>-1e-11
 # Independent density recursion for every coarse history, no use of Gram.
 Q={():RHO0}
 for t in range(4):
  Q={k+(a,):sum(ks[a]@v@adj(ks[a]) for ks in blocks[t]) for k,v in Q.items() for a in range(3)}
 p0=np.array([np.trace(Q[tuple(g)]).real for g in G]);ck(e,'path_measure',p,p0);idx=int(np.flatnonzero(np.all(G==obs,1))[0]);ck(e,'actual_coarse_posterior',Q[tuple(obs)]/p[idx],state)
 return R,A,p,idx
def readout(R,k,d):
 ph=np.exp(1j*k*d*act);T=ph[:,None]*R*ph.conj()[None,:];p=np.diag(F@T@adj(F)).real
 assert p.min()>-1e-10
 return np.maximum(p,0)/p.sum(),T
def laplace(p,e,control=False):
 # V(x)=x^2/2-W(x)/32; Var(A)<=16, strict convexity >=1/2.
 def v(x):
  z=np.log(p)+x*act;w=logsumexp(z);q=np.exp(z-w);m=q@act;var=q@((act-m)**2)
  return x*x/2-w/32,x-m/32,1-var/32
 x=brentq(lambda x:v(x)[1],-.2,.2);V,_,curv=v(x);assert curv>=.5-1e-14
 out=[]
 for lam in [1.,2.,4.,8.,16.,64.]:
  a,b=roots_hermite(96);xx=x+np.sqrt(2/lam)*a;z=np.array([v(i)[0] for i in xx]);l=-lam*(z-V)+a*a
  exact=V-(logsumexp(np.log(b)+l)-.5*np.log(np.pi))/lam
  one=V+.5*math.log(curv)/lam
  if control:
   q=quad(lambda y:math.exp(-lam*(v(y)[0]-V)),-np.inf,np.inf,epsabs=1e-10)[0]*math.sqrt(lam/(2*np.pi));ck(e,'Laplace_quad',exact,V-math.log(q)/lam,1e-10)
  out.append(dict(lambda_inv_action=lam,exact=float(exact),saddle=float(V),one_loop=float(one),error0=float(abs(exact-V)),error1=float(abs(exact-one))))
 return dict(xstar=x,curvature=curv,values=out)
def main():
 t=time.monotonic();e={};rows=[];mat=[];rng=np.random.default_rng(1170002);fit=read(S/'CALIBRATION117.json');k=fit['kappa'];raw={}
 ck(e,'DFT_unitary',F@adj(F),np.eye(n),1e-10)
 for i,r in enumerate(REG['phase_rows']):
  R,A,p,idx=process(r,e);raw[r['path']]=r['sha256'];z0,_=readout(R,k,0);de=np.diag(p).astype(complex);real=R.real.astype(complex);assert np.linalg.eigvalsh(real).min()>-1e-11
  D=[]
  for d in [.4,.85,1.5]:
   z,T=readout(R,k,d);truth,_=readout(R,1.37,d);null,_=readout(de,k,d);realz,_=readout(real,k,d)
   phase=np.exp(1j*k*d*act);aa=F@(phase[:,None]*A);ck(e,'coherent_branch_readout',z,np.sum(abs(aa)**2,axis=1));ck(e,'diagonal_preserved',T.diagonal(),p);ck(e,'dephase_uniform',null,1/n)
   # Co-transform readout under diagonal rephasing of record basis.
   J=np.exp(1j*.31*act);R1=J[:,None]*T*J.conj()[None,:];FF=F*J.conj()[None,:];ck(e,'gauge_covariance',np.diag(FF@R1@adj(FF)).real,z)
   # finite d derivative on actual matrix and direct analytic commutator
   eps=1e-5;pp,_=readout(R,k,d+eps);pm,_=readout(R,k,d-eps);der=np.diag(F@(1j*k*(act[:,None]-act[None,:])*T)@adj(F)).real;ck(e,'phase_derivative',(pp-pm)/(2*eps),der,1e-8)
   # independent holdout multinomial readout (simulated, separate seed), no fit to these shots
   count=rng.multinomial(4096,truth);nll=lambda q:float(-np.sum(xlogy(count,np.maximum(q,1e-300)))/count.sum())
   D.append(dict(d=d,TV_phase=float(.5*abs(z-z0).sum()),TV_dephase=float(.5*abs(z-null).sum()),TV_real=float(.5*abs(z-realz).sum()),TV_calibration=float(.5*abs(z-truth).sum()),NLL=[nll(x) for x in [z,truth,null,z0,realz]],shots=count.tolist(),pred=z.tolist(),truth=truth.tolist()))
  # Action cumulants from exact probability and independent log characteristic derivative.
  mu=p@act;var=p@((act-mu)**2);eps=1e-4
  w=lambda s:logsumexp(np.log(p)+s*act);ck(e,'action_mean_derivative',(w(eps)-w(-eps))/(2*eps),mu,1e-7);ck(e,'action_variance_derivative',(w(eps)+w(-eps)-2*w(0))/eps**2,var,1e-6)
  ll=laplace(p,e,control=(i%24==0));rows.append(dict(family=r['family'],core=r['core'],arm=r['arm'],raw_path=r['path'],observed_coarse_index=idx,observed_coarse_probability=float(p[idx]),mean_action=float(mu),var_action=float(var),entropy_record=float(H(np.maximum(0,np.linalg.eigvalsh(R)))),imaginary_norm=float(np.linalg.norm(R.imag)),readout=D,laplace=ll));mat.append(R)
 assert len(rows)==144
 np.savez_compressed(S/'RECORD117.npz',rho=np.array(mat),histories=G,action=act)
 dump(S/'PHASE117.json',dict(status='PASS_SCOPED',rows=rows,raw_receipts=raw,checks=e,array_sha=sha(S/'RECORD117.npz'),calibration_sha=sha(S/'CALIBRATION117.json'),holdout_shots=144*3*4096,scope='Frozen actual R81 programmed instrument, declared coherent coarse-record Gram and independent software Ramsey scale estimation; no actual quantum hardware or native physical hbar. Scalar Laplace one-loop belongs to explicitly declared auxiliary integral only.',seconds=time.monotonic()-t))
 print('PHASE',len(rows),e,flush=True)
if __name__=='__main__':main()
