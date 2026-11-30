from pathlib import Path
import numpy as np,math,json,csv,hashlib,time,gzip,itertools
from scipy.special import logsumexp,roots_hermite,xlogy
from scipy.optimize import root,brentq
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
R=read(S/'REGISTRATION.json');assert sha(S/'THEORY_REGISTERED133.md')==R['contract_sha']
def pinned(n,f):
 d=next(B.glob(f'mqft_restore{n}_20*'));p=d/f;assert sha(p)==R['source_hashes'][str(p.relative_to(B))];return p
def stage(n,f):return read(pinned(n,f))
G=np.array(list(itertools.product(range(3),repeat=4)),int);J=np.array([1,-1,0])[G];A=J.sum(1);n=len(A)
DEL=J[:,None,:]-J[None,:,:];DA=A[:,None]-A[None,:];D2=np.sum(DEL**2,axis=2);lag=(np.arange(n)[:,None]-np.arange(n)[None,:])%n
F=np.exp(-2j*np.pi*np.arange(n)[:,None]*np.arange(n)[None,:]/n)/np.sqrt(n)
def tv(a,b):return float(.5*np.abs(np.asarray(a)-np.asarray(b)).sum())
def qread(z,signed=False):
 q=np.diag(np.fft.fft(np.fft.ifft(z,axis=1),axis=0));assert np.max(abs(q.imag))<1e-10 and (signed or q.real.min()>-1e-10)
 return q.real
def lagread(z):
 a=np.bincount(lag.ravel(),weights=z.real.ravel(),minlength=n)+1j*np.bincount(lag.ravel(),weights=z.imag.ravel(),minlength=n)
 return np.fft.fft(a).real/n
def phased(z,theta):
 v=np.exp(1j*(J@np.asarray(theta,float)));return v[:,None]*z*v.conj()[None,:]
def gauss(z,k,s,kind,d=.85):
 return phased(z,np.full(4,k*d))*np.exp(-.5*(k*s)**2*(DA**2 if kind=='common' else D2))
def ck(err,k,a,b,tol=1e-10):
 e=float(np.max(np.abs(np.asarray(a)-np.asarray(b)),initial=0));err[k]=max(err.get(k,0),e);assert e<tol,(k,e,tol)
def calibration(err):
 cal=stage(117,'CALIBRATION117.json');rr=stage(117,'RAMSEY_SHOTS117.json')['rows'];v=np.array([[z[k] for k in ['d','axis','n','plus']] for z in rr]);d,ax,N,y=v.T
 def model(z):
  k,V=z;c=np.where(ax==0,np.cos(k*d),np.sin(k*d));s=np.where(ax==0,-np.sin(k*d),np.cos(k*d));p=(1+V*c)/2;D=np.stack([V*d*s/2,c/2],1);return p,D
 def fun(z):
  p,D=model(z);return D.T@((N*p-y)/(p*(1-p)))
 f=root(fun,[cal['kappa'],cal['visibility']],tol=1e-11);assert f.success
 p,D=model(f.x);FI=D.T@((N/(p*(1-p)))[:,None]*D)
 ck(err,'independent_calibration_estimate',f.x,[cal['kappa'],cal['visibility']],2e-5)
 ck(err,'independent_calibration_NLL',-np.sum(xlogy(y,p)+xlogy(N-y,1-p)),cal['NLL'],1e-5)
 p,D=model([cal['kappa'],cal['visibility']]);ck(err,'calibration_fisher',D.T@((N/(p*(1-p)))[:,None]*D),cal['fisher'],1e-7)
 return dict(frozen=cal,independent_root=f.x.tolist(),independent_score=fun(f.x).tolist(),independent_SE=np.sqrt(np.diag(np.linalg.inv(FI))).tolist(),shots=int(N.sum()),scope='Readback of independently generated R117 software Ramsey acquisition. Frozen fit used for all R133 predictions, no fit to new shots.')
def rebuild(z,err):
 p=B/z['path'];assert sha(p)==z['sha256'] and p.stat().st_size==z['bytes']
 with gzip.open(p,'rt') as f:raw=json.load(f)
 es=raw['trace']['events'][32:36];assert raw['input']['sources']==z['sources'] and raw['input']['rep']==0
 p0=None;prior=None;pp=None;observed=[];pathp=1.;actual=[]
 for t,ev in enumerate(es,32):
  l=ev['root_selection']['law'];ph=l['phase65'];assert l['t']==t and ph['sources']==z['sources'] and ph['lambda81']==.65 and ph['axis81']==[0.,1.,0.] and not ph['erase81']
  sc=np.array(l['scores']);b=np.exp((10/3)*(sc-sc.max()));b/=b.sum();ac=l['actions'];ia,ib=[ac.index(j) for j in z['sources']];m=b[ia]+b[ib];r=b[ia]/m;e=np.array([.35*r+.65,.35*r])
  row=np.stack([m*e,m*(1-e),np.full(2,1-m)],1);assert row.min()>0
  ck(err,'raw_pair_parameters',[m,r,*e],[ph['pair_mass'],ph['population_a'],ph['e0'],ph['e1']])
  if t==32:
   prior=np.array([(1+.8*.9*np.sin(ph['rotation']))/2,(1-.8*.9*np.sin(ph['rotation']))/2]);pp=prior.copy();p0=b;rows=row
   ck(err,'prep_initial',ph['pre'],[.8,0,0])
  else:
   ck(err,'frozen_base',b,p0);ck(err,'frozen_eigenweights',row,rows);ck(err,'actual_pre_y',pp[0]-pp[1],ph['pre'][1]);assert ph['rotation']==0 and ph['eta81']==1.
  ck(err,'actual_prepared_y',pp[0]-pp[1],ph['prepared'][1])
  coarse=pp@row;pred=b.copy();pred[ia]=coarse[0];pred[ib]=coarse[1]
  ck(err,'actual_probability',pred,l['p'])
  k=l['picked'];j=0 if k==ia else 1 if k==ib else 2;observed.append(j);pathp*=coarse[j];pp=pp*row[:,j]/coarse[j]
  ck(err,'actual_post_y',pp[0]-pp[1],ph['post'][1]);ck(err,'actual_post_transverse',np.array(ph['post'])[[0,2]],0)
  actual.append(dict(t=t,outcome=int(j),p=float(coarse[j]),posterior_y=float(pp[0]-pp[1]),native_action=int(ac[k])))
 v=np.sqrt(prior[None,:]*np.prod(row[:,G],axis=2).T);rho=v@v.T;idx=int(np.flatnonzero(np.all(G==observed,axis=1))[0]);ck(err,'observed_path_probability',rho[idx,idx],pathp)
 return rho,v,dict(family=z['family'],core=z['core'],arm=z['arm'],path=z['path'],observed=observed,observed_index=idx,actual=actual,prior_y=prior.tolist(),eigenweights=row.tolist())
def euclidean(p):
 def vals(x):
  z=np.log(p)+x*A;w=logsumexp(z);q=np.exp(z-w);m=q@A;d=A-m;v=q@(d*d);k3=q@(d**3);k4=q@(d**4)-3*v*v
  return x*x/2-w/32,x-m/32,1-v/32,-k3/32,-k4/32
 x=brentq(lambda x:vals(x)[1],-.2,.2);V,der,h,a,b=vals(x);coef=5*a*a/(24*h**3)-b/(8*h*h);assert .5-1e-12<=h<=1+1e-12 and abs(x)<=.125+1e-12
 H,weights=roots_hermite(128);rows=[]
 for l in R['lambda_inv_action']:
  xx=x+np.sqrt(2/l)*H;vv=np.array([vals(q)[0] for q in xx]);exact=V-(logsumexp(np.log(weights)-l*(vv-V)+H**2)-.5*np.log(np.pi))/l
  one=V+math.log(h)/(2*l);two=one-coef/l**2
  rows.append(dict(lambda_inv_action=l,exact=float(exact),saddle=float(V),one_loop=float(one),two_loop=float(two),error0=abs(exact-V),error1=abs(exact-one),error2=abs(exact-two),scaled_remainder=float(l*l*(one-exact)),coefficient=float(coef)))
 return dict(xstar=x,Vstar=V,curvature=h,third=a,fourth=b,coefficient=coef,values=rows)
def main():
 st=time.monotonic();assert all(sha(B/k)==h for k,h in R['source_hashes'].items())
 err={};cal=calibration(err);dump(S/'CALIBRATION_READBACK133.json',cal);k=cal['frozen']['kappa'];se=cal['frozen']['SE'][0]
 old=stage(117,'PHASE117.json');source=np.load(pinned(117,'RECORD117.npz'));assert np.array_equal(source['histories'],G) and np.array_equal(source['action'],A)
 rows=[];lr=[];phase=[];shots=[];qpred=[];counts=[];diags=[];hess=[];records=[];gram=[]
 dir0=np.array([1.,-2.,1.,0.])/np.sqrt(6);d0=np.array([.4,.85,1.5,.25])
 for i,z in enumerate(R['raw_receipts']):
  rho,v,meta=rebuild(z,err);p=rho.diagonal().copy();gram.append(rho);ck(err,'R117_Gram',rho,source['rho'][i]);ck(err,'trace',rho.trace(),1);ck(err,'observed_index',meta['observed_index'],old['rows'][i]['observed_coarse_index']);assert np.min(p)>0
  eig=np.linalg.eigvalsh(rho);assert eig.min()>-1e-11
  P=rho*(DA==0);D=np.diag(p);qP=qread(P);qD=qread(D);ck(err,'full_dephase_uniform',qD,np.full(n,1/n));tP=tv(qP,qD);tP_trace=.5*np.abs(np.linalg.eigvalsh(P-D)).sum()
  assert tP>0 and qP[0]>1/n and tP<=tP_trace+1e-12
  q0=qread(rho);q1=qread(phased(rho,np.full(4,np.pi/2)));sep=tv(q0,q1);assert sep>0
  for theta in np.linspace(0,2*np.pi,R['phase_grid']):
   q=qread(phased(rho,np.full(4,theta)));phase.append(dict(context=i,theta=float(theta),q0=float(q[0]),TV_dephase=tv(q,qD),TV_pinched=tv(q,qP)))
  for j0 in [1,8,64,512]:
   qa=qread(phased(rho,np.full(4,2*np.pi*j0)));qb=qread(phased(rho,np.full(4,2*np.pi*j0+np.pi/2)));ck(err,'periodic_sequence_0',qa,q0);ck(err,'periodic_sequence_1',qb,q1)
  # Directional coherent readout Hessian: actual analytic response over all outcomes.
  T=phased(rho,k*d0);base=qread(T);H=np.empty((4,4,n));Jac=np.empty((4,n))
  for j in range(4):
   Jac[j]=qread(1j*k*DEL[:,:,j]*T,signed=True)
   for j2 in range(4):H[j,j2]=qread(-k*k*DEL[:,:,j]*DEL[:,:,j2]*T,signed=True)
  ck(err,'gradient_sum',Jac.sum(1),0);ck(err,'hessian_sum',H.sum(2),0);ck(err,'hessian_symmetry',H,H.swapaxes(0,1))
  dH=np.einsum('i,j,ijk->k',dir0,dir0,H);dJ=dir0@Jac;fd=[]
  for h in [.001,.0005]:
   x=qread(phased(rho,k*(d0+h*dir0)));y=qread(phased(rho,k*(d0-h*dir0)));g=(x-y)/(2*h);a=(x+y-2*base)/h**2;ck(err,'phase_gradient_fd',g,dJ,2e-5);ck(err,'phase_Hessian_fd',a,dH,2e-5);fd.append(dict(h=h,gradient_error=float(abs(g-dJ).max()),hessian_error=float(abs(a-dH).max())))
  J0=np.array([k,-k]);dphase=np.einsum('i,ij->j',d0,Jac)/k;I_theta=float(np.sum(dphase**2/np.maximum(base,1e-300)));Fscale=I_theta*np.outer(J0,J0);ck(err,'gauge_null',Fscale@np.ones(2),0)
  hess.append(dict(context=i,jacobian=Jac.tolist(),hessian=H.tolist(),directional_gradient=dJ.tolist(),directional_Hessian=dH.tolist(),FD=fd,scale_fisher=Fscale.tolist()))
  # Prior R117 holdout readback, unchanged fit.
  for rr in old['rows'][i]['readout']:
   d=rr['d'];q=qread(phased(rho,np.full(4,k*d)));qt=qread(phased(rho,np.full(4,R['truth_kappa']*d)));ck(err,'prior_heldout_prediction',q,rr['pred']);ck(err,'prior_heldout_truth',qt,rr['truth'])
   y=np.array(rr['shots']);assert y.sum()==4096
   ck(err,'prior_heldout_NLL',-np.sum(xlogy(y,np.maximum(q,1e-300)))/y.sum(),rr['NLL'][0])
  # New, fixed noisy-reference experiments with independent software shot streams.
  for kindi,kind in enumerate(['common','independent']):
   target=P if kindi==0 else D;qtarget=qP if kindi==0 else qD;nd=np.linalg.norm(rho-target)
   for si,s in enumerate(R['sigma_d']):
    zz=gauss(rho,k,s,kind,R['d_mean']);q=qread(zz);truth=qread(gauss(rho,R['truth_kappa'],s,kind,R['d_mean']))
    ck(err,'gaussian_lag_readout',q,lagread(zz));ck(err,'gaussian_diagonal',zz.diagonal(),p);ck(err,'gaussian_trace',q.sum(),1);assert np.linalg.eigvalsh(zz).min()>-1e-11
    dist=.5*np.abs(np.linalg.eigvalsh(zz-target)).sum();bound=np.sqrt(n)/2*np.exp(-.5*(k*s)**2)*nd
    assert dist<=bound+1e-10 and tv(q,qtarget)<=dist+1e-10
    noise0=qread(phased(rho,np.full(4,k*R['d_mean'])));qlo=qread(gauss(rho,k-1.96*se,s,kind,R['d_mean']));qhi=qread(gauss(rho,k+1.96*se,s,kind,R['d_mean']))
    # generator is the exact integrated marginal distribution, not hardware.
    assert truth.min()>-1e-12;truth=np.maximum(truth,0);truth/=truth.sum()
    c=np.stack([np.random.default_rng(np.random.SeedSequence([R['new_shot_seed'],i,kindi,si,b])).multinomial(R['shots_per_block'],truth) for b in range(R['shot_blocks'])]);assert np.all(c.sum(1)==R['shots_per_block'])
    nll=lambda v:float(-np.sum(xlogy(c.sum(0),np.maximum(v,1e-300)))/c.sum())
    models=[q,truth,noise0,qD,qtarget,qlo,qhi]
    shots.append(dict(context=i,kind=kind,sigma=s,TV_limit=tv(q,qtarget),TD_limit=dist,bound=float(bound),TV_full_dephase=tv(q,qD),TV_calibration=tv(q,truth),TV_calibration95_max=max(tv(q,qlo),tv(q,qhi)),NLL=[nll(v) for v in models]))
    qpred.append(models);counts.append(c)
  eu=euclidean(p);ck(err,'R117_saddle',eu['xstar'],old['rows'][i]['laplace']['xstar']);ck(err,'R117_curvature',eu['curvature'],old['rows'][i]['laplace']['curvature'])
  for o,l in zip(old['rows'][i]['laplace']['values'],eu['values']):ck(err,'R117_quadrature',o['exact'],l['exact'],1e-9);lr.append(dict(context=i,curvature=eu['curvature'],**l))
  meta.update(rank=int(np.sum(eig>1e-10)),p=p.tolist(),amplitudes=v.tolist(),observed_probability=float(p[meta['observed_index']]),action_mean=float(p@A),action_var=float(p@((A-p@A)**2)),common_pinching_TV=tP,common_pinching_TD=float(tP_trace),common_pinching_q0=float(qP[0]),deterministic_subsequence_TV=sep,deterministic_q0_0=float(q0[0]),deterministic_q0_pi2=float(q1[0]),euclidean=eu)
  records.append(meta)
 print('RECORDS',len(records),'SHOTS',len(shots),'max checks',err,flush=True)
 np.savez_compressed(S/'RECORD133.npz',rho=np.array(gram),histories=G,actions=J,action_sum=A)
 np.savez_compressed(S/'NOISE_SHOTS133.npz',counts=np.array(counts),models=np.array(qpred),model_names=np.array(['calibrated','truth','no_noise','full_dephase','limit','kappa_lo','kappa_hi']))
 dump(S/'PATHS133.json',dict(status='PASS_SCOPED',rows=records,checks=err,scope='Actual frozen native instrument probabilities and declared coherent path Gram, no measured native coherent record.'))
 dump(S/'HESSIAN133.json',dict(rows=hess,controls=d0.tolist(),direction=dir0.tolist(),scope='Analytic coherent response wrt declared independent dimensionless time controls, not continuum effective-action Hessian.'))
 dump(S/'NOISE133.json',dict(status='PASS_SCOPED',rows=shots,models=['calibrated','truth','no_noise','full_dephase','limit','kappa_lo','kappa_hi'],scope='New independent simulated marginal shots from exact Gaussian control average, not quantum hardware. Frozen R117 calibration only.'))
 write(S/'PHASE_GRID133.csv',phase);write(S/'EUCLIDEAN133.csv',lr)
 legacy=[dict(h=float(h),effective_action=float(19*h/2*np.log1p(2/h)),mock_observable=float(1+h*np.sin(1/h)*np.exp(-1/h))) for h in np.geomspace(.001,10,41)]
 dump(S/'LEGACY133.json',dict(rows=legacy,scope='Analytic population value for original random increment action S~chi-square19, not native action or measured classical limit. Original visit Hessian prescribed, not independently derived.'))
 files=['CALIBRATION_READBACK133.json','RECORD133.npz','NOISE_SHOTS133.npz','PATHS133.json','HESSIAN133.json','NOISE133.json','PHASE_GRID133.csv','EUCLIDEAN133.csv','LEGACY133.json']
 c=dict(status='PASS_SCOPED_ACTION_REFERENCE',records=len(records),actual_outcomes=4*len(records),coarse_histories=n*len(records),noise_cases=len(shots),new_simulated_shots=len(shots)*R['shot_blocks']*R['shots_per_block'],prior_simulated_shots=old['holdout_shots'],prior_calibration_shots=cal['shots'],phase_grid=len(phase),euclidean_cases=len(lr),hessian_cases=len(hess),checks=err,files={k:sha(S/k) for k in files},seconds=time.monotonic()-st)
 dump(S/'COMPUTATION133.json',c);print('COMPLETE',json.dumps(c),flush=True)
if __name__=='__main__':main()
