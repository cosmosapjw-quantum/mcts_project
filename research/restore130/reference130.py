from pathlib import Path
import numpy as np, json, math, hashlib, time, csv
from scipy.sparse.linalg import LinearOperator,eigsh,cg
from scipy.stats import t as student
S=Path(__file__).resolve().parent;B=S.parent;O=B/'mqft_restore129_20261130';U=B/'mqft_restore115_20261129'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for c in iter(lambda:f.read(8<<20),b''):h.update(c)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def write(p,r):
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(r[0]),lineterminator='\n');w.writeheader();w.writerows(r)
R=read(S/'REGISTRATION.json');assert sha(S/'THEORY_REGISTERED130.md')==R['contract_sha']
def pin(p):
 assert sha(p)==R['source_hashes'][str(p.relative_to(B))];return p
def spin(L):
 n=2**L;s=2*((np.arange(n)[:,None]>>np.arange(L))&1)-1;return s
def operator(L,K,H=0.):
 s=spin(L);h=(s*np.roll(s,-1,axis=1)).sum(1);m=s.sum(1);D=np.exp(.5*(K*(h-L)+H*m));a=np.exp(-2*K);N=len(s)
 def V(x,der=False):
  x=np.array(x,float,copy=True);d=np.zeros_like(x)
  for j in range(L):
   b=x.reshape(-1,2,2**j);b0=b[:,0].copy();b1=b[:,1].copy()
   if der:
    dd=d.reshape(-1,2,2**j);d0=dd[:,0].copy();d1=dd[:,1].copy()
    dd[:,0]=d0+a*d1-2*a*b1;dd[:,1]=a*d0+d1-2*a*b0
   b[:,0]=b0+a*b1;b[:,1]=a*b0+b1
  return (x,d) if der else x
 def mat(x):return D*V(D*x)
 def DK(x):
  u=D*x;v,dv=V(u,True);return .5*(h-L)*D*v+D*dv+D*V(.5*(h-L)*u)
 return mat,DK,m,s
def parity(mat,N,sign):
 def expand(x):return np.r_[x,sign*x[::-1]]/np.sqrt(2.)
 def project(x):return (x[:N//2]+sign*x[N//2:][::-1])/np.sqrt(2.)
 return LinearOperator((N//2,N//2),matvec=lambda x:project(mat(expand(x))),dtype=np.float64),expand,project
def solve(L,K,H=0.,full=False):
 mat,dk,m,s=operator(L,K,H);N=len(s)
 if H:
  op=LinearOperator((N,N),matvec=mat,dtype=np.float64)
  ev,v=eigsh(op,k=1,which='LA',tol=1e-12,v0=np.ones(N));return math.log(ev[0])+2*K*L
 even,ex,pr=parity(mat,N,1);odd,ox,op=parity(mat,N,-1)
 ev,ve=eigsh(even,k=2,which='LA',tol=1e-12,v0=np.linspace(1,2,N//2)) if N//2>2 else np.linalg.eigh(np.column_stack([even@np.eye(N//2)[:,j] for j in range(N//2)]))
 eo,vo=eigsh(odd,k=1,which='LA',tol=1e-12,v0=np.linspace(1,2,N//2)) if N//2>1 else (np.array([odd@np.ones(1)]).ravel(),np.ones((1,1)))
 idx=np.argsort(ev);l0,l2=ev[idx[-1]],ev[idx[-2]];lo=eo[-1];psi=ex(ve[:,idx[-1]]);psi*=np.sign(psi.sum());vodd=ox(vo[:,-1]);ve2=ex(ve[:,idx[-2]])
 assert min(l0,l2,lo)>0 and max(l2,lo)<l0 and psi.min()>0
 resid=max(np.linalg.norm(mat(v)-l*v)/l0 for v,l in [(psi,l0),(ve2,l2),(vodd,lo)])
 assert resid<1e-10
 loglam=math.log(l0)+2*K*L;db=float(psi@dk(psi)/l0+2*L);ent=(loglam-K*db)/L
 b=.5*(m*mat(psi)+mat(m*psi));assert np.linalg.norm(b+ b[::-1])<1e-9*np.linalg.norm(b)
 br=op(b);A=LinearOperator(odd.shape,matvec=lambda x:l0*x-odd@x,dtype=float)
 y,info=cg(A,br,rtol=1e-11,atol=0,maxiter=3000);assert info==0
 res=np.linalg.norm(A@y-br)/np.linalg.norm(br);assert res<1e-9
 dd=.25*(m*m*mat(psi)+2*m*mat(m*psi)+mat(m*m*psi))
 chi=float((psi@dd+2*br@y)/(l0*L))
 g=float(math.log(l0/max(lo,l2)));gs=float(math.log(l0/lo));am=float((vodd@(s[:,0]*psi))**2)
 sch=np.linalg.svd(psi.reshape(2**(L//2),-1),compute_uv=False)**2
 sent=float(-np.sum(sch[sch>0]*np.log(sch[sch>0])))
 assert abs(sch.sum()-1)<1e-10 and 0<=ent<=math.log(2)+1e-10 and chi>=0 and am>0
 r=dict(L=L,K=K,log_lambda=loglam,mean_bond_per_row=db,entropy_rate_per_site=ent,action_rate_per_site=ent,transfer_gap=g,spin_gap=gs,xi=1/gs,spin_overlap=am,chi=chi,coherent_row_entropy=sent,eigen_residual=float(resid),response_residual=float(res),gap_sector='odd' if lo>=l2 else 'even',lambda_even_ratio=float(l2/l0),lambda_odd_ratio=float(lo/l0))
 return (r,psi,mat) if full else r
def acf(x,W):
 z=x-x.mean();n=len(z);f=np.fft.rfft(z,2*n);cov=np.fft.irfft(f*f.conj(),2*n)[:W+1]/np.arange(n,n-W-1,-1);return cov/cov[0]
def stat(v):
 v=np.array(v,float);se=float(v.std(ddof=1)/math.sqrt(len(v)));m=float(v.mean());t=float(student.ppf(.975,len(v)-1))
 return dict(mean=m,se=se,lo=m-t*se,hi=m+t*se,chains=v.tolist())
def dynamic():
 jobs=R['dynamic_jobs'];raw=np.fromfile(S/'DYNAMIC_RAW130.bin',dtype=np.int32).reshape(len(jobs),8192,2)
 np.savez_compressed(S/'DYNAMIC_SERIES130.npz',raw=raw)
 groups=[];res=[]
 for j,z in zip(jobs,raw):
  L=j['L'];n=L*L;assert np.max(abs(z[:,0]))<=n and np.max(abs(z[:,1]))<=2*n and np.all((z[:,0]+n)%2==0) and np.all(z[:,1]%4==0)
  m=z[:,0]/n;b=z[:,1]/n
  for name,v in [('bond',b),('m2',m*m)]:
   r=acf(v,64);assert np.isfinite(r).all()
   res.append(dict(id=j['id'],L=L,K=j['K'],chain=j['chain'],observable=name,mean=float(v.mean()),split=float(v[:4096].mean()-v[4096:].mean()),tau32=float(.5+r[1:33].sum()),tau64=float(.5+r[1:65].sum()),rho1=float(r[1]),acf=r.tolist()))
 for L,K in sorted({(j['L'],j['K']) for j in jobs}):
  for o in ['bond','m2']:
   rr=[r for r in res if (r['L'],r['K'],r['observable'])==(L,K,o)];assert len(rr)==6
   g=dict(L=L,K=K,observable=o,metrics={k:stat([r[k] for r in rr]) for k in ['mean','split','tau32','tau64','rho1']},acf=np.mean([r['acf'] for r in rr],0).tolist());groups.append(g)
 fits=[]
 for o in ['bond','m2']:
  for w in [32,64]:
   rr=[g for g in groups if g['K']==R['KC'] and g['observable']==o];L=np.array([g['L'] for g in rr]);y=np.array([g['metrics'][f'tau{w}']['mean'] for g in rr]);tr=L<=32;te=~tr
   if min(y)<=0:fits.append(dict(observable=o,window=w,status='NONPOSITIVE_TAU_NO_FIT'));continue
   X=np.stack([np.ones(len(L)),np.log(L)],1);cp=np.linalg.lstsq(X[tr],np.log(y[tr]),rcond=None)[0];cl=np.linalg.lstsq(X[tr],y[tr],rcond=None)[0]
   yp=np.exp(X@cp);yl=X@cl
   fits.append(dict(observable=o,window=w,status='DESCRIPTIVE_ONLY',power_exponent=float(cp[1]),power_prediction=yp[te].tolist(),log_prediction=yl[te].tolist(),observed=y[te].tolist(),L=L[te].tolist(),power_RMSE=float(np.sqrt(np.mean((yp[te]-y[te])**2))),log_RMSE=float(np.sqrt(np.mean((yl[te]-y[te])**2)))))
 dump(S/'DYNAMIC130.json',dict(status='PASS_SCOPED_FINITE_CLOCK',groups=groups,fits=fits,chains=res,counts=dict(chains=len(jobs),groups=len(groups)//2,recorded_sweeps=len(jobs)*8192,burn_sweeps=len(jobs)*1024),raw_sha=sha(S/'DYNAMIC_RAW130.bin'),series_sha=sha(S/'DYNAMIC_SERIES130.npz'),scope='SW algorithmic sweep, energy and squared magnetization; fixed-window truncated autocorrelation times, not asymptotic z or physical time.'))
 return groups
def main():
 st=time.monotonic();assert all(sha(B/k)==h for k,h in R['source_hashes'].items())
 rows=[];states={}
 for L in R['transfer_widths']:
  for K in R['transfer_K']:
   r,psi,_=solve(L,K,full=True);rows.append(r);states[f'L{L}_K{K:.12g}']=psi;print('TRANSFER',L,K,r['transfer_gap'],r['chi'],flush=True)
 np.savez_compressed(S/'TRANSFER_STATES130.npz',**states);write(S/'TRANSFER130.csv',rows)
 # exact R115 static reference extraction, independent recomputation of all Kc observables.
 p=read(pin(U/'MC_PLAN115.json'));a=np.load(pin(U/'MC_BLOCKS115.npz'))['blocks'];s=read(pin(U/'SCALING115.json'));summ=read(pin(U/'SUMMARY115.json'));mc=read(pin(U/'MC_STATS115.json'))
 ref=[];checks=[]
 for r in mc['rows']:
  if r['role']!='uniform' or r.get('x')!=0:continue
  g=p['groups'][r['group']];v=a[r['group']].mean((0,1));n=g['n'];m2=v[2];m4=v[3];b=v[4]
  vals=dict(abs_m=v[1],chi=n*m2,dlog_m2_dK=n*(v[7]-m2*b)/m2,dU_dK=-n*((v[8]-m4*b)/(3*m2*m2)-2*m4*(v[7]-m2*b)/(3*m2**3)),binder=1-m4/(3*m2*m2),capacity=g['K']**2*n*(v[5]-b*b),xiL=math.sqrt(m2/(.5*(v[13]+v[14]))-1)/(2*g['L']*math.sin(math.pi/g['L'])))
  checks+=[abs(vals[k]-r['obs'][k]) for k in vals];ref.append(dict(L=r['L'],group=r['group'],obs=vals,ci={k:r['ci'][k] for k in vals}))
 assert len(ref)==8 and max(checks)<1e-9
 fits=s['fits'];assert len(fits)==8
 # independently refit exact same design on TRAIN sizes only, verify stored result; holdout never included.
 for z in fits:
  L=np.array([x['L'] for x in ref if x['L']<=48],float);Y=np.array([x['obs'][z['field']] for x in ref if x['L']<=48])
  X=np.stack([np.ones(len(L)),np.log(L)]+([1/L] if z['correction'] else []),1);coef=np.linalg.lstsq(X,np.log(Y),rcond=None)[0];sg=-1 if z['field']=='abs_m' else 1;assert abs(sg*coef[1]-z['estimate'])<1e-10
  for q in z['heldout']:
   l=q['L'];assert l>48;pred=math.exp(np.array([1.,math.log(l)]+([1/l] if z['correction'] else []))@coef);assert abs(pred-q['predicted'])<1e-7
 # independently reconstruct collapse heldout errors, including second competitor.
 comp=[]
 for z in s['collapse']:
  v=z['heldout'];rmse=lambda k:math.sqrt(np.mean([(q['scaled_'+k]-q['scaled_observed'])**2 for q in v]))
  assert abs(rmse('critical')-z['RMSE_scaled']['critical'])<1e-12 and abs(rmse('smooth')-z['RMSE_scaled']['smooth'])<1e-12
  alt=next(q for q in summ['alternative_fixed_width'] if q['field']==z['field'])
  alt_rmse=float(np.sqrt(np.mean([(v[i]['scaled_observed']-alt['prediction'][i])**2 for i in range(len(v))])))
  # Stored alternative prediction may be scaled or raw: inspect and verify exact documented values.
  if abs(alt_rmse-alt['RMSE_scaled'])>1e-9:
   alt_rmse=float(np.sqrt(np.mean([(v[i]['scaled_observed']-alt['prediction'][i]/v[i]['L']**z['power'])**2 for i in range(len(v))])))
  assert abs(alt_rmse-alt['RMSE_scaled'])<1e-8
  comp.append(dict(field=z['field'],critical=rmse('critical'),smooth=rmse('smooth'),spline=alt_rmse,points=len(v),wins=bool(rmse('critical')<min(rmse('smooth'),alt_rmse))))
 cgrid=read(pin(U/'COMMON_GRID115.json'))
 dump(S/'REFERENCE130.json',dict(status='PASS_SCOPED',critical_rows=ref,static_fits=fits,collapse=s['collapse'],competition=comp,common_grid=cgrid['rows'],crossings=cgrid['crossings'],crossing_bootstrap=summ['common_grid']['bootstrap'],peaks=cgrid['peaks'],field_secants=s['field_secants'],native_field_groups=read(pin(U/'NATIVE_FIELD115.json'))['groups'],static_array_max_error=max(checks),scope='R115 frozen reference data, no new static fit to heldout or native universality claim.'))
 groups=dynamic()
 out=dict(status='PASS_SCOPED_REFERENCE_COMPLEMENT',transfer_cases=len(rows),static_fits=len(fits),reference_holdout_comparisons=len(comp),reference_holdout_wins=sum(x['wins'] for x in comp),dynamic_groups=len(groups)//2,dynamic_chains=66,checks=dict(static_max=max(checks),eigen_residual=max(x['eigen_residual'] for x in rows),response_residual=max(x['response_residual'] for x in rows)),files={k:sha(S/k) for k in ['REFERENCE130.json','TRANSFER130.csv','TRANSFER_STATES130.npz','DYNAMIC130.json','DYNAMIC_SERIES130.npz','DYNAMIC_RAW130.bin']},seconds=time.monotonic()-st)
 dump(S/'COMPUTATION130.json',out);print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
