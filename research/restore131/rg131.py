from pathlib import Path
import numpy as np,math,json,csv,hashlib,time
from scipy.sparse.linalg import LinearOperator,eigsh
from scipy.optimize import brentq
from functools import lru_cache
S=Path(__file__).resolve().parent;B=S.parent
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def write(p,r):
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(r[0]),lineterminator='\n');w.writeheader();w.writerows(r)
R=read(S/'REGISTRATION.json');assert sha(S/'THEORY_REGISTERED131.md')==R['contract_sha']
def stage(n,f):
 d=next(B.glob(f'mqft_restore{n}_20*'));p=d/f;assert sha(p)==R['source_hashes'][str(p.relative_to(B))];return read(p)
def sp(L):
 a=2*((np.arange(2**L)[:,None]>>np.arange(L))&1)-1
 return a,(a*np.roll(a,-1,axis=1)).sum(1),a.sum(1)
def dense(L,x,y):
 a,b,m=sp(L);return np.exp(x*(b[:,None]+b[None,:])/2+y*(a@a.T)-(x+y)*L)
def norm(t):return t/np.linalg.eigvalsh(t)[-1]
def pair(t):
 e,v=np.linalg.eigh(t);p=v[:,-1]*np.sign(v[:,-1].sum());assert p.min()>0
 q=p[:,None]*t*p[None,:]/e[-1];assert abs(q.sum()-1)<1e-11;return q
def project(t,L):
 a,b,m=sp(L);F=np.stack([np.ones(t.size),np.broadcast_to((b[:,None]+b[None,:])/2,t.shape).ravel(),(a@a.T).ravel()],1)
 y=np.log(t).ravel();c=np.linalg.lstsq(F,y,rcond=None)[0];r=y-F@c
 q=norm(dense(L,c[1],c[2]));return q,c,r
def tv(a,b):return float(.5*np.abs(a-b).sum())
def oneD():
 rows=[];err=0;fixed=[];comps=0
 for K in R['oneD_K']:
  for H in R['oneD_H']:
   t=np.array([[math.exp(K+H),math.exp(-K)],[math.exp(-K),math.exp(K-H)]]);t=norm(t)
   e,v=np.linalg.eigh(t);r=e[0];m=v[0,1]**2-v[1,1]**2;P=np.outer(v[:,1],v[:,1]);Q=np.eye(2)-P
   for n in R['oneD_stages']:
    b=2**n;z=norm(np.linalg.matrix_power(t,b));q=P+r**b*Q
    err=max(err,float(abs(q-z).max()));k=.25*math.log(z[0,0]*z[1,1]/z[0,1]**2);h=.5*math.log(z[0,0]/z[1,1])
    # The analytic ratio can underflow for tiny K, explicitly retain analytic rather than infer spurious negative eigenvalue.
    if H==0:err=max(err,abs(math.tanh(k)-math.tanh(K)**b))
    rows.append(dict(K0=K,H0=H,step=n,block=b,K=k,H=h,m=m,r=r**b,gap=b*(-math.log(r)),fixed_residual=float(np.linalg.norm(z@z-z)),analytic_fixed_distance=float(r**b)))
   for a,b in [(2,3),(3,2),(2,2)]:
    z=norm(np.linalg.matrix_power(norm(np.linalg.matrix_power(t,a)),b));w=norm(np.linalg.matrix_power(t,a*b));err=max(err,float(abs(z-w).max()));comps+=1
 for H in [-1,-.5,0,.5,1]:
  z=norm(np.array([[math.exp(H),1],[1,math.exp(-H)]]));fixed.append(dict(H=H,m=math.tanh(H),residual=float(np.linalg.norm(z@z-z)),normal_multiplier=0,tangent_multiplier=1))
 assert err<1e-11 and max(z['residual'] for z in fixed)<1e-12
 write(S/'CHAIN_RG131.csv',rows);return dict(rows=len(rows),composition_cases=comps,max_error=err,fixed=fixed,boundary_multiplier=2)
def stripblock():
 rows=[];arr={};err=0
 for L in R['projection_widths']:
  for ki,K in enumerate(R['projection_K']):
   t=norm(dense(L,K,K));e,v=np.linalg.eigh(t);assert e.min()>-1e-12
   p=v[:,-1]*np.sign(v[:,-1].sum());P=np.outer(p,p)
   direct=norm(t@t);p2,c2,r2=project(direct,L)
   f4,c4,r4=project(norm(np.linalg.matrix_power(t,4)),L);f22,c22,_=project(norm(p2@p2),L)
   gap=-math.log(e[-2]);assert gap>0
   key=f'L{L}_k{ki}';arr[key+'_T']=t;arr[key+'_T2']=direct;arr[key+'_project2']=p2;arr[key+'_project4']=f4;arr[key+'_project22']=f22
   for b in R['powers']:
    z=norm(np.linalg.matrix_power(t,b));q,co,res=project(z,L);ev=np.linalg.eigvalsh(z);spect=-math.log(ev[-2]);err=max(err,abs(spect-b*gap),float(np.max(abs(norm(np.linalg.matrix_power(t@t,b//2))-z))))
    # pair-law comparison uses respective PF stationary distributions; not entrywise probability.
    rows.append(dict(L=L,K=K,b=b,gap=spect,gap_ratio=spect/gap,projector_distance=float(np.linalg.norm(z-P)),spectral_pred_distance=float(np.sqrt(np.sum(np.maximum(e[:-1],0)**(2*b)))),log_rms=float(np.sqrt(np.mean(res**2))),log_max=float(abs(res).max()),pair_TV=tv(pair(z),pair(q)),Kx_eff=float(co[1]),Ky_eff=float(co[2]),composition_pair_TV=tv(pair(f4),pair(f22)),composition_coupling_distance=float(np.linalg.norm(c4[1:]-c22[1:]))))
   assert max(r['log_rms'] for r in rows[-3:])>0
 assert err<1e-8;np.savez_compressed(S/'BLOCK_STATES131.npz',**arr);write(S/'STRIP_BLOCK131.csv',rows);return dict(rows=len(rows),max_semigroup_spectral_error=err,max_projection_TV=max(z['pair_TV'] for z in rows),max_composition_TV=max(z['composition_pair_TV'] for z in rows))
@lru_cache(maxsize=8)
def structure(L):
 return sp(L)
def operator(L,x,y):
 a,b,m=structure(L);D=np.exp(.5*x*(b-L));h=np.exp(-2*y);N=len(a)
 def mat(z):
  z=D*np.asarray(z,float)
  for j in range(L):
   v=z.reshape(-1,2,2**j);a0=v[:,0].copy();a1=v[:,1].copy();v[:,0]=a0+h*a1;v[:,1]=h*a0+a1
  return D*z
 def half(sign):
  ex=lambda u:np.r_[u,sign*u[::-1]]/np.sqrt(2)
  pr=lambda v:(v[:N//2]+sign*v[N//2:][::-1])/np.sqrt(2)
  return LinearOperator((N//2,N//2),matvec=lambda u:pr(mat(ex(u))),dtype=float),ex
 return mat,half,a,m
def evalstrip(L,x,y):
 mat,half,a,m=operator(L,x,y);N=len(a);ev=[];vec=[]
 for sign in [1,-1]:
  op,ex=half(sign);e,v=eigsh(op,k=1,which='LA',tol=2e-13,v0=np.linspace(1,2,N//2));ev.append(e[0]);vec.append(ex(v[:,0]))
 l0,lo=ev;v,w=vec;v*=np.sign(v.sum());assert v.min()>0 and l0>lo>0
 residual=max(np.linalg.norm(mat(p)-l*p)/l0 for l,p in zip(ev,vec));assert residual<1e-10
 g=-math.log1p((lo-l0)/l0);amp=float((w@(a[:,0]*v))**2);assert amp>0
 return dict(L=L,Kx=x,Ky=y,spin_gap=g,G=L*g,xi=1/g,row_abs_m=float((v*v)@abs(m/L)),row_chi=float((v*v)@(m*m/L)),spin_overlap=amp,eigen_residual=float(residual),log_lambda=math.log(l0)+(x+y)*L)
def phase():
 st=time.monotonic();rows=[];cross=[];maps=[];rootcalls=0
 for x in R['Kx']:
  for y in R['Ky']:
   for L in R['widths']:rows.append(evalstrip(L,x,y))
  print('GRID',x,len(rows),time.monotonic()-st,flush=True)
  for l,ll in R['pairs']:
   rr={ (z['L'],z['Ky']):z for z in rows if z['Kx']==x}
   v=[]
   for y in R['Ky']:
    a=rr[l,y];b=rr[ll,y];v.append(b['G']-a['G'])
    maps.append(dict(Kx=x,Ky=y,L=l,L2=ll,scaled_gap_diff=b['G']-a['G'],log_xi_ratio=math.log(b['xi']/a['xi']),row_abs_m=b['row_abs_m'],row_chi=b['row_chi']))
   br=[(a,b) for a,b,c,d in zip(R['Ky'][:-1],R['Ky'][1:],v[:-1],v[1:]) if c*d<0]
   known=.5*math.asinh(1/math.sinh(2*x));out=dict(Kx=x,L=l,L2=ll,brackets=br,known_Ky=known,unique=len(br)==1)
   if len(br)==1:
    def delta(y):
     nonlocal rootcalls
     rootcalls+=2
     return evalstrip(ll,x,y)['G']-evalstrip(l,x,y)['G']
    y=brentq(delta,*br[0],xtol=1e-12);res=abs(delta(y));slope=[]
    for h in R['FD']:
     v1=(evalstrip(l,x,y+h)['G']-evalstrip(l,x,y-h)['G'])/(2*h);v2=(evalstrip(ll,x,y+h)['G']-evalstrip(ll,x,y-h)['G'])/(2*h);assert v1*v2>0;slope.append(math.log(abs(v2/v1))/math.log(ll/l));rootcalls+=4
    out.update(Ky=y,absolute_error=abs(y-known),crossing_residual=res,y_t=slope[0],fd_sensitivity=abs(slope[1]-slope[0]),inverse_nu_fine=slope[1])
   cross.append(out)
 write(S/'PHASE_GRID131.csv',rows);write(S/'PHASE_MAP131.csv',maps);dump(S/'CROSSINGS131.json',cross)
 return dict(grid_cases=len(rows),map_cases=len(maps),crossings=len(cross),unique=sum(z['unique'] for z in cross),refinement_eigensolves=rootcalls,max_eigen_residual=max(z['eigen_residual'] for z in rows),max_error=max(z['absolute_error'] for z in cross if z['unique']),max_cross_residual=max(z['crossing_residual'] for z in cross if z['unique']))
def native():
 a=stage(77,'SUMMARY77.json');w=stage(77,'ORIGINAL_RG_AUDIT77.json');b=stage(98,'SUMMARY98.json');c=stage(105,'SUMMARY105.json');d=stage(118,'SUMMARY118.json');e=stage(119,'SUMMARY119.json');f=stage(120,'SUMMARY120.json');g=stage(125,'SUMMARY125.json');h=stage(76,'SUMMARY76.json');s=stage(106,'SUMMARY106.json')
 assert w['wilson_fisher_beta_g_over_g']=='-epsilon**2 + epsilon - 1/2' and c['control']['TV']==.375
 assert all(not z['gate'] for z in f['overall'] if z['horizon']==16 and z['model']!='exact')
 # cpuct comes from actual auxiliary cohort, not a newly crossed coupling grid.
 cp=h['cpuct'];assert [z['c'] for z in cp]==[.7,1.4,2.8]
 out=dict(original_rg=w,native_fitted_fixed=a['fixed_points'],native_collisions=a['collisions'],native_spatial=b['fresh_equal_size_means'],native_spatial_max=b['counts'],native_scalar_collision=c['control'],native_one_wave=dict(states=d['states'],max_chosen_tv=d['max_chosen_tv_fine'],max_bound=d['max_chosen_bound_fine']),native_two_wave=e['overall'],native_free=f['overall'],bounded_wave_scope=g['limits'],cpuct=cp,cpuct_scope=s['scope'],scale=b['scales'])
 dump(S/'NATIVE_RG131.json',out)
 return dict(projection_rows=62400,max_push_projection_TV=b['counts']['max_push_projection_TV'],scalar_collision_TV=c['control']['TV'],long_horizon_fail=sum(not z['gate'] for z in f['overall'] if z['horizon']==16 and z['model']!='exact'))
def main():
 st=time.monotonic();assert all(sha(B/k)==h for k,h in R['source_hashes'].items())
 a=oneD();b=stripblock();c=phase();d=native()
 files=['CHAIN_RG131.csv','STRIP_BLOCK131.csv','BLOCK_STATES131.npz','PHASE_GRID131.csv','PHASE_MAP131.csv','CROSSINGS131.json','NATIVE_RG131.json']
 out=dict(status='PASS_SCOPED_RG_REFERENCE',chain=a,strip=b,phase=c,native=d,files={k:sha(S/k) for k in files},seconds=time.monotonic()-st,scope='Exact longitudinal blocking and finite anisotropic reference; native autonomous physical RG not identified.')
 dump(S/'COMPUTATION131.json',out);print('COMPLETE',json.dumps(out),flush=True)
if __name__=='__main__':main()
