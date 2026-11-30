from phase133 import *
from fractions import Fraction as Fr
from scipy.integrate import quad
from collections import Counter,defaultdict
def main():
 st=time.monotonic();c=read(S/'COMPUTATION133.json');err={};ct=Counter()
 assert all(sha(S/k)==h for k,h in c['files'].items())
 for z in R['input_receipts']:
  p=B/z['path'];m=B/z['manifest'];assert sha(p)==z['sha256'] and sha(m)==z['manifest_sha'] and read(m)['files'][p.relative_to(m.parent).as_posix()]==z['sha256'];ct['published_inputs']+=1
 for z in read(S/'SOURCE_CROSSWALK133.json')['items']:assert sha(S/z['file'])==z['span_sha'];ct['source_spans']+=1
 for z in R['raw_receipts']:
  p=B/z['path'];assert sha(p)==z['sha256'] and p.stat().st_size==z['bytes'];ct['raw_receipts']+=1
 a=read(S/'PATHS133.json');rr=a['rows'];raw=np.load(S/'RECORD133.npz');old=np.load(pinned(117,'RECORD117.npz'));cal=read(S/'CALIBRATION_READBACK133.json')['frozen'];k=cal['kappa'];se=cal['SE'][0];hess=read(S/'HESSIAN133.json');nr=read(S/'NOISE133.json')['rows'];ns=np.load(S/'NOISE_SHOTS133.npz');counts=ns['counts'];mods=ns['models'];eu=list(csv.DictReader(open(S/'EUCLIDEAN133.csv')));ph=list(csv.DictReader(open(S/'PHASE_GRID133.csv')));pg=defaultdict(list)
 for z in ph:pg[int(z['context'])].append(z)
 # Direct measurement readout by dense matrix: independent of FFT in production.
 def direct(z):return np.real(np.sum((F@z)*F.conj(),axis=1))
 def expdiag(t):return np.diag(np.exp(1j*(J@np.array(t))))
 def twirl(z,ang):
  U=expdiag(ang);return U@z@U.conj().T
 # Exact equal-action qutrit witness; full dephasing removes a nonzero block coherence.
 P=[[Fr(1,3) if i==j or {i,j}=={0,1} else Fr(0) for j in range(3)] for i in range(3)]
 assert P[0][1]==Fr(1,3) and P[2][0]==0
 E=np.asarray(P,float)-np.eye(3)/3;ck(err,'qutrit_witness',.5*np.abs(np.linalg.eigvalsh(E)).sum(),1/3)
 ct['exact_qutrit_witness']=1
 # Check original action population closed form with a normalized Gaussian integral (one degree then product).
 for z in read(S/'LEGACY133.json')['rows']:
  h=z['h'];a0=quad(lambda x:np.exp(-(.5+1/h)*x*x)/np.sqrt(2*np.pi),-np.inf,np.inf,epsabs=1e-11)[0];ck(err,'legacy_population_integral',-19*h*np.log(a0),z['effective_action'],1e-9);ct['legacy_population_points']+=1
 # Validate stored paths and rebuild Gram with direct Kraus/purification on 6 registered representative contexts.
 d0=np.array(hess['controls']);u=np.array(hess['direction']);I=np.eye(2,dtype=complex);X=np.array([[0,1],[1,0]],complex);Y=np.array([[0,-1j],[1j,0]],complex);Z=np.diag([1.,-1.]);v0,U0=np.linalg.eigh((I+.8*X)/2);sqrtR=(U0*np.sqrt(v0))@U0.conj().T;Ps=(I+Y)/2;Qs=I-Ps
 cidx=0
 for i,z in enumerate(rr):
  rho=raw['rho'][i];ck(err,'old_Gram',rho,old['rho'][i]);p=rho.diagonal().real;ck(err,'probability',p,z['p']);ck(err,'record_PSD_factor',np.asarray(z['amplitudes'])@np.asarray(z['amplitudes']).T,rho);assert z['rank']<=2
  P=rho*(DA==0);D=np.diag(p);pP=direct(P);pD=direct(D);ck(err,'pinched_TV',tv(pP,pD),z['common_pinching_TV']);ck(err,'pinched_TD',.5*np.abs(np.linalg.eigvalsh(P-D)).sum(),z['common_pinching_TD']);assert pP[0]>1/n
  q0=direct(rho);q1=direct(twirl(rho,[np.pi/2]*4));ck(err,'periodic_TV',tv(q0,q1),z['deterministic_subsequence_TV'])
  # Fourier sum by harmonics in global action difference, finite exact spectrum.
  qH=np.empty((17,n),complex)
  for m in range(-8,9):qH[m+8]=np.sum((F@(rho*(DA==m)))*F.conj(),axis=1)
  for row in pg[i]:
   theta=float(row['theta']);q=(np.exp(1j*theta*np.arange(-8,9))@qH).real;ck(err,'phase_grid_q0',q[0],float(row['q0']));ck(err,'phase_grid_TV',tv(q,pD),float(row['TV_dephase']));ct['phase_grid_rows']+=1
  T=twirl(rho,k*d0);J0=np.array(hess['rows'][i]['jacobian']);H=np.array(hess['rows'][i]['hessian'])
  for j in range(4):
   ck(err,'analytic_gradient',direct(1j*k*DEL[:,:,j]*T),J0[j])
   for l in range(4):ck(err,'analytic_Hessian',direct(-k*k*DEL[:,:,j]*DEL[:,:,l]*T),H[j,l])
  ct['Hessian_cases']+=1
  if i%24==0:
   # Explicit uniform phase averages. Diagonal random-phase rotations, no mask in this computation.
   tw=sum(twirl(rho,[2*np.pi*j/17]*4) for j in range(17))/17;ck(err,'uniform_common_twirl',tw,P)
   tw=sum(twirl(rho,np.array(js)*2*np.pi/3) for js in itertools.product(range(3),repeat=4))/81;ck(err,'uniform_independent_twirl',tw,D);ct['uniform_twirl_contexts']+=1
   row=np.array(z['eigenweights']);K=[np.sqrt(row[0,j])*Ps+np.sqrt(row[1,j])*Qs for j in range(3)]
   with gzip.open(B/z['path'],'rt') as ff:theta=json.load(ff)['trace']['events'][32]['root_selection']['law']['phase65']['rotation']
   U=np.diag([np.exp(-.5j*theta),np.exp(.5j*theta)]);amps=[]
   for g in G:
    W=I.copy()
    for j in g:W=K[j]@W
    amps.append(np.r_[ (np.sqrt(.95)*W@U@sqrtR).ravel(),(np.sqrt(.05)*W@Z@U@sqrtR).ravel()])
   amps=np.array(amps);ck(err,'direct_Kraus_Gram',amps@amps.conj().T,rho);ct['direct_Kraus_contexts']+=1
   l0=z['euclidean'];x=l0['xstar'];V=l0['Vstar']
   def v(y):return y*y/2-logsumexp(np.log(p)+y*A)/32
   for t in l0['values']:
    lam=t['lambda_inv_action'];integ=quad(lambda y:math.exp(-lam*(v(y)-V)),-np.inf,np.inf,epsabs=1e-12)[0]*math.sqrt(lam/(2*np.pi));ck(err,'independent_Euclidean_quad',V-math.log(integ)/lam,t['exact'],1e-9);ct['quad_cases']+=1
  # All 6 noisy settings per record: independently construct phase factors using scalar generator differences.
  for j,kind in enumerate(['common','independent']):
   for si,s in enumerate(R['sigma_d']):
    x=nr[cidx];assert (x['context'],x['kind'],x['sigma'])==(i,kind,s)
    vv=[]
    for kp in [k,R['truth_kappa'],k,k,k,k-1.96*se,k+1.96*se]:
     if len(vv)==2:vv.append(direct(twirl(rho,[kp*.85]*4)));continue
     if len(vv)==3:vv.append(pD);continue
     if len(vv)==4:vv.append(pP if j==0 else pD);continue
     dis=(A[:,None]-A[None,:])**2 if j==0 else sum((J[:,t,None]-J[None,:,t])**2 for t in range(4))
     z0=twirl(rho,[kp*.85]*4)*np.exp(-kp**2*s**2*dis/2);vv.append(direct(z0))
    ck(err,'noise_all_predictions',vv,mods[cidx],1e-9)
    y=counts[cidx];assert y.shape==(4,81) and np.all(y.sum(1)==1024)
    regen=np.stack([np.random.default_rng(np.random.SeedSequence([R['new_shot_seed'],i,j,si,b])).multinomial(1024,mods[cidx,1]) for b in range(4)])
    # exact generator normalization was applied before serialization; same stored p must replay.
    assert np.array_equal(y,regen)
    ck(err,'noise_NLL',[-np.sum(xlogy(y.sum(0),np.maximum(q,1e-300)))/y.sum() for q in mods[cidx]],x['NLL'],1e-10)
    ct['noisy_settings']+=1;ct['noisy_shots']+=int(y.sum());cidx+=1
  ct['record_readbacks']+=1
 assert cidx==len(nr)==len(counts)==864
 # Independent Euclidean cumulant derivatives and exact table readback; no fitting.
 for row in eu:
  i=int(row['context']);lam=float(row['lambda_inv_action']);z=rr[i]['euclidean'];p=np.asarray(rr[i]['p']);x=z['xstar'];v=np.exp(np.longdouble(x)*A)*p;v/=v.sum();mu=v@A;d=A-mu;var=v@(d*d);k3=v@(d**3);k4=v@(d**4)-3*var**2
  H=1-var/32;a=-k3/32;b=-k4/32;C=5*a*a/(24*H**3)-b/(8*H**2);ck(err,'Euclidean_coefficient',C,z['coefficient']);ck(err,'Euclidean_derivatives',[H,a,b],[z['curvature'],z['third'],z['fourth']])
  ref=next(q for q in z['values'] if q['lambda_inv_action']==lam);ck(err,'Euclidean_table',[float(row[k]) for k in ['exact','one_loop','two_loop','coefficient']],[ref[k] for k in ['exact','one_loop','two_loop','coefficient']]);ct['Euclidean_rows']+=1
 o=dict(status='PASS_SCOPED_SAME_AGENT_AUDIT',counts=dict(ct),checks=err,inputs={k:sha(S/k) for k in ['REGISTRATION.json','COMPUTATION133.json','PATHS133.json','NOISE133.json','HESSIAN133.json','EUCLIDEAN133.csv']},scope='Independent dense/Hermitian readouts, direct Kraus, exact uniform twirls and qutrit control, quadrature, long-double cumulants and all shot count readbacks. Same agent, no independent hardware or native coherent measurement.',seconds=time.monotonic()-st)
 dump(S/'AUDIT133.json',o);print('AUDIT',json.dumps(o),flush=True)
if __name__=='__main__':main()
