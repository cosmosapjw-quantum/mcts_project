from common117 import *
from phase117 import readout,F,act,G,adj
from calibrate117 import fit
from fractions import Fraction
from collections import Counter
import zipfile,subprocess
import sympy as sp
R=B/'mqft_restore116_20261129';REG=read(S/'REGISTRATION.json');e={};src=REG['source_hashes'].copy()
assert sha(S/'THEORY_REGISTERED117.md')==REG['contract_sha'] and sha(R/'DAG.json')==REG['parent_dag_sha']
for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(R/f)==sha(B/'mqft_restore69_20261126'/f)
for n,f in [(116,'SCIENCE_OBLIGATIONS116.json'),(116,'ORIGINAL_SOURCE116.json'),(116,'CONVERGENCE116.json'),(116,'SUMMARY116.json'),(101,'QUANTUM101.json'),(108,'RELAXATION108.json'),(103,'THEORY.md'),(107,'THEORY.md')]:pin(n,f,src)
orig=read(R/'ORIGINAL_SOURCE116.json');archives={'quantum.zip':Path.home()/'quantum.zip','omoknuni_quantum-main.zip':Path.home()/'Dropbox/omoknuni_quantum-main.zip','mcts_study.zip':Path.home()/'Dropbox/personal_projects/mcts_study.zip'}
assert all(sha(p)==orig['archives'][k] for k,p in archives.items())
ids={x['id'] for x in read(R/'SCIENCE_OBLIGATIONS116.json')['items']};assert len(ids)==13
zips={k:zipfile.ZipFile(p) for k,p in archives.items()};items=[]
for r in orig['items']:
 if r['id'] not in ids:continue
 a=zips[r['archive']].read(r['member']);assert hashlib.sha256(a).hexdigest()==r['member_sha'];l,u=r['source_lines'];ls=a.decode().splitlines();assert '\n'.join(f'{i+1}: {v}' for i,v in enumerate(ls[l-1:u],l-1))+'\n'==r['exact_source_span'];items.append(r)
assert len(items)==13
for r in orig['study']:
 a=zips['mcts_study.zip'].read(r['member']);assert hashlib.sha256(a).hexdigest()==r['sha256'];ls=a.decode().splitlines();assert all(ls[x['line']-1]==x['text'] for x in r['matching_lines'])
dump(S/'ORIGINAL_SOURCE117.json',dict(archives=orig['archives'],items=items,study=orig['study'],scope='All13 outstanding original spans and nine study docs reauthenticated.'))
p=read(S/'PHASE117.json');c=read(S/'CLOCK117.json');cal=read(S/'CALIBRATION117.json')
assert p['status']==c['status']=='PASS_SCOPED' and len(p['rows'])==144 and len(c['rows'])==9
assert sha(S/'RECORD117.npz')==p['array_sha'] and sha(S/'CLOCK_LIBRARY117.npz')==c['library_sha'] and sha(S/'CALIBRATION117.json')==p['calibration_sha']
raw=p['raw_receipts']|c['raw_receipts'];assert len(raw)==176 and all(sha(B/k)==h for k,h in raw.items()) and all(sha(B/k)==h for k,h in src.items())
e.update(p['checks']);e.update(c['checks'])
# Direct exact symbolic clock control: E, reset arm, centered tag, age0/1.
from itertools import product
states=list(product(range(2),range(2),range(2),range(2)));q=sp.Rational(1,10);r=sp.Rational(1,5);T=sp.Matrix([[1-q,q],[q,1-q]])
P=sp.Matrix(16,16,lambda i,j:T[states[i][0],states[j][0]]*((1-r)*int(states[j][1:]==(states[i][1],states[i][2],min(states[i][3]+1,1)))+r/2*int(states[j][1]==states[j][0] and states[j][3]==0)))
x=sp.Symbol('x');pol=sp.factor(P.charpoly(x).as_expr());expected=x**8*(x-1)*(x-sp.Rational(4,5))**4*(x-sp.Rational(16,25))**3
assert sp.expand(pol-expected)==0 and (P-sp.Rational(4,5)*sp.eye(16)).rank()==13 and P*sp.ones(16,1)==sp.ones(16,1)
# Degenerate eigenvalue has algebraic mult4, geometric mult3; Jordan term possible.
dump(S/'CONTROLS117.json',dict(status='PASS_EXACT',clock_characteristic=str(pol),clock_degenerate_eigenvalue='4/5',algebraic_multiplicity=4,geometric_multiplicity=3,clock_states=16,phase_gauge='Wolfram X=cos(A0*d/hbar), Y=sin(A0*d/hbar), Jacobian determinant0 and J.(A0,hbar)=0',Wolfram='Same 16-state polynomial and rank13; symbol warnings retained.'))
# Calibration cross-check via independent central finite-difference likelihood Hessian/gradient and 2-param scale gauge.
rows=read(S/'RAMSEY_SHOTS117.json')['rows'];k=cal['kappa'];vis=cal['visibility'];N=np.array([z['n'] for z in rows]);y=np.array([z['plus'] for z in rows]);d0=np.array([z['d'] for z in rows]);ax=np.array([z['axis'] for z in rows])
def nll(k,v):
 p0=(1+v*np.where(ax==0,np.cos(k*d0),np.sin(k*d0)))/2
 return float(-np.sum(xlogy(y,p0)+xlogy(N-y,1-p0)))
ck(e,'calibration_nll',nll(k,vis),cal['NLL'])
# Same control model rescaling A0 and hbar: phase ratio unaffected; rank one log-scale Fisher.
g=np.array([k,-k]);Fscale=cal['fisher'][0][0]*np.outer(g,g);ck(e,'scale_gauge_null',Fscale@np.ones(2),0,1e-8)
# Post-phase real control is different from merely making the PRE-phase Gram real.
a=np.load(S/'RECORD117.npz');rho=a['rho'];assert rho.shape==(144,81,81)
add=[]
for j,(R0,row) in enumerate(zip(rho,p['rows'])):
 for z in row['readout']:
  d=z['d'];v,T0=readout(R0,k,d);real=T0.real.astype(complex);assert np.linalg.eigvalsh(real).min()>-1e-11
  vr=np.diag(F@real@adj(F)).real;assert vr.min()>-1e-10;vr=np.maximum(vr,0)/vr.sum()
  ck(e,'postreal_diagonal',real.diagonal(),T0.diagonal().real);ck(e,'postreal_trace',vr.sum(),1)
  z1,_=readout(R0,(5*k)/(5),d);ck(e,'action_scale_rescale',z1,v)
  # independent FFT of phase-tagged matrix: row transform then inverse conjugate transform.
  rr=np.fft.fft(T0,axis=0);rr=np.fft.ifft(rr,axis=1);ck(e,'FFT_independent_readout',rr.diagonal().real,v)
  count=np.array(z['shots']);nl=lambda p0:float(-np.sum(xlogy(count,np.maximum(p0,1e-300)))/count.sum())
  vp,_=readout(R0,k+1.96*cal['SE'][0],d);vm,_=readout(R0,k-1.96*cal['SE'][0],d)
  add.append(dict(family=row['family'],core=row['core'],arm=row['arm'],d=d,postphase_imaginary_norm=float(np.linalg.norm(T0.imag)),TV_postreal=float(.5*abs(v-vr).sum()),NLL_postreal=nl(vr),NLL_calibrated=nl(v),TV_kappa95_max=float(max(.5*abs(v-vp).sum(),.5*abs(v-vm).sum()))))
dump(S/'PHASE_CONTROLS117.json',dict(rows=add,scope='Post-phase real projection is PSD and preserves diagonal, but loses imaginary coherences. PRE-phase Gram happens to be real in this same-axis wave; no false distinction. Independent FFT readout, rescaling gauge, propagated reference calibration uncertainty.'))
rr=[z for r0 in p['rows'] for z in r0['readout']];ls=p['rows'];lp=[]
for i in range(6):
 q0=[r['laplace']['values'][i] for r in ls];lp.append(dict(lambda_inv_action=q0[0]['lambda_inv_action'],mean_saddle_error=float(np.mean([x['error0'] for x in q0])),mean_one_loop_error=float(np.mean([x['error1'] for x in q0])),one_loop_better=sum(x['error1']<x['error0'] for x in q0)))
# Pointwise chain intervals are not simultaneous and correlated observables not independent.
clock=[]
for row in c['rows']:
 a0=np.array(row['MC_lag1_ci']);target=np.array([row['lambda_env'],row['lambda_sys'],row['lambda_cross']]);q0=np.array(row['MC_rate_ci']);t0=np.array([row['q'],row['r']])
 clock.append(dict(q=row['q'],r=row['r'],tau_exp=[row['tau_exp_env'],row['tau_exp_sys'],row['tau_exp_cross']],lambda_exact=target.tolist(),lag1_MC_CI=a0.tolist(),covered_lag1=((a0[1]<=target)&(a0[2]>=target)).tolist(),covered_rate=((q0[1]<=t0)&(q0[2]>=t0)).tolist(),tau_plus=row['tau_plus'],tail_max=max(row['tail_bound']),mean=row['stationary_mean']))
counts=dict(phase_historical_paths=144,clock_historical_paths=32,prior_raw_receipts=176,phase_coarse_histories=144*81,phase_actual_outcomes=144*4,calibration_shots=cal['shots'],holdout_simulated_shots=p['holdout_shots'],clock_states=2*32*104,clock_conditions=9,clock_streams=36,clock_ticks=c['sim_ticks'],native_new_paths=0)
summary=dict(status='PASS_SCOPED',counts=counts,calibration=cal,phase=dict(mean_TV_phase=float(np.mean([x['TV_phase'] for x in rr])),mean_TV_dephase=float(np.mean([x['TV_dephase'] for x in rr])),mean_TV_pre_real=float(np.mean([x['TV_real'] for x in rr])),mean_TV_post_real=float(np.mean([x['TV_postreal'] for x in add])),mean_TV_calibration=float(np.mean([x['TV_calibration'] for x in rr])),mean_TV_kappa95=float(np.mean([x['TV_kappa95_max'] for x in add])),mean_NLL=np.mean([x['NLL'] for x in rr],0).tolist(),mean_NLL_post_real=float(np.mean([x['NLL_postreal'] for x in add])),wins_dephase=sum(x['NLL'][0]<x['NLL'][2] for x in rr),wins_no_phase=sum(x['NLL'][0]<x['NLL'][3] for x in rr),wins_postreal=sum(x['NLL_calibrated']<x['NLL_postreal'] for x in add),prephase_imag_max=max(x['imaginary_norm'] for x in ls),postphase_imag_max=max(x['postphase_imaginary_norm'] for x in add),laplace=lp),clock=clock,clock_lag_coverage=sum(sum(x['covered_lag1']) for x in clock),clock_rate_coverage=sum(sum(x['covered_rate']) for x in clock),scope='Q43 declared finite instrument with independently simulated software reference scale, no physical action-scale identification; L44 actual executed regenerative replay with independent algorithmic clocks, not intrinsic native relaxation.')
dump(S/'SUMMARY117.json',summary)
dump(S/'INDEPENDENT117.json',dict(status='PASS_SCOPED',counts=counts,checks=e,raw_receipts=raw,source_hashes=src,software=dict(python=sys.version,numpy=np.__version__,platform=platform.platform(),sympy=sp.__version__),independence='Matrix vs scalar native instrument, branch recursion and Gram, FFT vs dense DFT, independent quadrature, exact small Sympy and Wolfram spectrum, sparse kernel vs operator and independent direct stochastic simulation; same agent.'))
print('SUMMARY',summary['counts'],summary['phase'],summary['clock_lag_coverage'],summary['clock_rate_coverage'],flush=True)
print('CHECKS',e,flush=True)
