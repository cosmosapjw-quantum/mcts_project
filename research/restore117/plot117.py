from common117 import *
from phase117 import readout,F,act,adj
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import subprocess
S0=read(S/'SUMMARY117.json');P=read(S/'PHASE117.json');C=read(S/'CLOCK117.json');A=read(S/'PHASE_CONTROLS117.json');D=read(S/'RAMSEY_SHOTS117.json');cal=S0['calibration'];figs=[]
def save(f,n,ids,scope):
 f.tight_layout();p=S/'plots'/n;f.savefig(str(p)+'.png',dpi=150);f.savefig(str(p)+'.pdf');plt.close(f)
 a=Path(str(p)+'.png');b=Path(str(p)+'.pdf')
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True);figs.append(dict(figure=n,ids=ids,png_sha=sha(a),pdf_sha=sha(b),scope=scope))
f,ax=plt.subplots(2,2,figsize=(12,8));f.suptitle('Q43 | Declared coherent record and independent software Ramsey calibration')
a=ax[0,0];t=np.linspace(0,1.6,200);k=cal['kappa'];v=cal['visibility']
for axis,fun,lab in [(0,np.cos,'X'),(1,np.sin,'Y')]:
 q=[r for r in D['rows'] if r['axis']==axis];a.scatter([r['d'] for r in q],[2*r['plus']/r['n']-1 for r in q],s=14,alpha=.7,label=lab+' calibration shots');a.plot(t,v*fun(k*t),label=lab+' fitted')
a.set(xlabel='Independent control d',ylabel='Quadrature mean',title='Software-only reference, 98,304 shots');a.legend(fontsize=7,ncol=2)
a=ax[0,1];rr=[r for r in P['rows'] for r in r['readout']];q=[r['NLL'] for r in rr];z=S0['phase'];a.bar(range(5),[z['mean_NLL'][0],z['mean_NLL'][1],z['mean_NLL'][2],z['mean_NLL'][3],z['mean_NLL_post_real']]);a.set(xticks=range(5),xticklabels=['Calibrated','Simulator','Dephased','No phase','Post-real'],ylabel='Mean NLL / shot (nat)',title='432 heldout software readouts');a.tick_params(axis='x',rotation=18)
a=ax[1,0];q=A['rows']
for g in range(3):
 r=[x for x in q if x['family']==g];a.scatter([x['postphase_imaginary_norm'] for x in r],[x['TV_postreal'] for x in r],s=8,alpha=.55,label=['g0','g3','Rapfi'][g])
a.set(xlabel='Frobenius norm Im R after phase',ylabel='TV after real projection',title='Same diagonal, phase-sensitive DFT');a.legend(fontsize=8)
a=ax[1,1];j=max(range(len(P['rows'])),key=lambda i:P['rows'][i]['readout'][2]['TV_phase']);R=np.load(S/'RECORD117.npz')['rho'][j];d=1.5;z,T=readout(R,k,d);p0=readout(R,k,0)[0];real=np.diag(F@T.real@adj(F)).real
a.plot(z,label='Complex tagged');a.plot(real,':',label='Post-phase real');a.plot(p0,'--',label='No phase');a.axhline(1/81,c='gray',ls=':',label='Dephased');a.set(xlabel='Fourier outcome',ylabel='Probability',title='Actual frozen instrument example');a.legend(fontsize=7)
save(f,'Q43_coherent_record_ramsey_calibration',['Q43','Q35','Q45'],'Declared finite coarse-history instrument and simulated Ramsey reference calibration, no physical hbar or native coherent readout.')
f,ax=plt.subplots(1,2,figsize=(11,4.6));f.suptitle('Q43 | Explicit auxiliary Euclidean measure and controlled Laplace approximation')
a=ax[0];q=S0['phase']['laplace'];x=[r['lambda_inv_action'] for r in q];a.loglog(x,[r['mean_saddle_error'] for r in q],'o-',label='Saddle only');a.loglog(x,[r['mean_one_loop_error'] for r in q],'s-',label='One-loop');a.set(xlabel='Auxiliary inverse action λ',ylabel='Mean absolute effective-action error',title='144 actual-instrument-derived potentials');a.legend()
a=ax[1];r=P['rows'][j];p=np.load(S/'RECORD117.npz')['rho'][j].diagonal().real;xx=np.linspace(-1.3,1.3,250);w=np.array([logsumexp(np.log(p)+t*act) for t in xx]);V=xx**2/2-w/32;a.plot(xx,V,label='V(x)');x0=r['laplace']['xstar'];v0=r['laplace']['values'][0]['saddle'];a.plot(xx,v0+.5*r['laplace']['curvature']*(xx-x0)**2,':',label='Local quadratic');a.scatter([x0],[v0],s=40);a.set(xlabel='Auxiliary integration coordinate',ylabel='V(x)',title='Defined positive-curvature reference');a.legend()
save(f,'Q43_auxiliary_effective_action_one_loop',['Q43','Q32'],'Explicit auxiliary scalar Euclidean integral, controlled Laplace correction and small-action limit, not a native continuum path integral or quantum-loop certification.')
f,ax=plt.subplots(2,2,figsize=(12,8));f.suptitle('L44 | Separate system/environment clocks in an executed regenerative replay')
a=ax[0,0]
for q in [.02,.1,.25]:
 z=[r for r in C['rows'] if r['q']==q];a.plot([r['r'] for r in z],[r['tau_exp_sys']/r['tau_exp_env'] for r in z],'o-',label=f'q={q:g}')
a.axhline(1,ls=':',c='gray');a.set(xlabel='Independent reset probability r',ylabel='τ_system / τ_environment',yscale='log',title='Exact exponential eigenmode times');a.legend()
a=ax[0,1];q=next(r for r in C['rows'] if r['q']==.02 and r['r']==.2);z=np.array(q['acf']);mc=np.array(q['MC_acf_ci']);x=np.arange(100)
for i,l in enumerate(['Environment','Path tag','Joint tag']):
 a.plot(x,z[:100,i],label=l+' exact');a.plot(x,mc[0,:100,i],':',alpha=.8,label=l+' MC')
a.set(xlabel='Controller lag (ticks)',ylabel='Normalized autocorrelation',title='q=.02, r=.2: independently measured modes');a.legend(fontsize=7,ncol=2)
a=ax[1,0];q=next(r for r in C['rows'] if r['q']==.25 and r['r']==.05);z=np.array(q['acf']);mc=np.array(q['MC_acf_ci'])
for i,l in [(3,'Source fraction'),(4,'Occupied fraction'),(5,'Mean mark')]:
 a.plot(x,z[:100,i],label=l+' exact');a.plot(x,mc[0,:100,i],':',alpha=.8,label=l+' MC')
a.set(xlabel='Controller lag (ticks)',ylabel='Normalized autocorrelation',title='Actual native prefix observables, q=.25 r=.05');a.legend(fontsize=7,ncol=2)
a=ax[1,1];q=[r for r in C['rows'] if r['q']==.02];x=np.arange(3);w=.16
for i,l in [(0,'Environment'),(1,'Path tag'),(3,'Source fraction'),(4,'Occupied fraction'),(5,'Mean mark')]:a.bar(x+(i if i<2 else i-1)*w-2*w,[r['tau_plus'][i] for r in q],w,label=l)
a.set(xticks=x,xticklabels=[str(r['r']) for r in q],xlabel='Reset r',ylabel='One-sided integrated τ+',title='Observable-dependent correlation times');a.legend(fontsize=7,ncol=2)
save(f,'L44_independent_regenerative_clock_relaxation',['L44','L39','L40','L43'],'Executed finite regenerative replay with independently controlled environment and reset clocks, actual native prefix observables. Not intrinsic native physical tau.')
f,ax=plt.subplots(1,2,figsize=(11,4.7));f.suptitle('L44 | Distinct spectral scales, geometry sensitivity and degenerate modes')
a=ax[0];q=next(r for r in C['rows'] if r['q']==.1 and r['r']==.2);z=np.array(q['acf']);x=np.arange(32)
for i,l in enumerate(['Environment','Path tag','Joint tag']):a.plot(x,z[:32,i],'o-',ms=3,label=l)
a.set(xlabel='Lag (ticks)',ylabel='ACF',title='Coincident eigenvalues λ_env=λ_sys=.8');a.legend(fontsize=8)
a=ax[1];q=[r for r in C['heldout'] if r['q']==.02];x=np.arange(3)
for i,l in [(3,'Source fraction'),(4,'Occupied fraction'),(5,'Mean mark')]:
 for j,label in enumerate(['development','heldout']):
  r=[z for z in q if z['subset']==label];a.plot(x,[z['tau_plus'][i] for z in r],marker='o',ls='-' if j==0 else ':',label=l+' '+label)
a.set(xticks=x,xticklabels=['.05','.2','.4'],xlabel='Reset r (q=.02)',ylabel='One-sided integrated τ+',title='Disjoint core libraries: same clocks, different observable times');a.legend(fontsize=7)
save(f,'L44_relaxation_spectrum_geometry_controls',['L44','L37','L43'],'Exact spectral recurrence and degenerate-mode control; disjoint native geometry library sensitivity. No claim of universal Markov closure.')
dump(S/'PLOT_MANIFEST117.json',dict(figures=figs,animations=[],sources={f:sha(S/f) for f in ['SUMMARY117.json','INDEPENDENT117.json','PHASE117.json','CLOCK117.json','PHASE_CONTROLS117.json','CALIBRATION117.json','CONTROLS117.json','ORIGINAL_SOURCE117.json','RECORD117.npz','CLOCK_LIBRARY117.npz']},scope='Four distinct scientific PNG/PDF pairs. Q43 remains partial; L44 scoped declared algorithmic report.'))
print('PLOTS',len(figs),flush=True)
