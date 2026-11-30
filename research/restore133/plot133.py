from pathlib import Path
import json,csv,math,hashlib,subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Rectangle
from matplotlib.cm import ScalarMappable
from PIL import Image
S=Path(__file__).resolve().parent;B=S.parent
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
c=read(S/'COMPUTATION133.json');a=read(S/'AUDIT133.json');s=read(S/'SUPPLEMENT133.json');r=read(S/'PATHS133.json')['rows'];cal=read(S/'CALIBRATION_READBACK133.json')['frozen'];raw=np.load(S/'RECORD133.npz');g=raw['actions'];A=raw['action_sum'];n=read(S/'NOISE133.json')['rows'];H=read(S/'HESSIAN133.json');phase=list(csv.DictReader(open(S/'PHASE_GRID133.csv')));reg=read(S/'REGISTRATION.json');assert all(sha(S/k)==v for k,v in c['files'].items())
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.titlesize':11});figs=[]
def save(fig,name):
 p=S/'plots'/f'{name}.png';q=p.with_suffix('.pdf');fig.savefig(p,dpi=170,bbox_inches='tight');fig.savefig(q,bbox_inches='tight');plt.close(fig)
 with Image.open(p) as im:im.verify()
 subprocess.run(['pdfinfo',str(q)],check=True,stdout=subprocess.DEVNULL)
 figs.append(dict(figure=name,items=['Q43'],png_sha=sha(p),pdf_sha=sha(q),png_bytes=p.stat().st_size,pdf_bytes=q.stat().st_size))
def title(ax,t,x,y):
 ax.set(title=t,xlabel=x,ylabel=y);ax.grid(alpha=.18)
def val(rows,key):return np.array([z[key] for z in rows])
p=np.asarray(r[0]['p']);sums=np.c_[np.zeros(81,dtype=int),np.cumsum(g,axis=1)];M=np.zeros((9,5))
for j in range(5):
 M[:,j]=np.bincount(sums[:,j]+4,weights=p,minlength=9)
# Original four scientific slots; no fake trajectories or continuum.
fig,ax=plt.subplots(2,2,figsize=(11.8,8.6),layout='constrained')
a0=ax[0,0];im=ScalarMappable(norm=Normalize(0,1),cmap='viridis');im.set_array(M);
for ii in range(9):
 for jj in range(5):a0.add_patch(Rectangle((jj-.5,ii-4.5),1,1,facecolor=im.to_rgba(M[ii,jj]),edgecolor='none'))
a0.set_xlim(-.5,4.5);a0.set_ylim(-4.5,4.5);fig.colorbar(im,ax=a0,label='Exact marginal probability');a0.plot(range(5),sums[r[0]['observed_index']],'-o',c='white',ms=4,label='Actually observed coarse path');a0.set_xticks(range(5));a0.set_yticks(range(-4,5));title(a0,'Actual frozen instrument path measure (record 0)','Measurement step','Cumulative generator value');a0.legend(fontsize=8);a0.grid(False)
a0=ax[0,1];q=r[0]['euclidean']['values'];l=val(q,'lambda_inv_action')
for k,name,style in [('exact','Exact quadrature','o-'),('saddle','Saddle','--'),('one_loop','One-loop','s-.'),('two_loop','Next scalar correction','x:')]:
 a0.plot(l,val(q,k),style,label=name)
a0.set_xscale('log',base=2);a0.set_xticks(l,labels=[str(int(v)) for v in l]);title(a0,'Actual declared Euclidean effective action','Inverse action parameter λ','Fλ (dimensionless)');a0.legend(fontsize=8)
a0=ax[1,0];q=s['euclidean_groups'];l=val(q,'lambda_inv_action')
for key,label in [('error0','Saddle'),('error1','One-loop'),('error2','Next scalar correction')]:
 a0.loglog(l,[v[key]['mean'] for v in q],'o-',label=label)
a0.set_xticks(l,labels=[str(int(v)) for v in l]);title(a0,'Actual approximation errors: 144 records','λ (not physical ħ⁻¹)','Mean absolute error');a0.legend(fontsize=8);a0.text(.04,.07,f"Next correction improves {q[0]['two_better']}/144 at λ=1\nand {q[-1]['two_better']}/144 at λ=64.",transform=a0.transAxes,fontsize=9)
a0=ax[1,1]
for kind,style in [('common','o-'),('independent','s--')]:
 q=[v for v in s['noise_groups'] if v['kind']==kind];a0.semilogx(val(q,'sigma'),[v['TV_full_dephase']['mean'] for v in q],style,label=f'{kind} jitter')
a0.axhline(s['record']['common_pinching_TV']['mean'],c='C0',ls=':',label='Common-phase limit');a0.axhline(0,c='k',ls='--',label='Full dephasing')
a0.set_xticks([.25,1,4],labels=['0.25','1','4']);title(a0,'Classical-record comparison requires a channel','Control jitter std σd','Mean TV to fully dephased readout');a0.legend(fontsize=8);a0.text(.04,.10,'Deterministic small action ratio alone has no limit.',transform=a0.transAxes,fontsize=8)
fig.suptitle('Q43 | Path measure, actual auxiliary effective action, approximation and operational dephasing',fontsize=14,fontweight='bold');save(fig,'Q43_path_action_and_limit')
# Calibration/response evidence and explicit degeneracy.
fig,ax=plt.subplots(2,3,figsize=(14.2,8.2),layout='constrained');a0=ax[0,0];path=next(B.glob('mqft_restore117_20*'))/'RAMSEY_SHOTS117.json';shots=read(path)['rows'];x=np.linspace(0,1.6,200)
for axis,label,f in [(0,'X',np.cos),(1,'Y',np.sin)]:
 q=[z for z in shots if z['axis']==axis];ds=sorted({z['d'] for z in q});prob=[];se=[]
 for d in ds:
  y=sum(z['plus'] for z in q if z['d']==d);N=sum(z['n'] for z in q if z['d']==d);p0=y/N;prob.append(2*p0-1);se.append(2*np.sqrt(p0*(1-p0)/N))
 a0.errorbar(ds,prob,yerr=se,fmt='o',label=f'{label} calibration shots',capsize=2)
 a0.plot(x,cal['visibility']*f(cal['kappa']*x),label=f'{label} fitted',lw=1.2)
title(a0,'Independent R117 simulated Ramsey standard','Dimensionless control d','Quadrature mean');a0.legend(fontsize=7,loc='lower left');a0.set_title(f"Independent simulated Ramsey standard\nκ={cal['kappa']:.6f}, ħmodel/A₀={cal['hbar_over_A0']:.6f}")
a0=ax[0,1];q=[z for z in phase if int(z['context'])==0];a0.plot([float(z['theta'])/np.pi for z in q],[float(z['q0']) for z in q],'o-',ms=3,label='Actual record 0');a0.axhline(1/81,c='k',ls='--',label='Fully dephased');a0.axhline(r[0]['common_pinching_q0'],c='C1',ls=':',label='Common phase average');a0.set_xticks([0,.5,1,1.5,2]);title(a0,'Deterministic phase is periodic, not convergent','θ/π','Fourier output 0 probability');a0.legend(fontsize=8)
a0=ax[0,2];q=s['noise_groups']
for kind,style in [('common','o-'),('independent','s--')]:
 v=[z for z in q if z['kind']==kind];a0.loglog(val(v,'sigma'),[z['TV_limit']['mean'] for z in v],style,label=kind);a0.loglog(val(v,'sigma'),[z['bound']['max'] for z in v],':',label=f'{kind} bound max')
a0.set_xticks([.25,1,4],labels=['0.25','1','4']);title(a0,'Gaussian jitter to respective limit','Control jitter std σd','TV / trace-distance upper bound');a0.legend(fontsize=7)
a0=ax[1,0];v=raw['rho'][0];order=np.argsort(A,kind='stable');z=v*(A[:,None]==A[None,:]);z=z[np.ix_(order,order)];v=np.abs(z);im=a0.imshow(np.ma.masked_less_equal(v,0),origin='lower',cmap='magma',norm=LogNorm(vmin=max(v[v>0].min(),1e-12),vmax=v.max()),aspect='equal',interpolation='nearest');fig.colorbar(im,ax=a0,label='|Gram matrix element| (log)');title(a0,'Action-block coherences retained (record 0)','History sorted by action','History sorted by action');a0.grid(False)
a0=ax[1,1];v=np.array(H['rows'][0]['hessian'])[:,:,0];maxv=np.max(np.abs(v));im=ScalarMappable(norm=Normalize(-maxv,maxv),cmap='coolwarm');im.set_array(v);
for ii in range(4):
 for jj in range(4):
  a0.add_patch(Rectangle((jj-.5,ii-.5),1,1,facecolor=im.to_rgba(v[ii,jj]),edgecolor='white',linewidth=.4));a0.text(jj,ii,f'{v[ii,jj]:.4f}',ha='center',va='center',fontsize=8,color='white' if abs(v[ii,jj])>.65*maxv else '#222222')
a0.set_xlim(-.5,3.5);a0.set_ylim(3.5,-.5);a0.set_aspect('equal');fig.colorbar(im,ax=a0,label='∂²q₀/∂dᵢ∂dⱼ');a0.set_xticks(range(4),range(1,5));a0.set_yticks(range(4),range(1,5));title(a0,'Actual coherent readout Hessian','Control j','Control i');a0.grid(False)
a0=ax[1,2];x=np.arange(6);q=s['noise_groups'];a0.bar(x-.25,[v['mean_NLL'][2]-v['mean_NLL'][0] for v in q],.25,label='No jitter − calibrated');a0.bar(x,[v['mean_NLL'][3]-v['mean_NLL'][0] for v in q],.25,label='Full dephase − calibrated');a0.bar(x+.25,[v['mean_NLL'][4]-v['mean_NLL'][0] for v in q],.25,label='Limit − calibrated');a0.set_xticks(x,[f"{v['kind'][0]}:{v['sigma']:g}" for v in q]);a0.axhline(0,c='k',lw=.7);title(a0,'Actual independent simulated readout scores','Jitter type : σd','Mean NLL difference (nat/shot)');a0.legend(fontsize=7)
fig.suptitle('Q43 | Independent software calibration, coherent response, and degenerate-action phase averaging',fontsize=14,fontweight='bold');save(fig,'Q43_calibrated_coherent_response')
assert len(figs)==2
(S/'PLOT_MANIFEST133.json').write_text(json.dumps(dict(status='GENERATED_STRUCTURALLY_CHECKED',count=len(figs),figures=figs,animations=[],animation_count=0,matplotlib=matplotlib.__version__,sources={k:sha(S/k) for k in ['COMPUTATION133.json','AUDIT133.json','SUPPLEMENT133.json','plot133.py']},representative_context=0,visual_qa='PDF raster review recorded in closeout'),indent=2,sort_keys=True)+'\n')
print('PLOTS',len(figs),flush=True)
