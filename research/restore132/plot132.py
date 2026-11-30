from pathlib import Path
import numpy as np,math,json,csv,hashlib,subprocess
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
S=Path(__file__).resolve().parent;B=S.parent
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
R=read(S/'REGISTRATION.json');C=read(S/'COMPUTATION132.json');a=read(S/'AUDIT132.json');s=read(S/'SUPPLEMENT132.json')
assert all(sha(S/k)==h for k,h in C['files'].items())
cy=read(S/'CYCLES132.json');w=read(S/'WORK132.json')['cases'];f=read(S/'FDT132.json')['rows'];ctx=read(S/'CONTEXTS132.json')['contexts'];e=np.load(S/'WORK_EXACT132.npz');raw=np.load(S/'WORK_PATHS132.npz');pf=read(S/'WORK_PREFIX132.json')
hist=read(S/'HISTORICAL132.json');n=next(B.glob('mqft_restore100_20*'))/'NATIVE100.npz';assert sha(n)==R['source_hashes'][str(n.relative_to(B))];native=np.load(n)
b0=R['baths'][1];figs=[];anims=[];plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.titlesize':11})
def save(fig,id,tag):
 p=S/'plots'/f'{id}_{tag}.png';q=p.with_suffix('.pdf');fig.savefig(p,dpi=170,bbox_inches='tight');fig.savefig(q,bbox_inches='tight');plt.close(fig)
 with Image.open(p) as im:im.verify()
 subprocess.run(['pdfinfo',str(q)],check=True,stdout=subprocess.DEVNULL)
 figs.append(dict(figure=p.stem,items=[id],png_sha=sha(p),pdf_sha=sha(q),png_bytes=p.stat().st_size,pdf_bytes=q.stat().st_size))
def title(ax,t,x,y):
 ax.set(title=t,xlabel=x,ylabel=y);ax.grid(alpha=.2)
def vec(z,k):return np.array([t[k] for t in z])
def pick(kind,M,r):
 return next(z for z in cy['cases'] if z['kind']==kind and z['M']==M and z['rh']==z['rc']==r)
# Q06 reference cycles and actual native score diagnostic in separate axis.
fig,ax=plt.subplots(2,3,figsize=(14.2,8.2),layout='constrained')
for r in R['refresh']:
 z=pick('otto',1,r)['stages'];ax[0,0].plot(vec(z,'gap'),vec(z,'p'),'o-',label=f'r={r}')
title(ax[0,0],'Otto: partial vs full bath refresh','Controlled gap / U','Excited probability');ax[0,0].legend(fontsize=8)
for M in [1,4,16,64]:
 z=pick('carnot',M,.75)['stages'];ax[0,1].plot(vec(z,'gap'),vec(z,'p'),'-',marker='o' if M<=4 else None,ms=3,label=f'M={M}')
# analytic quasistatic reference path in same gap-population coordinates.
u=np.linspace(2,.5,100);p=1/(1+np.exp(u));ax[0,1].plot(u/.5,p,'k--',label='Reversible limit');ax[0,1].plot(u/2.5,p,'k--')
ax[0,1].plot([.5/.5,.5/2.5],[p[-1]]*2,'k--');ax[0,1].plot([2/2.5,2/.5],[p[0]]*2,'k--')
title(ax[0,1],'Carnot-type: actual finite strokes','Controlled gap / U','Excited probability');ax[0,1].legend(fontsize=8)
for r in R['refresh']:
 z=[pick('carnot',M,r) for M in R['M']];ax[0,2].plot(R['M'],vec(z,'eta'),'o-',label=f'r={r}')
ax[0,2].axhline(cy['ideal_carnot']['eta'],c='k',ls='--',label='Reversible');ax[0,2].set_xscale('log',base=4);title(ax[0,2],'Finite-cycle efficiency','Subdivisions per isotherm M','Mean efficiency');ax[0,2].legend(fontsize=8)
z=pick('carnot',16,.75)['stages'];a0=ax[1,0]
for k,label in [('W','Work on'),('Qh','Hot heat'),('Qc','Cold heat')]:a0.plot(vec(z,'step'),vec(z,k),label=label)
a0.plot(vec(z,'step'),vec(z,'U')-z[0]['U'],'k:',label='Delta internal energy');title(a0,'Periodic mean energy ledger','Microstep','Energy / U');a0.legend(fontsize=8)
for r in R['refresh']:
 z=[pick('carnot',M,r) for M in R['M']];ax[1,1].plot(R['M'],vec(z,'EP'),'o-',label=f'r={r}')
ax[1,1].set_xscale('log',base=4);title(ax[1,1],'Actual reservoir entropy production','Subdivisions M','Mean entropy / k_B');ax[1,1].legend(fontsize=8)
# Actual R100 trace (first historical L13 full B64 trace with nonzero beta; deterministic first matching record)
p0=native['P13'];ix=int(np.flatnonzero((p0[:,-1]==64)&(p0[:,3]>0))[0]) if np.any((p0[:,-1]==64)&(p0[:,3]>0)) else int(np.flatnonzero(p0[:,-1]==64)[0]);t=native['T13'][ix,:,0,:];t=t[np.isfinite(t[:,6])];ax[1,2].plot(np.arange(1,len(t)+1),t[:,6],label='Score switch');ax[1,2].plot(np.arange(1,len(t)+1),t[:,7],label='Score action-change');ax[1,2].plot(np.arange(1,len(t)+1),t[:,8],label='Score change')
title(ax[1,2],'Actual native ledger (not W or Q)','Root draw','Algorithmic score units');ax[1,2].legend(fontsize=8);ax[1,2].text(.02,.03,'Native/ideal calibrated comparison: unavailable',transform=ax[1,2].transAxes,fontsize=8)
fig.suptitle('Q06 | Declared two-state cycles with actual energy accounting; native score history kept separate',fontsize=14,fontweight='bold')
save(fig,'Q06','finite_cycles_and_native_boundary')
# Q19
fig,ax=plt.subplots(2,3,figsize=(14.2,8.2),layout='constrained');id=0;M=16;z=next(z for z in w if z['context']==id and z['M']==M);v=e[f'x{id}_m{M}'];W=v[:,3]+v[:,4];P=v[:,5];Q=v[:,6]
# bin probabilities only for visualization; exact count-law Crooks panel does not bin.
bins=np.linspace(W.min()-1e-8,W.max()+1e-8,32);a0=ax[0,0]
for p0,label in [(P,'Exact F'),(Q,'Exact R(-W)')]:
 mass,_=np.histogram(W,bins=bins,weights=p0);a0.stairs(mass,bins,label=label)
title(a0,'Actual reference work distributions','Forward-aligned W / U','Probability per bin');a0.legend(fontsize=8)
a0=ax[0,1];a0.scatter(b0*(W-z['df']),np.log(P/Q),s=8,alpha=.5);lo,hi=(b0*(W-z['df'])).min(),(b0*(W-z['df'])).max();a0.plot([lo,hi],[lo,hi],'k--');title(a0,'Exact Crooks, occupation-count law','b₀(W−ΔF)','log(P_F/P_R aligned)')
a0=ax[0,2]
for M in R['M']:
 r=next(r for r in w if r['context']==id and r['M']==M);a=r['sampleF']['convergence'];m=np.array([q['estimate']['mean'] for q in a]);se=np.array([q['estimate']['se'] for q in a]);a0.errorbar([q['n'] for q in a],m,yerr=2*se,fmt='o-',capsize=3,label=f'M={M}')
a0.axhline(1,c='k',ls='--');a0.set_xscale('log',base=4);title(a0,'Independent F exponential average','Trajectories per block','Mean exp(−b₀(W−ΔF))');a0.legend(fontsize=8)
a0=ax[1,0]
for M in R['M']:
 r=next(r for r in w if r['context']==id and r['M']==M);a=r['sampleF']['convergence'];m=np.array([q['estimate']['mean'] for q in a]);a0.plot([q['n'] for q in a],r['df']-np.log(m)/b0,'o-',label=f'M={M}')
a0.axhline(z['df'],c='k',ls='--',label='Exact ΔF');a0.set_xscale('log',base=4);title(a0,'Jarzynski free energy (representative)','Trajectories per block','ΔF estimate / U');a0.legend(fontsize=8)
a0=ax[1,1];g=s['work_by_M'];a0.plot(vec(g,'M'),vec(g,'mean_var_F'),'o-',label='Exact variance');a0.set_xscale('log',base=4);a0.set_yscale('log');a1=a0.twinx();a1.plot(vec(g,'M'),vec(g,'mean_ESS_fraction_F'),'s--',c='C1',label='Population ESS fraction');a1.set_ylabel('ESS fraction');a1.set_ylim(0,1.04);title(a0,'Protocol subdivision, 24 context mean','M','Var(W) / U²');a0.legend(loc='upper right',fontsize=8);a1.legend(loc='center right',fontsize=8)
a0=ax[1,2];x=np.arange(4);a0.bar(x-.18,b0*vec(g,'mean_diss_F'),.36,label='F');a0.bar(x+.18,b0*vec(g,'mean_diss_R'),.36,label='R');a0.set_xticks(x,R['M']);title(a0,'Exact mean dissipated work × b₀','M','Relative entropy (nat)');a0.legend(fontsize=8)
fig.suptitle('Q19 | Independently reversed declared protocol, exact fluctuation relations and finite-sample uncertainty',fontsize=14,fontweight='bold')
save(fig,'Q19','independent_reverse_work_law')
# Q20
fig,ax=plt.subplots(2,3,figsize=(14.2,8.2),layout='constrained');M=16;z=next(z for z in w if z['context']==id and z['M']==M);v=e[f'x{id}_m{M}'];W=v[:,3]+v[:,4];P=v[:,5];A=np.array(ctx[id]['A']);D=np.array(ctx[id]['B']);a0=ax[0,0];x=raw[f'x{id}_m{M}_d0'].reshape(-1,M+1);traj=np.c_[np.zeros(len(x)),np.cumsum((.8*A[x[:,:-1]]-.6*D[x[:,:-1]])/M,axis=1)]
for y in traj[:32]:a0.plot(range(M+1),y,alpha=.15,c='C0')
a0.plot(range(M+1),traj.mean(0),c='k',label='Sample mean');title(a0,'Actual sampled controller-work paths','Quench number','Cumulative work / U');a0.legend(fontsize=8)
a0=ax[0,1];bins=np.linspace(traj.min()-1e-8,traj.max()+1e-8,34)
for k in [4,8,12,16]:
 h,_=np.histogram(traj[:,k],bins=bins);a0.stairs(h/len(traj),bins,label=f'k={k}')
title(a0,'Actual forward work evolution','W / U','Probability per bin');a0.legend(fontsize=8)
a0=ax[0,2];qq=z['F'];a0.bar(range(4),[qq['mean'],qq['var'],qq['k3'],qq['k4']]);a0.set_xticks(range(4),['κ₁/U','κ₂/U²','κ₃/U³','κ₄/U⁴']);a0.axhline(0,c='k',lw=.6);title(a0,'Exact cumulants (not standardized moments)','Cumulant','Value in indicated unit')
a0=ax[1,0];rate=[q for q in csv.DictReader(open(S/'RATE132.csv')) if int(q['context'])==id and int(q['M'])==M];xv=np.array([float(q['w']) for q in rate]);yv=np.array([float(q['I']) for q in rate]);a0.plot(xv,yv,label='Cramér rate (exact CGF tilt)');a0.plot(xv,(xv-qq['mean'])**2/(2*qq['var']),'--',label='Local quadratic');a0.set_ylim(0,max(yv)*1.15+.01);title(a0,'Independent repetitions, not −log histogram','Mean work per repetition / U','Rate I');a0.legend(fontsize=8)
a0=ax[1,1];v=e[f'x{id}_m{M}'];im=a0.scatter(v[:,3],v[:,4],c=np.log10(v[:,5]),s=18,cmap='viridis');fig.colorbar(im,ax=a0,label='log10 exact count mass');title(a0,'Actual two-controller work decomposition','W_A / U (frozen Q shape)','W_B / U (frozen bonus shape)')
a0=ax[1,2];g=[q for q in f if q['context']==id];ls=vec(g,'lambdaA');a0.plot(ls,[q['response'][0][0] for q in g],'k-',label='Exact b₀ Var(F_A)')
for key,lab,sty in [('sample_secant','Independent ±0.05 secant','o-'),('sample_beta_var','Independent variance','s--')]:
 a0.errorbar(ls,[q[key]['mean'] for q in g],yerr=[q[key]['se'] for q in g],fmt=sty,capsize=3,label=lab)
title(a0,'Correct equilibrium conjugate-force FDT','Control λ (μ=1)','Response / U');a0.legend(fontsize=7)
fig.suptitle('Q20 | Actual protocol work, proper cumulants, repeated-protocol rate function, and equilibrium response',fontsize=14,fontweight='bold')
save(fig,'Q20','work_fluctuations_and_response')
# Original animation function: actual computed mean strokes, no fabricated native P/V or bath T.
def animate(kind,case,reference,name):
 zz=case['stages'];rr=reference
 # Draw each frame with matched axes and actual cumulative energy; deterministic 40 frames.
 fig,ax=plt.subplots(1,2,figsize=(8.4,3.6),layout='constrained',dpi=95);frames=[]
 ix=np.unique(np.round(np.linspace(0,len(zz)-1,40)).astype(int));ix=np.repeat(ix,3 if kind=='otto' else 1)
 for i in ix:
  for a0 in ax:a0.clear()
  ax[0].plot(vec(rr,'gap'),vec(rr,'p'),'k--',lw=1.2,label='Full refresh' if kind=='otto' else 'Reversible reference')
  ax[0].plot(vec(zz,'gap'),vec(zz,'p'),color='.82',lw=1)
  ax[0].plot(vec(zz[:i+1],'gap'),vec(zz[:i+1],'p'),'C0o-',ms=3,label='Actual finite reference');ax[0].scatter([zz[i]['gap']],[zz[i]['p']],c='C3',s=40,zorder=5)
  title(ax[0],'Declared two-state cycle','Gap / U','Excited probability');ax[0].legend(fontsize=7)
  a0=ax[1]
  for k,lab in [('W','Work on'),('Qh','Hot heat'),('Qc','Cold heat')]:a0.plot(vec(zz[:i+1],'step'),vec(zz[:i+1],k),label=lab)
  a0.set_xlim(0,len(zz)-1);lo=min(min(vec(zz,k)) for k in ['W','Qh','Qc']);hi=max(max(vec(zz,k)) for k in ['W','Qh','Qc']);a0.set_ylim(lo-.08*(hi-lo),hi+.08*(hi-lo))
  title(a0,'Cumulative mean energy ledger','Microstep','Energy / U');a0.legend(fontsize=7)
  fig.suptitle(f'{kind.title()} reference | step {i}/{len(zz)-1} | native physical metrology unavailable',fontsize=11)
  fig.canvas.draw();rgba=np.asarray(fig.canvas.buffer_rgba());frames.append(Image.fromarray(rgba[:,:,:3].copy()).convert('P',palette=Image.Palette.ADAPTIVE))
 p=S/'animations'/f'{name}.gif';frames[0].save(p,save_all=True,append_images=frames[1:],duration=240,loop=0,optimize=False);plt.close(fig)
 with Image.open(p) as im:
  nf=im.n_frames
  for j in range(nf):im.seek(j);im.load()
 anims.append(dict(file=str(p.relative_to(S)),items=['Q06'],sha256=sha(p),bytes=p.stat().st_size,frames=nf,scope='Actual declared cycle, reference comparator and energy ledger; not native P-V or measured T-S.'))
animate('otto',pick('otto',1,.25),pick('otto',1,1.)['stages'],'Q06_otto_reference')
u=np.linspace(2,.5,64);p=1/(1+np.exp(u));ref=[dict(gap=float(e),p=float(q)) for e,q in zip(np.r_[u/.5,u[::-1]/2.5,2/.5],np.r_[p,p[::-1],p[0]])]
animate('carnot',pick('carnot',16,.75),ref,'Q06_carnot_reference')
assert len(figs)==3 and len(anims)==2
(S/'PLOT_MANIFEST132.json').write_text(json.dumps(dict(status='GENERATED_STRUCTURALLY_CHECKED',count=len(figs),figures=figs,animations=anims,animation_count=len(anims),matplotlib=matplotlib.__version__,sources={k:sha(S/k) for k in ['COMPUTATION132.json','AUDIT132.json','SUPPLEMENT132.json','plot132.py']},native_trace=dict(L=13,path_row=ix,metadata=native['P13'][ix].tolist(),metadata_fields=['cohort','core','arm','beta_index','rep','budget'],scope='Actual R100 score diagnostic, not native heat/work.'),visual_qa='PDF raster and GIF frame review separately recorded'),indent=2,sort_keys=True)+'\n')
print('PLOTS',len(figs),'GIFS',[(z['file'],z['frames']) for z in anims])
