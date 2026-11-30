from pathlib import Path
import json,math,csv,hashlib,subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
S=Path(__file__).resolve().parent;B=S.parent
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
R=read(S/'REGISTRATION.json');ref=read(S/'REFERENCE130.json');d=read(S/'DYNAMIC130.json');sup=read(S/'SUPPLEMENT130.json');p=read(B/'mqft_restore129_20261130/PANEL_DATA129.json');au=read(S/'AUDIT130.json')
tr=list(csv.DictReader(open(S/'TRANSFER130.csv')));tr=[{k:(v if k=='gap_sector' else float(v)) for k,v in z.items()} for z in tr]
Kc=R['KC'];figs=[];plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
def save(fig,id,tag):
 path=S/'plots'/f'{id}_{tag}.png';pdf=path.with_suffix('.pdf');fig.savefig(path,dpi=170,bbox_inches='tight');fig.savefig(pdf,bbox_inches='tight');plt.close(fig)
 with Image.open(path) as im:im.verify()
 subprocess.run(['pdfinfo',str(pdf)],check=True,stdout=subprocess.DEVNULL)
 figs.append(dict(figure=path.stem,items=[id],png_sha=sha(path),pdf_sha=sha(pdf),png_bytes=path.stat().st_size,pdf_bytes=pdf.stat().st_size))
def ci(v):
 v=np.array(v,float);return np.maximum(0,np.array([v[:,0]-v[:,1],v[:,2]-v[:,0]]))
def title(ax,t,x,y):
 ax.set(title=t,xlabel=x,ylabel=y);ax.grid(alpha=.2)
def grid(ax,key,sc=1):
 for L in [12,24,48,96]:
  a=[z for z in ref['common_grid'] if z['L']==L];v=np.array([z['ci'][key] for z in a])*sc
  ax.errorbar([z['K'] for z in a],v[:,0],yerr=ci(v),fmt='o-',ms=3,capsize=2,label=f'L={L}')
 ax.axvline(Kc,c='gray',ls=':',label='Known Kc')
def staticplot(ax,k,power,title0):
 v=[r['ci'][k] for r in ref['critical_rows']];L=np.array([z['L'] for z in ref['critical_rows']]);v=np.array(v)*L[:,None]**power
 ax.errorbar(L,v[:,0],yerr=ci(v),fmt='o-',capsize=3);ax.axvspan(55,100,color='gray',alpha=.12,label='R115 heldout');ax.set_xscale('log');ax.legend(fontsize=8);title(ax,title0,'L',k+' scaled')
def fitsplot(ax):
 f=ref['static_fits'];fields=['abs_m','chi','dlog_m2_dK','dU_dK'];xx=np.arange(4)
 for j,c in enumerate([False,True]):
  z=[next(r for r in f if r['field']==k and r['correction']==c) for k in fields];v=np.array([r['estimate'] for r in z]);v0=np.array([r['CI'] for r in z]);ax.errorbar(xx+(j-.5)*.18,v,yerr=[v-v0[:,0],v0[:,1]-v],fmt='o',capsize=3,label=['Pure power','With 1/L'][j])
 ax.scatter(xx,[.125,1.75,1,1],marker='D',s=24,label='Exact 2D reference');ax.set_xticks(xx,['beta/nu','gamma/nu','1/nu (m²)','1/nu (Binder)']);ax.legend(fontsize=8);title(ax,'Independent finite-size estimates','Observable','Exponent / inverse nu')
def collapse(ax,key='abs_m'):
 z=next(z for z in ref['collapse'] if z['field']==key)
 for L in [64,96]:
  q=[r for r in z['heldout'] if r['L']==L];ax.plot([r['x'] for r in q],[r['scaled_observed'] for r in q],'o',label=f'L={L} observed');ax.plot([r['x'] for r in q],[r['scaled_critical'] for r in q],'--',label=f'L={L} predicted')
 title(ax,'Independent heldout reference collapse','(K-Kc)L','Scaled observable');ax.legend(fontsize=8)
def dyn(ax,field='bond'):
 for w in [32,64]:
  q=[g for g in d['groups'] if g['K']==Kc and g['observable']==field];v=[g['metrics'][f'tau{w}'] for g in q]
  ax.errorbar([z['L'] for z in q],[z['mean'] for z in v],yerr=[z['se'] for z in v],fmt='o-',capsize=3,label=f'Window {w}')
 ax.set_xscale('log');title(ax,'Measured SW relaxation at known Kc','L','Truncated tau (sweeps)');ax.legend(fontsize=8)
# L07
fig,ax=plt.subplots(1,3,figsize=(13.5,4.6),layout='constrained');fitsplot(ax[0]);grid(ax[1],'binder');title(ax[1],'Independent common-grid crossings','K (reference)','Binder U');ax[1].legend(fontsize=7)
grid(ax[2],'xiL');title(ax[2],'Independent common-grid crossings','K (reference)','Second-moment xi/L');ax[2].legend(fontsize=7)
fig.suptitle('L07 | Measured reference exponents; native critical limit unidentified')
save(fig,'L07','declared_reference_exponents')
# L17
fig,ax=plt.subplots(2,3,figsize=(13.7,8.2),layout='constrained');grid(ax[0,0],'abs_m');title(ax[0,0],'Reference order parameter','K (not native temperature)','Mean |m|');ax[0,0].legend(fontsize=7)
g=sup['calibration'];x=np.arange(3);names=[z['family'] for z in g['results']]
for j,k in enumerate(['score','Q','log_prior']):
 v=[next(a['beta'] for a in z['models'] if a['name']==k) for z in g['results']]
 ax[0,1].bar(x+(j-1)*.24,v,.24,label=k)
ax[0,1].axhline(g['known_beta'],ls=':',c='k',label='Known score beta');ax[0,1].set_xticks(x,names);title(ax[0,1],'Actual R79 selector calibration','Evaluator','Fitted coefficient');ax[0,1].legend(fontsize=7)
grid(ax[0,2],'capacity');title(ax[0,2],'Reference curvature peaks','K','K² Var(B)/n');ax[0,2].legend(fontsize=7)
grid(ax[1,0],'xiL');title(ax[1,0],'Reference correlation length','K','xi/L');ax[1,0].legend(fontsize=7)
for L in [16,32]:
 q=[z for z in ref['field_secants'] if z['L']==L];ax[1,1].plot([z['H'] for z in q],[z['secant']/z['chi_H0'] for z in q],'o-',label=f'L={L}')
ax[1,1].axhline(1,ls=':',c='k');title(ax[1,1],'Independent source response','|H|','Secant / linear chi');ax[1,1].legend(fontsize=8)
dyn(ax[1,2]);ax[1,2].text(.04,.94,'Stationary SW entropy production = 0\nNative phase/EP not identified',transform=ax[1,2].transAxes,va='top',fontsize=9)
fig.suptitle('L17 | Actual selector calibration + declared Gibbs phase/response and reversible dynamics')
save(fig,'L17','reference_phase_and_response')
# L28
fig,ax=plt.subplots(1,3,figsize=(13.4,4.6),layout='constrained')
x=np.arange(5);r=p['reference'][:5]
for j,k in enumerate(['guide','reference']):
 v=np.array([z[k] for z in r]);lo=np.array([z[k+'_lo'] for z in r]);hi=np.array([z[k+'_hi'] for z in r]);ax[0].errorbar(x+(j-.5)*.16,v,yerr=[v-lo,hi-v],fmt='o',capsize=3,label=['Original guide','3D Ising reference'][j])
ax[0].set_xticks(x,['nu','eta','beta','gamma','alpha']);ax[0].legend(fontsize=8);title(ax[0],'Original numeric equality contradicted','','Exponent')
fitsplot(ax[1])
for j,st in enumerate([87,99]):
 q=[z for z in p['model_rows'] if z['stage']==st];v=np.sort([z['ratio'] for z in q]);ax[2].plot(np.arange(1,len(v)+1)/len(v),v,'o-',ms=3,label=f'R{st} ({sum(z["win"] for z in q)}/{len(q)})')
ax[2].axhline(1,ls='--',c='k');ax[2].set_yscale('log');title(ax[2],'Native held-size competition','Sorted comparison fraction','Critical / best alternative RMSE');ax[2].legend(fontsize=8)
fig.suptitle('L28 | Class distinction: original 3D claim, verified 2D reference, unresolved native class')
save(fig,'L28','universality_reference_and_refutation')
# Q14
fig,ax=plt.subplots(2,3,figsize=(13.7,8.3),layout='constrained');staticplot(ax[0,0],'abs_m',.125,'Order scaling at Kc');staticplot(ax[0,1],'chi',-1.75,'Conjugate response scaling at Kc');grid(ax[0,2],'xiL');title(ax[0,2],'Reference correlation length','K','xi/L');ax[0,2].legend(fontsize=7)
fitsplot(ax[1,0]);collapse(ax[1,1]);dyn(ax[1,2]);fig.suptitle('Q14 | Static reference FSS and independently sampled finite SW relaxation (no native z)')
save(fig,'Q14','static_and_dynamic_reference')
# Q15, true 3D display of heldout curves plus actual training, exact noncritical/null, error competition.
fig=plt.figure(figsize=(12.8,9.0),layout='constrained');a=fig.add_subplot(221,projection='3d');ax=[fig.add_subplot(i) for i in [222,223,224]]
z=next(z for z in ref['collapse'] if z['field']=='abs_m')
for L in [64,96]:
 q=[r for r in z['heldout'] if r['L']==L];x=[r['x'] for r in q];a.plot(x,[L]*len(x),[r['scaled_observed'] for r in q],'o-',label=f'L={L} observed');a.plot(x,[L]*len(x),[r['scaled_critical'] for r in q],'k--',label='Heldout prediction' if L==64 else None)
a.set(xlabel='(K-Kc)L',ylabel='L',zlabel='|m| L^(1/8)',title='Reference critical collapse');a.set_yticks([64,96]);a.legend(fontsize=7);a.view_init(26,-68)
collapse(ax[0]);q=ref['competition'];xx=np.arange(len(q))
for j,k in enumerate(['critical','smooth','spline']):
 ax[1].bar(xx+(j-1)*.24,[r[k] for r in q],.24,label=k)
ax[1].set_xticks(xx,[z['field'] for z in q]);ax[1].set_yscale('log');title(ax[1],'Independent heldout prediction errors','','Scaled RMSE');ax[1].legend(fontsize=8)
v=p['loss'];x=[z['exponent'] for z in v];y=[z['legacy_loss'] for z in v];ax[2].semilogy(x,np.array(y)/y[0],'o-',label='Legacy loss');ax[2].semilogy(x,np.array([z['shifted_legacy_loss'] for z in v])/y[0],'k--',label='Offset curves, same loss');title(ax[2],'Invalid native legacy collapse objective','Exponent','Normalized within-size loss');ax[2].legend(fontsize=8)
fig.suptitle('Q15 | Actual held-out critical collapse of explicit reference, not native 3D physics')
save(fig,'Q15','reference_critical_collapse_3d')
# Q31: six strip panels; entropy rate and total action per row different normalization; PF entanglement.
fig,ax=plt.subplots(2,3,figsize=(13.5,8.1),layout='constrained')
keys=['action_rate_per_site','coherent_row_entropy','transfer_gap','xi','chi'];lab=['Mean -log P per site','Half-row von Neumann entropy','Dimensionless transfer gap','Longitudinal spin xi (rows)','Uniform-field response / site']
for j,k in enumerate(keys):
 a=ax.flat[j]
 for K in R['transfer_K']:
  q=[z for z in tr if abs(z['K']-K)<1e-12];L=np.array([z['L'] for z in q]);v=np.array([z[k] for z in q])
  if j==0:v=v*L
  a.plot(L,v,'o-',label='Kc' if K==Kc else f'K={K:.2f}')
 if j in [2,3,4]:a.set_yscale('log')
 title(a,lab[j] if j!=0 else 'Mean row path surprisal','Cylinder circumference L',('nat / row' if j==0 else ('nat' if j==1 else k.replace('_',' '))));a.legend(fontsize=8)
a=ax[1,2];q=[z for z in tr if abs(z['K']-Kc)<1e-12];L=np.array([z['L'] for z in q]);xx=np.sqrt(L[:-1]*L[1:]);dl=np.diff(np.log(L))
slopes={}
for k,name,sign in [('transfer_gap','Gap exponent',-1),('xi','xi exponent',1),('chi','chi exponent',1)]:
 v=sign*np.diff(np.log([z[k] for z in q]))/dl;slopes[k]=v.tolist();a.plot(xx,v,'o-',label=name)
a.axhline(1,c='gray',ls=':');a.axhline(1.75,c='gray',ls='--');title(a,'Critical strip: finite-width effective slopes','Geometric midpoint L','Effective exponent');a.legend(fontsize=8)
(S/'TRANSFER_SLOPES130.json').write_text(json.dumps(dict(midpoints=xx.tolist(),slopes=slopes,scope='Local finite-width logarithmic slopes; not independently identified asymptotic native exponents.'),indent=2,sort_keys=True)+'\n')
fig.suptitle('Q31 | Exact finite-width transfer reference: action rate, coherent row state, gap, xi and response')
save(fig,'Q31','transfer_spectrum_and_action')
assert len(figs)==6
(S/'PLOT_MANIFEST130.json').write_text(json.dumps(dict(status='GENERATED_STRUCTURALLY_CHECKED',count=len(figs),figures=figs,matplotlib=matplotlib.__version__,sources={k:sha(S/k) for k in ['REFERENCE130.json','TRANSFER130.csv','DYNAMIC130.json','SUPPLEMENT130.json','AUDIT130.json','TRANSFER_SLOPES130.json','plot130.py']},visual_qa='PDF render separately recorded'),indent=2,sort_keys=True)+'\n')
print('PLOTS',len(figs))
