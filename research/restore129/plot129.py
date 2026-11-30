from pathlib import Path
import json,csv,hashlib,subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from PIL import Image
S=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for c in iter(lambda:f.read(8<<20),b''):h.update(c)
 return h.hexdigest()
def rows(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
D=read(S/'PANEL_DATA129.json');rec=read(S/'RECONSTRUCTION129.json')
assert all(sha(S/k)==v for k,v in rec['files'].items())
LS=[13,15,17,19,21];BT=[0.,10/3,8.,16.];Bnames=['0','10/3','log n'];colors=['#527c99','#b77c36','#834c77'];figs=[]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.titlesize':11})
def save(fig,id,name,slots):
 f=S/'plots'/f'{id}_{name}.png';p=f.with_suffix('.pdf');fig.savefig(f,dpi=170,bbox_inches='tight');fig.savefig(p,bbox_inches='tight');plt.close(fig)
 with Image.open(f) as im:im.verify()
 subprocess.run(['pdfinfo',str(p)],check=True,stdout=subprocess.DEVNULL)
 figs.append(dict(figure=f.stem,items=[id],slots=slots,png_sha=sha(f),pdf_sha=sha(p),png_bytes=f.stat().st_size,pdf_bytes=p.stat().st_size))
def cierr(v):
 a=np.array(v,float);return np.maximum(0,np.array([a[:,0]-a[:,1],a[:,2]-a[:,0]]))
def notes(a,title,lines):
 a.axis('off');a.set_title(title,loc='left',fontweight='bold')
 a.text(.02,.88,lines,transform=a.transAxes,va='top',fontsize=11,linespacing=1.65)
def g76(L,B=64,arm=1):return sorted([z for z in D['scan76'] if (z['L'],z['B'],z['arm'])==(L,B,arm)],key=lambda x:x['beta'])
def plot76(ax,key,Ls=LS):
 for L in Ls:
  r=g76(L);v=[z['ci'][key] for z in r]
  ax.errorbar(BT,[a[0] for a in v],yerr=cierr(v),fmt='o-',capsize=2,label=f'L={L}')
 ax.set_xlabel('Selector beta');ax.grid(alpha=.22)
def basic(a,title,ylabel,xlabel=None):
 a.set_title(title);a.set_ylabel(ylabel)
 if xlabel:a.set_xlabel(xlabel)
 a.grid(alpha=.22)
# L07: original exponent slots, peak resolution, crossing compatibility.
fig,ax=plt.subplots(1,3,figsize=(13.6,4.6),layout='constrained')
notes(ax[0],'Original exponent report','beta_crit / nu : NOT IDENTIFIED\ngamma / nu : NOT IDENTIFIED\nnu : NOT IDENTIFIED\n\nDo not fill missing values with 0.\nNo resolved common critical point.')
keys=['capacity','chi_top','chi_fixed'];x=np.arange(3)
for j,b in enumerate(BT):
 bottom=np.sum([[D['peak_summary'][k]['positions'][str(v)] for k in keys] for v in BT[:j]],axis=0) if j else np.zeros(3)
 ax[1].bar(x,[D['peak_summary'][k]['positions'][str(b)] for k in keys],bottom=bottom,label=f'beta={b:.2g}')
ax[1].set_xticks(x,['Score\ncapacity','Top-pair\nfluctuation','Fixed-pair\nfluctuation']);basic(ax[1],'R76: maxima on sampled grid','Cases (20 per quantity)');ax[1].legend(fontsize=8)
r=D['crossings87'];xx=np.arange(len(r));ax[2].bar(xx,[z['bootstrap_common_fraction'] for z in r],color=[colors[z['arm']] for z in r]);ax[2].set_xticks(xx,[f"{z['arm']}/{z['h']}/{z['observable'][0]}" for z in r],rotation=60,fontsize=8);basic(ax[2],'R87: common crossing stability','Bootstrap fraction','Density arm / prefix h / observable');ax[2].set_ylim(0,.1);ax[2].text(.03,.94,'Observed common brackets: 0 / 12',transform=ax[2].transAxes,va='top',fontsize=9)
fig.suptitle('L07 | Critical exponent admission: finite peaks are not a critical limit',fontsize=15,fontweight='bold')
save(fig,'L07','critical_exponent_admission',['original exponent status','sampled peak locations','crossing stability'])
# L17: original six axes, independent selector controls and temporal budget; no temperature.
fig,ax=plt.subplots(2,3,figsize=(13.5,8.6),layout='constrained')
Z=np.array([[z['means']['top'] for z in g76(L)] for L in LS]);im=ax[0,0].imshow(Z,origin='lower',aspect='auto',vmin=0,vmax=1,cmap='viridis');ax[0,0].set_xticks(range(4),['0','10/3','8','16']);ax[0,0].set_yticks(range(5),LS);ax[0,0].set(title='Finite control map: R76 B=64, arm 1',xlabel='Selector beta',ylabel='Board side L');fig.colorbar(im,ax=ax[0,0],label='Mean max visit fraction',shrink=.78)
for L in [13,17,21]:
 r=sorted([z for z in D['phase106'] if z['L']==L],key=lambda z:z['beta']);v=[z['actual']['entropy'] for z in r];ax[0,1].errorbar([z['beta'] for z in r],[a[0] for a in v],yerr=cierr(v),fmt='o-',label=f'L={L}',capsize=2)
basic(ax[0,1],'Selector entropy, actual adaptive paths','Mean conditional H (nat)','Selector beta (not temperature)');ax[0,1].legend(fontsize=8)
for bi in range(3):
 for kind,sty in [('fixed','o-'),('joint','s--')]:
  r=[z for z in D['budget116'] if z['bi']==bi and z['kind']==kind];v=[z['ci']['normalized_entropy'] for z in r];ax[0,2].plot([z['L'] for z in r],[a[0] for a in v],sty,color=colors[bi],label=Bnames[bi]+' '+kind)
basic(ax[0,2],'R116: independently run budgets','Visit entropy / log n','L (B=64 or B near n)');ax[0,2].legend(fontsize=7,ncol=2)
r=[z for z in D['phase106'] if z['L']==21];x=[z['beta'] for z in r];v=[z['actual']['beta2F'] for z in r]
ax[1,0].errorbar(x,[a[0] for a in v],yerr=cierr(v),fmt='ko',label='Actual, time averaged',capsize=3)
for z in r:ax[1,0].plot(z['frozen_beta_grid'],z['frozen_beta2F'][0],label=f'Frozen at beta={z["beta"]:.2g}',alpha=.8)
basic(ax[1,0],'Frozen curvature vs adaptive measurement','beta² Var(score)','Selector beta');ax[1,0].legend(fontsize=7)
for L in LS:
 r=g76(L);ax[1,1].plot(BT,[z['ratio'] for z in r],'o-',label=str(L))
ax[1,1].plot(BT,[z['null_ratio'] for z in g76(21)],'k:',label='L21 uniform null');basic(ax[1,1],'Open-mode ratio, not correlation length','Low / (low + high)','Selector beta');ax[1,1].legend(fontsize=7,ncol=2)
g=D['geometry'];xx=np.arange(3);ax[1,2].bar(xx,[z['energy']['mean'] for z in g],yerr=[z['energy']['se'] for z in g],capsize=3,color=['#527c99','#b77c36','#777777']);ax[1,2].set_xticks(xx,['Near','Remote','Rotation']);ax[1,2].axhline(0,c='k',lw=.7);basic(ax[1,2],'R128: fixed-support geometry response','Mark contrast² (split product)')
fig.suptitle('L17 | Actual finite control and geometry map; physical phases and temperature unassigned',fontsize=15,fontweight='bold')
save(fig,'L17','phase_control_map',['order proxy','entropy not temperature','independent budgets','finite frozen capacity','spatial mode proxy','actual geometry intervention'])
# L28: compare guide claims to primary references and held-size errors.
fig,ax=plt.subplots(1,3,figsize=(13.8,5.0),layout='constrained')
ref=D['reference'][:5];x=np.arange(5)
for j,(key,name) in enumerate([('guide','Original guide (stated range)'),('reference','3D Ising reference (box range)')]):
 v=np.array([r[key] for r in ref]);lo=np.array([r[key+'_lo'] for r in ref]);hi=np.array([r[key+'_hi'] for r in ref]);ax[0].errorbar(x+(j-.5)*.2,v,yerr=[v-lo,hi-v],fmt='o',capsize=4,label=name)
ax[0].set_xticks(x,['nu','eta','beta_crit','gamma','alpha']);basic(ax[0],'Reference comparison, not MCTS inference','Exponent value');ax[0].legend(fontsize=7);ax[0].axhline(0,c='k',lw=.6)
rr=D['reference'][5:];x=np.arange(2)
for j,k in enumerate(['guide','reference']):
 v=np.array([z[k] for z in rr]);lo=np.array([z[k+'_lo'] for z in rr]);hi=np.array([z[k+'_hi'] for z in rr]);ax[1].errorbar(x+(j-.5)*.18,v,yerr=[v-lo,hi-v],fmt='o',capsize=4,label=['Guide implied','3D Ising'][j])
ax[1].scatter(x,[.125,1.75],marker='D',s=28,label='2D Ising exact reference');ax[1].set_xticks(x,['beta_crit/nu','gamma/nu']);basic(ax[1],'Original L28 ratio comparison','Ratio');ax[1].legend(fontsize=8)
for i,stage in enumerate([87,99]):
 rr=[z for z in D['model_rows'] if z['stage']==stage];v=np.sort([z['ratio'] for z in rr]);ax[2].plot(np.arange(1,len(v)+1)/len(v),v,'o-',ms=3,label=f'R{stage}: {sum(z["win"] for z in rr)}/{len(rr)} wins')
ax[2].axhline(1,c='black',ls='--');ax[2].set_yscale('log');basic(ax[2],'Published held-size L21 comparisons','RMSE critical / best noncritical','Fraction of comparisons (sorted)');ax[2].legend(fontsize=8)
fig.suptitle('L28 | Original numeric equality contradicted; replacement universality not identified',fontsize=15,fontweight='bold')
save(fig,'L28','universality_evidence',['guide/reference exponent contrast','ratio comparison','held-size model competition'])
# Q14: six slots, finite quantities not critical exponents.
fig,ax=plt.subplots(2,3,figsize=(13.8,8.7),layout='constrained')
plot76(ax[0,0],'top');basic(ax[0,0],'Actual finite order proxy','Max visit fraction');ax[0,0].legend(fontsize=7,ncol=2)
plot76(ax[0,1],'chi_top');basic(ax[0,1],'Actual fluctuation proxy','B Var(top-prior pair contrast)')
for L in [13,17,21]:
 rr=g76(L);ax[0,2].plot(BT,[z['ratio'] for z in rr],'o-',label=f'L={L}')
ax[0,2].plot(BT,[z['null_ratio'] for z in g76(21)],'k:',label='L21 uniform reference');basic(ax[0,2],'Spatial low/high mode ratio','Dimensionless ratio','Selector beta');ax[0,2].legend(fontsize=8)
notes(ax[1,0],'Physical critical exponents','alpha, beta_crit, gamma, delta, nu, z:\n  NOT IDENTIFIED\n\nNo independent physical T or Tc.\nNo identified correlation length.\nNo calibrated relaxation time.\nNo clipping / fallback exponents.')
for z in D['local_slopes']:
 if z['observable'] not in ['pmax','Fisher']:continue
 ax[1,1].plot(range(4),z['local'],'o-',label=f"{z['observable']}, beta={('10/3' if z['bi']==1 else '16')}")
ax[1,1].set_xticks(range(4),['13–15','15–17','17–19','19–21']);ax[1,1].axhline(0,c='k',lw=.7);basic(ax[1,1],'R99: local finite log slopes','Delta log observable / Delta log L','Adjacent sizes (B=64, arm1, cohort2)');ax[1,1].legend(fontsize=8)
for g,name in enumerate(['g0','g3','Rapfi']):
 rr=[z for z in D['pulse'] if z['family']==g and z['mode']=='total'];ax[1,2].errorbar([z['clock'] for z in rr],[z['excess_mean'] for z in rr],yerr=[z['excess_se'] for z in rr],fmt='o-',label=name,capsize=2)
ax[1,2].axhline(0,c='k',lw=.6);basic(ax[1,2],'R127: delayed response, not relaxation time','Excess discovery / logit','Completed backups');ax[1,2].legend(fontsize=8)
fig.suptitle('Q14 | Critical exponent analysis: measured finite proxies, unidentified physical exponents',fontsize=15,fontweight='bold')
save(fig,'Q14','finite_exponent_diagnostics',['order proxy','fluctuation proxy','spatial proxy','unidentified exponents','local slopes','delayed response'])
# Q15: actual 3D display of finite occupancy curves, no claimed critical collapse.
fig=plt.figure(figsize=(12,9.3),layout='constrained');a=fig.add_subplot(221,projection='3d');ax=[fig.add_subplot(i) for i in [222,223,224]]
curve=rows(S/'DISCOVERY_CURVES129.csv')
for L in LS:
 for bi in range(3):
  rr=[z for z in curve if int(z['L'])==L and int(z['bi'])==bi];rho=np.array([float(z['rho']) for z in rr]);m=np.array([float(z['mean']) for z in rr]);a.plot(rho,np.full(len(rho),L),m,color=colors[bi],label=Bnames[bi] if L==13 else None,lw=1.6)
 rho=np.linspace(0,1,100);a.plot(rho,np.full(len(rho),L),-np.expm1(-rho),'k:',label='Uniform limit' if L==13 else None,alpha=.65)
a.set(xlabel='t / n',ylabel='L',zlabel='K / n',title='Actual prefix curves (R122)');a.set_yticks(LS);a.set_zticks([0,.2,.4,.6]);a.view_init(23,-63);a.legend(fontsize=7,loc='upper left')
for bi in range(3):
 rr=[z for z in D['discovery_cuts'] if z['L']==21 and z['bi']==bi];ax[0].errorbar([z['rho'] for z in rr],[z['residual'] for z in rr],yerr=[z['se'] for z in rr],fmt='o-',capsize=3,color=colors[bi],label=Bnames[bi])
ax[0].axhline(0,c='k',lw=.7);basic(ax[0],'Parameter-free largest-size check','K/n minus exact uniform null','Actual t/n (L21)');ax[0].legend(fontsize=8)
loss=D['loss'];x=[z['exponent'] for z in loss];v=[z['legacy_loss'] for z in loss];shift=[z['shifted_legacy_loss'] for z in loss];ax[1].semilogy(x,np.array(v)/v[0],'o-',label='Legacy loss');ax[1].semilogy(x,np.array(shift)/v[0],'k--',label='Shifted curves, same loss');basic(ax[1],'Q15 objective on actual illustrative curves','Loss / minimum on grid','Trial exponent');ax[1].legend(fontsize=8)
ax[2].bar([1,2,3,4],[1,0,1,2],color='#789ab5');basic(ax[2],'Legacy hyperscaling: imposed residual','|2-d|','Assumed d');ax[2].set_xticks([1,2,3,4]);ax[2].text(.04,.93,'No measured effective dimension.\nUniform allocation collapses without\nspatial coupling.',transform=ax[2].transAxes,va='top',fontsize=10)
fig.suptitle('Q15 | Finite 3D rescaling display, analytic null, and invalid legacy collapse tests',fontsize=15,fontweight='bold')
save(fig,'Q15','three_dimensional_rescaling',['actual 3D prefix display','largest-size exact null','legacy objective failure','hyperscaling circularity'])
# Q31: dimensionless action proxy, entropy, nonphysical support, spatial and response measurements.
fig,ax=plt.subplots(2,3,figsize=(13.8,8.6),layout='constrained')
for bi,beta in [(0,0),(1,10/3),(3,16)]:
 rr=[z for z in D['phase106'] if z['bi']==bi];v=[z['actual']['native_surprisal'] for z in rr];ax[0,0].errorbar([z['L'] for z in rr],[a[0] for a in v],yerr=cierr(v),fmt='o-',label=f'beta={beta:.2g}',capsize=2)
basic(ax[0,0],'R106: path surprisal, not physical action','Negative log p / draw (nat)','L');ax[0,0].legend(fontsize=8)
for j,k in [(1,'normalized_entropy'),(2,'mean_pmax')]:
 for bi in range(3):
  for kind,sty in [('fixed','o-'),('joint','s--')]:
   rr=[z for z in D['budget116'] if z['bi']==bi and z['kind']==kind];v=[z['ci'][k] for z in rr]
   ax[0,j].errorbar([z['L'] for z in rr],[a[0] for a in v],yerr=cierr(v),fmt=sty,color=colors[bi],capsize=2,label=Bnames[bi]+' '+kind)
 basic(ax[0,j],['','R116: occupancy entropy','R116: selector peak, no energy gap'][j],['','H(X) / log n','Time-mean p_max'][j],'L')
 ax[0,j].legend(fontsize=7,ncol=2)
for bi in range(3):
 for mode,sty in [('low','o-'),('high','s--')]:
  rr=[z for z in D['spatial_cov'] if z['beta_index']==bi and z['mode']==mode];ax[1,0].errorbar([z['L'] for z in rr],[z['C_mean'] for z in rr],yerr=[z['C_se'] for z in rr],fmt=sty,color=colors[bi],label=Bnames[bi]+' '+mode,capsize=2)
rr=[z for z in D['spatial_cov'] if z['beta_index']==0 and z['mode']=='low'];ax[1,0].plot([z['L'] for z in rr],[z['C0_mean'] for z in rr],'k:',label='Low fixed null');basic(ax[1,0],'R126: discovery mode variance','Variance / B','L (joint B)');ax[1,0].legend(fontsize=7,ncol=2)
for bi in [1,2]:
 rr=[z for z in D['source116'] if z['bi']==bi];v=[[c[z['fields'].index('source_count')] for c in z['ci']] for z in rr];ax[1,1].errorbar([z['L'] for z in rr],[a[0] for a in v],yerr=cierr(v),fmt='o-',color=colors[bi],label=Bnames[bi],capsize=3)
ax[1,1].axhline(0,c='k',lw=.7);basic(ax[1,1],'R116: actual matched source secant','Count / logit (not physical chi)','L');ax[1,1].legend(fontsize=8)
notes(ax[1,2],'Unidentified physical scaling','S_eff: no calibrated action\nEnergy gap: no defined operator/units\nxi: no identified correlation length\nchi: no physical conjugate field\nUniversal exponents: not admitted\n\nB and L are separate controls.')
fig.suptitle('Q31 | Finite-size and budget scaling: honest operational quantities and missing physical slots',fontsize=15,fontweight='bold')
save(fig,'Q31','operational_finite_size_scaling',['surprisal not action','entropy','selector concentration not gap','spatial variance','source secant','unidentified physical scaling'])
assert len(figs)==6 and {x['items'][0] for x in figs}=={'L07','L17','L28','Q14','Q15','Q31'}
(S/'PLOT_MANIFEST129.json').write_text(json.dumps(dict(status='GENERATED_STRUCTURALLY_CHECKED',count=len(figs),figures=figs,matplotlib=matplotlib.__version__,sources={f:sha(S/f) for f in ['PANEL_DATA129.json','RECONSTRUCTION129.json','DISCOVERY_CURVES129.csv','plot129.py']},visual_qa='PDF render and separate visual inspection to be recorded in audit receipt.'),indent=2,sort_keys=True)+'\n')
print('PLOTS',len(figs),matplotlib.__version__)
