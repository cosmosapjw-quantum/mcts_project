from acquire124 import S,R,read,sha,dump
import numpy as np,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import subprocess
def rows(p):
 with (S/p).open() as f:return list(csv.DictReader(f))
c=rows('CONTROL_CASES124.csv');e=read(S/'EVALUATION124.json');a=read(S/'AUDIT124.json');p=np.load(S/'CONTROL_PMFS124.npz')
manifest=[]
def save(fig,name,items):
 p0=S/'plots'/f'{name}.png';q=p0.with_suffix('.pdf');fig.savefig(p0,dpi=170,bbox_inches='tight');fig.savefig(q,bbox_inches='tight');plt.close(fig)
 with Image.open(p0) as im:im.verify()
 subprocess.run(['pdfinfo',str(q)],check=True,stdout=subprocess.DEVNULL)
 manifest.append(dict(figure=name,items=items,png_sha=sha(p0),pdf_sha=sha(q),png_bytes=p0.stat().st_size,pdf_bytes=q.stat().st_size))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,ax=plt.subplots(1,2,figsize=(10.5,4.3),layout='constrained')
for j,f in enumerate([.25,.5]):
 for alpha in [.5,1.,1.5]:
  rr=[r for r in c if float(r['f'])==f and float(r['alpha'])==alpha and r['width']=='1']
  ax[j].plot([int(r['n']) for r in rr],[float(r['scaled_mean']) for r in rr],'o-',label=f'alpha={alpha}')
 ax[j].axhline(float(rr[0]['mesoscopic_limit']),color='black',ls='--',label='derived limit')
 ax[j].set(xscale='log',xlabel='Legal actions n',ylabel='Mean K / n^(1-alpha/2)',title=f'Positive type fraction {f}')
 ax[j].legend(fontsize=8);ax[j].grid(alpha=.2)
fig.suptitle('Two-type adaptive discovery: exact sequential finite distributions')
save(fig,'two_type_mesoscopic_scaling',['L07','L28','Q14'])
fig,ax=plt.subplots(2,2,figsize=(10.5,7.4),layout='constrained')
for j,f in enumerate([.25,.5]):
 omega=2*f/(1+f);k=np.arange(1,17);label=int(f*100)
 rr=[r for r in c if float(r['f'])==f and float(r['alpha'])==2. and r['width']=='1']
 for r in rr:
  q=p[r['key']];ax[0,j].plot(k,q[k],'o-',ms=3,label='n='+r['n'])
 q=p[f'limit_f{label}'];ax[0,j].plot(k,q[k],'k--',label='critical CTMC')
 ax[0,j].set(title=f'Critical, f={f}',xlabel='Distinct discoveries',ylabel='PMF');ax[0,j].legend(fontsize=7);ax[0,j].grid(alpha=.2)
 for width,ls in [(1,'-'),(4,'--')]:
  rr=[r for r in c if float(r['f'])==f and float(r['alpha'])==2.5 and int(r['width'])==width]
  ax[1,j].plot([int(r['n']) for r in rr],[float(r['supercritical_tv']) for r in rr],'o'+ls,label=f'width {width}')
 ax[1,j].set(xscale='log',yscale='log',xlabel='Legal actions n',ylabel='TV to sequential geometric law',title=f'Supercritical alpha=2.5, f={f}')
 ax[1,j].legend(fontsize=8);ax[1,j].grid(alpha=.2)
fig.suptitle('Random initial condition and residual supercritical discovery; wave comparisons finite only')
save(fig,'two_type_critical_geometric',['L07','L17','Q14','Q15'])
marks=rows('FIRST_MARKS124.csv');fig,ax=plt.subplots(1,3,figsize=(12,4),layout='constrained')
for j,k0 in enumerate(['empirical_mean','field_mean']):
 for bi in [1,2]:
  rr=[r for r in marks if int(r['beta_index'])==bi]
  ax[j].scatter([float(r['observed']) for r in rr],[float(r[k0]) for r in rr],s=10,alpha=.32,label=['','10/3','log n'][bi])
 ax[j].plot([-1,1],[-1,1],'k--',lw=.8);ax[j].set(xlim=(-1.04,1.04),ylim=(-1.04,1.04),xlabel='Observed native first mark',ylabel='Prediction',title=['R123 empirical','R124 pre-outcome field'][j]);ax[j].legend(fontsize=8)
mg=[g for g in e['mark_groups'] if g['subset']=='all_first'];x=np.arange(2)
for j,name in enumerate(['empirical_mse','field_mse']):
 ax[2].bar(x+(.32*j-.16),[g['metrics'][name]['mean'] for g in mg],.32,yerr=[g['metrics'][name]['se'] for g in mg],capsize=3,label=['Empirical','Field'][j])
ax[2].set_xticks(x,['10/3','log n']);ax[2].set(ylabel='First-mark MSE',xlabel='beta',title='Equal geometry means, 1 SE');ax[2].legend(fontsize=8);ax[2].grid(axis='y',alpha=.2)
fig.suptitle('Four fresh roots; action-specific independent evaluation before native outcomes')
save(fig,'independent_first_mark_field',['L17','Q14','Q31'])
gs=[g for g in e['groups'] if g['horizon']>1];labs=[('10/3' if g['beta_index']==1 else 'log n')+', h='+str(g['horizon']) for g in gs];x=np.arange(4)
fig,ax=plt.subplots(1,2,figsize=(10.5,4.5),layout='constrained')
for j,k in enumerate(['base','empirical','field']):
 ax[0].bar(x+(j-1)*.23,[g['metrics'][k+'_bias']['mean'] for g in gs],.23,yerr=[g['metrics'][k+'_bias']['se'] for g in gs],capsize=2,label=['Frozen','Empirical','Field'][j])
ax[0].axhline(.05,c='gray',ls=':');ax[0].axhline(-.05,c='gray',ls=':');ax[0].set_ylabel('Signed discovery error / draws');ax[0].legend(fontsize=8)
for j,k in enumerate(['delta_base','delta_empirical']):
 ax[1].errorbar(x+(.12 if j else -.12),[g['metrics'][k]['mean'] for g in gs],yerr=[3.1824463*g['metrics'][k]['se']+2*g['mc_'+('base' if j==0 else 'empirical')+'_se'] for g in gs],fmt='o',capsize=3,label=['Field - frozen','Field - empirical'][j])
ax[1].set_ylabel('Paired log loss difference (nat)');ax[1].legend(fontsize=8)
for aa in ax:aa.axhline(0,c='black',lw=.7);aa.set_xticks(x,labs,rotation=20);aa.grid(axis='y',alpha=.2)
fig.suptitle('Prospective finite forecast: signed bias (1 SE) and paired score (nominal t3 + MC)')
save(fig,'first_mark_forecast_gate',['L07','Q14','Q15','Q31'])
dump(S/'PLOT_MANIFEST124.json',dict(status='GENERATED_STRUCTURALLY_CHECKED',count=4,figures=manifest,sources={k:sha(S/k) for k in ['CONTROL_CASES124.csv','CONTROL_PMFS124.npz','FIRST_MARKS124.csv','EVALUATION124.json','AUDIT124.json','plot124.py']},visual_qa='PNG decode and PDF parse checked; independent visual review not run.'))
print('PLOTS',len(manifest),flush=True)
