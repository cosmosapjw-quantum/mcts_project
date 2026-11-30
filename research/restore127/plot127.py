from pulse127 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import subprocess
with (S/'PULSE_RESPONSE127.csv').open() as f:rows=list(csv.DictReader(f))
over=read(S/'PULSE_OVERLAP127.json');un=read(S/'UNIFORM127.json');d=np.load(S/'UNIFORM127.npz')
manifest=[];names=['g0','g3','Rapfi'];modes0=['total','source','r1_2','r3_4','r5plus']
def save(fig,name,items):
 p=S/'plots'/f'{name}.png';q=p.with_suffix('.pdf')
 fig.savefig(p,dpi=170,bbox_inches='tight');fig.savefig(q,bbox_inches='tight');plt.close(fig)
 with Image.open(p) as im:im.verify()
 subprocess.run(['pdfinfo',str(q)],check=True,stdout=subprocess.DEVNULL)
 manifest.append(dict(figure=name,items=items,png_sha=sha(p),pdf_sha=sha(q),png_bytes=p.stat().st_size,pdf_bytes=q.stat().st_size))
def select(g,kind,mode):
 return [r for r in rows if int(r['family'])==g and r['kind']==kind and r['mode']==mode]
def col(rr,k):return np.array([float(r[k]) for r in rr])
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,ax=plt.subplots(2,3,figsize=(12,7),layout='constrained')
for g in range(3):
 for j,mode in enumerate(['source','total']):
  for kind,style in [('delayed','o-'),('cumulative','s-')]:
   rr=select(g,kind,mode);x=col(rr,'clock')
   ax[j,g].errorbar(x,col(rr,'direct_mean'),yerr=col(rr,'direct_se'),fmt=style,capsize=2,label=kind+' actual')
   ax[j,g].plot(x,col(rr,'reference_mean'),'--',label=kind+' fixed-law')
  ax[j,g].axhline(0,c='k',lw=.6);ax[j,g].set(title=f'{names[g]}: {mode}',xlabel='Completed backups',ylabel='Novelty / logit');ax[j,g].grid(alpha=.2);ax[j,g].legend(fontsize=7)
fig.suptitle('Pulse at t=32–35: direct allocation and delayed depletion (one block SE)')
save(fig,'pulse_delayed_allocation_null',['L17','Q14','Q15'])
fig,ax=plt.subplots(1,3,figsize=(12,4.4),layout='constrained')
for g in range(3):
 rr=[r for r in rows if int(r['family'])==g and r['kind']=='delayed' and int(r['clock'])==128 and r['mode'] in modes0]
 rr=sorted(rr,key=lambda r:modes0.index(r['mode']));x=np.arange(5)
 ax[g].errorbar(x,col(rr,'excess_mean'),yerr=2.13144955*col(rr,'excess_se'),fmt='ko',capsize=4,label='Actual minus null (t15)')
 for j,k in enumerate(['drift','innovation','initial_noise']):
  ax[g].bar(x+(j-1)*.22,col(rr,k+'_mean'),.22,label=['Adaptive drift','Innovation','Pulse depletion noise'][j],alpha=.72)
 ax[g].axhline(0,c='k',lw=.6);ax[g].set_xticks(x,['Total','Source','r1–2','r3–4','r≥5'],rotation=20);ax[g].set(title=names[g],ylabel='Novelty / logit');ax[g].grid(axis='y',alpha=.2);ax[g].legend(fontsize=7)
fig.suptitle('Delayed spatial response at t=128: exact excess decomposition, pointwise intervals')
save(fig,'pulse_delayed_spatial_feedback',['L07','L17','L28','Q14','Q31'])
fig,ax=plt.subplots(1,3,figsize=(12,4.4),layout='constrained')
for g in range(3):
 rr=[r for r in rows if int(r['family'])==g and r['kind']=='delayed' and int(r['clock'])>36]
 for j,name in enumerate(['LR','score']):
  x=col(rr,'raw_'+name+'_se');y=col(rr,'control_'+name+'_se');ax[g].scatter(x,y,s=15,alpha=.55,label=name)
 lim=max(ax[g].get_xlim()[1],ax[g].get_ylim()[1]);ax[g].plot([0,lim],[0,lim],'k--',lw=.8);ax[g].set(xlim=(0,lim),ylim=(0,lim),xlabel='Raw block SE',ylabel='Controlled block SE',title=names[g]);ax[g].legend(fontsize=8);ax[g].grid(alpha=.2)
fig.suptitle('Analytically integrated reference + postpulse drift: retrospective precision comparison')
save(fig,'pulse_controlled_response_precision',['L17','Q14','Q31'])
fig,ax=plt.subplots(1,3,figsize=(12,4.4),layout='constrained')
k=np.arange(len(d['pmf']));mask=d['pmf']>1e-6
ax[0].plot(k[mask],d['pmf'][mask],label='Exact count DP');ax[0].plot(k[mask],d['sim_pmf'][mask],'.',label='262,144 paths');ax[0].plot(k[mask],d['categorical_pmf'][mask],':',label='4,096 categorical')
ax[0].set(xlabel='Distinct sites',ylabel='PMF',title='n=415, B=412');ax[0].legend(fontsize=7)
x=d['cohort_stats'];obs=d['observed_stats']
for j in range(2):
 a=ax[j+1];a.hist(x[:,j],bins=80,density=True,alpha=.7);a.axvline(obs[j],color='crimson',ls='--',label=f"Historical, tail={un['marginal_lower_tails'][j]['frequency']:.3f}")
 a.set(xlabel=['Mean M1²−A1','Mean (M2²−A2)/B'][j],ylabel='Density',title='16-path cohort null');a.legend(fontsize=8)
for a in ax:a.grid(alpha=.2)
fig.suptitle('Independent uniform-allocation calibration; retrospective thresholds, not confirmatory p-values')
save(fig,'uniform_residual_calibration',['L07','L28','Q14','Q31'])
dump(S/'PLOT_MANIFEST127.json',dict(status='GENERATED_STRUCTURALLY_CHECKED',count=len(manifest),figures=manifest,sources={f:sha(S/f) for f in ['PULSE_RESPONSE127.csv','PULSE_OVERLAP127.json','UNIFORM127.npz','UNIFORM127.json','AUDIT127.json','plot127.py']},visual_qa='PNG decode and PDF parse checked; independent visual review not run.'))
print('PLOTS',len(manifest),flush=True)
