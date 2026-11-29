from pathlib import Path
import json,csv,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
S=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
summary=json.load(open(S/'SUMMARY119.json'));ind=json.load(open(S/'INDEPENDENT119.json'));a=json.load(open(S/'ACQUISITION119.json'))
def rows(f):
 with open(S/f) as h:return list(csv.DictReader(h))
manifest=[]
def save(fig,n):
 fig.tight_layout();p=S/'plots'/f'{n}.png';q=p.with_suffix('.pdf');fig.savefig(p,dpi=170);fig.savefig(q);plt.close(fig)
 manifest.append(dict(figure=n,ids=['L37','Q10'],png_sha=sha(p),pdf_sha=sha(q),png_bytes=p.stat().st_size,pdf_bytes=q.stat().st_size))
names=['freeze','shift','table','memory']
fig,ax=plt.subplots(1,2,figsize=(9.4,4.3));r=summary['overall'];x=np.arange(4)
ax[0].bar(x,[z['mean_tv'] for z in r]);ax[0].set_yscale('log');ax[0].axhline(.01,ls='--',color='black',label='Mean gate');ax[0].set_ylabel('Mean two-wave selector TV');ax[0].legend()
ax[1].bar(x,[z['max_tv'] for z in r]);ax[1].axhline(.05,ls='--',color='black',label='Worst-case sample gate');ax[1].set_ylabel('Maximum sampled TV');ax[1].legend()
for aa in ax:aa.set_xticks(x,names);aa.grid(axis='y',alpha=.2)
fig.suptitle('Heldout native-state conditional two-wave prediction');save(fig,'two_wave_model_comparison')
rr=rows('MC119.csv');fig,ax=plt.subplots(1,2,figsize=(10,4.4))
for i,t in enumerate([16,64]):
 for n in names:
  v=np.sort([float(z['tv']) for z in rr if int(z['clock'])==t and z['model']==n]);x=np.arange(1,len(v)+1)/len(v);ax[i].step(v,x,where='post',label=n)
 ax[i].set_title(f'Root clock {t}');ax[i].set_xscale('symlog',linthresh=1e-6);ax[i].set_xlabel('Two-wave selector TV');ax[i].set_ylabel('Empirical CDF');ax[i].legend();ax[i].grid(alpha=.2)
save(fig,'conditional_error_cdf')
fig,ax=plt.subplots(1,2,figsize=(10,4.6));r=ind['groups'];x=np.arange(4);w=.24
for j,(k,l) in enumerate([('mean_return_prob','Revisit touched branch'),('mean_rank_change_event','Rank discrepancy event'),('empirical_rank_change','Sample discrepancy')]):
 ax[0].bar(x+(j-1)*w,[z[k] for z in r],w,label=l)
ax[0].set_ylabel('Probability');ax[0].legend(fontsize=8)
for j,(k,l) in enumerate([('mean_selector_tv','Actual TV'),('mean_min_bound','Local bound')]):
 ax[1].bar(x+(j-.5)*.34,[z[k] for z in r],.34,label=l)
ax[1].set_yscale('log');ax[1].set_ylabel('Mean selector TV / bound');ax[1].legend()
for aa in ax:aa.set_xticks(x,names);aa.grid(axis='y',alpha=.2)
fig.suptitle('Local response mismatch versus normalized probability error');save(fig,'localized_error_mechanism')
rr=rows('FIBERS119.csv');fig,ax=plt.subplots(1,2,figsize=(10,4.2),sharey=True)
for j,k in enumerate(['table_distance','history_distance']):
 for fam in [0,1]:
  r=[z for z in rr if int(z['family'])==fam];ax[j].scatter([float(z[k]) for z in r],[float(z['response_gap']) for z in r],s=5,alpha=.28,label=f'g{3*fam}')
 ax[j].set_xscale('symlog',linthresh=.01);ax[j].set_xlabel('Standardized feature distance');ax[j].set_title(['Local profile','Profile + memory'][j]);ax[j].set_ylabel('Max successor rank-mark gap');ax[j].grid(alpha=.2);ax[j].legend()
fig.suptitle('Matched-geometry approximate fibers (not exact collisions)');save(fig,'conditional_fiber_diagnostics')
(S/'PLOT_MANIFEST119.json').write_text(json.dumps(dict(figures=manifest,animations=[],sources={n:sha(S/n) for n in ['SUMMARY119.json','ACQUISITION119.json','INDEPENDENT119.json','MC119.csv','STATE_RESULTS119.csv','FIBERS119.csv','LOCAL_BOUNDS119.csv']}),indent=2)+'\n')
print('PLOTS',len(manifest))
