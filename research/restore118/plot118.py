from pathlib import Path
import json,csv,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
S=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
d=json.loads((S/'SUMMARY118.json').read_text());r=list(csv.DictReader((S/'ROWS118.csv').open()));ss=d['groups']
manifest=[]
def save(fig,n):
    fig.tight_layout()
    a=S/'plots'/f'{n}.png';b=S/'plots'/f'{n}.pdf'
    fig.savefig(a,dpi=170);fig.savefig(b);plt.close(fig)
    manifest.append(dict(figure=n,ids=['L37','Q10'],png_sha=sha(a),pdf_sha=sha(b),png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
fig,ax=plt.subplots(2,2,figsize=(9.2,6.4),sharex=True,sharey=True)
for g in range(2):
 for j,t in enumerate((16,64)):
    z=[x for x in ss if x['family']==g and x['clock']==t and x['b']<16]
    for k,label in [('tv_frozen','Frozen'),('tv_plugin','Mean logit'),('tv_annealed','Mean weights'),('tv_corrected','Covariance correction'),('tv_iid_first_annealed','First mark only')]:
        ax[g,j].plot([x['b'] for x in z],[max(x[k],1e-8) for x in z],marker='o',label=label)
    ax[g,j].set_xscale('log',base=2);ax[g,j].set_yscale('log');ax[g,j].set_title(f'g{3*g}, clock {t}');ax[g,j].grid(alpha=.2);ax[g,j].set_xticks([1,2,4,8],labels=['1','2','4','8'])
    if j==0:ax[g,j].set_ylabel('Mean TV to predictive law')
    if g==1:ax[g,j].set_xlabel('Block width')
ax[0,0].legend(fontsize=7);fig.suptitle('One-wave conditional prediction');save(fig,'forecast_tv_by_scale')
z=[x for x in r if x['b']=='1'];fig,ax=plt.subplots(figsize=(6.5,4.7))
for k,l,label in [('bound_annealed','tv_annealed','Mean weights'),('bound_corrected','tv_corrected','Covariance correction')]:
    ax.scatter([float(x[k]) for x in z],[float(x[l]) for x in z],s=20,alpha=.75,label=label)
lo=1e-6;hi=.25;ax.plot([lo,hi],[lo,hi],ls='--',color='black',label='Certified upper bound')
ax.set(xscale='log',yscale='log',xlabel='TV certificate',ylabel='Actual TV to exact conditional mean',title='Finite-state normalization error');ax.legend();ax.grid(alpha=.2);save(fig,'normalization_certificates')
fig,ax=plt.subplots(figsize=(8,4.6));groups=[x for x in ss if x['b']==1];xx=np.arange(4)
for j,(k,label) in enumerate([('realized_frozen_tv','Frozen'),('realized_exact_mean_tv','Exact mean'),('realized_chosen_tv','Certified forecast')]):
 ax.bar(xx+(j-1)*.24,[x[k] for x in groups],.24,label=label)
ax.set_xticks(xx,[f"g{3*x['family']} / t={x['clock']}" for x in groups]);ax.set_ylabel('Mean TV to realized next law');ax.set_title('Predictive mean is not an individual realized wave');ax.legend();ax.grid(axis='y',alpha=.2);save(fig,'realized_forecast_risk')
fig,ax=plt.subplots(figsize=(7.3,4.6))
for g in (0,1):
 for t in (16,64):
    rr=[x for x in r if int(x['family'])==g and int(x['clock'])==t]
    ax.plot([1,2,4,8,16],[np.mean([float(x['table_values'])/float(x['micro_weights']) for x in rr if int(x['b'])==b]) for b in (1,2,4,8,16)],marker='o',label=f'g{3*g}, t={t}')
ax.axhline(1,color='black',ls='--');ax.set_xscale('log',base=2);ax.set_xticks([1,2,4,8,16],labels=['1','2','4','8','16']);ax.set(xlabel='Block width',ylabel='Moment-table scalars / micro weight scalars',title='Conditional moment representation size (not runtime)');ax.legend();ax.grid(alpha=.2);save(fig,'block_moment_compression')
(S/'PLOT_MANIFEST118.json').write_text(json.dumps({'figures':manifest,'animations':[],'sources':{k:sha(S/k) for k in ['SUMMARY118.json','ROWS118.csv','INDEPENDENT118.json','CUMULANT118.csv']}},indent=2)+'\n')
print('PLOT_PAIRS',len(manifest))
