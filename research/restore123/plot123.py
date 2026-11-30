from common123 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import subprocess
e=read(S/'EVALUATION123.json');f=read(S/'FORECAST_RECEIPT123.json');a=read(S/'AUDIT123.json')
groups=e['groups'];p=read(S/'PREFIXES123.json');d=np.load(S/'FORECAST123.npz')
figs=[]
def save(fig,name,items):
    png=S/'plots'/f'{name}.png';pdf=png.with_suffix('.pdf');fig.savefig(png,dpi=170,bbox_inches='tight');fig.savefig(pdf,bbox_inches='tight');plt.close(fig)
    with Image.open(png) as im:im.verify()
    subprocess.run(['pdfinfo',str(pdf)],check=True,stdout=subprocess.DEVNULL)
    figs.append(dict(figure=name,items=items,png_sha=sha(png),pdf_sha=sha(pdf),png_bytes=png.stat().st_size,pdf_bytes=pdf.stat().st_size))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
rr=[g for g in groups if g['beta_index'] and g['horizon']>1]
labels=['10/3, h=2','10/3, h=4','log n, h=2','log n, h=4'];x=np.arange(4)
fig,ax=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
for j,k in enumerate(['base_bias','bias']):
    ax[0].bar(x+(j-.5)*.32,[g['metrics'][k]['mean'] for g in rr],.32,yerr=[g['tcrit']*g['metrics'][k]['se'] for g in rr],label=['Frozen','Candidate'][j],capsize=3)
ax[0].axhline(.05,ls=':',c='gray');ax[0].axhline(-.05,ls=':',c='gray');ax[0].axhline(0,c='black',lw=.7);ax[0].set_ylabel('Signed error / forecast draws');ax[0].legend()
ax[1].errorbar(x,[g['metrics']['delta_logloss']['mean'] for g in rr],yerr=[g['tcrit']*g['metrics']['delta_logloss']['se']+2*g['mc_logloss_se'] for g in rr],fmt='o',capsize=4)
ax[1].axhline(0,c='black',lw=.7);ax[1].set_ylabel('Candidate minus frozen log loss (nat)')
for aa in ax:aa.set_xticks(x,labels,rotation=24);aa.grid(axis='y',alpha=.2)
fig.suptitle('Retrospective heldout: four geometry blocks; pointwise t3 intervals')
save(fig,'heterogeneous_forecast_gate',['L07','Q14','Q15'])
fig,ax=plt.subplots(2,2,figsize=(10,7),layout='constrained')
for i,b in enumerate([1,2]):
    for j,h in enumerate([2,4]):
        rows=[g for g in e['size_groups'] if g['beta_index']==b and g['horizon']==h]
        for k,ls in [('bias','-'),('base_bias','--')]:
            ax[i,j].errorbar([g['L'] for g in rows],[g['metrics'][k]['mean'] for g in rows],yerr=[g['metrics'][k]['se'] for g in rows],fmt='o'+ls,label=k.replace('base_bias','Frozen').replace('bias','Candidate'))
        ax[i,j].axhline(.05,c='gray',ls=':');ax[i,j].axhline(-.05,c='gray',ls=':');ax[i,j].set(xlabel='Board side L',ylabel='Bias / draws',title=f"beta={'10/3' if b==1 else 'log n'}, h={h}");ax[i,j].legend(fontsize=8);ax[i,j].grid(alpha=.2)
fig.suptitle('Size-resolved finite forecasts (1 geometry-block SE; not scaling exponents)')
save(fig,'forecast_size_breakdown',['L07','L28','Q14','Q31'])
fig,ax=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
mg=e['mark_groups'];xx=np.arange(len(mg));lbl=[f"{['0','10/3','log n'][g['beta_index']]}\n{'new' if g['novelty'] else 'revisit'}" for g in mg]
for j,(key,other) in enumerate([('observed','expected'),('negative','expected_negative')]):
    for k,name in [(key,'Observed'),(other,'Empirical kernel')]:
        ax[j].bar(xx+(-.17 if k==key else .17),[g['metrics'][k]['mean'] for g in mg],.34,yerr=[g['metrics'][k]['se'] for g in mg],capsize=2,label=name)
    ax[j].set_xticks(xx,lbl);ax[j].legend();ax[j].grid(axis='y',alpha=.2)
ax[0].set_ylabel('Mean signed mark');ax[1].set_ylabel('Negative mark fraction')
fig.suptitle('Teacher-forced diagnostic only: realized native pre-wave state; 1 block SE')
save(fig,'mark_sector_diagnostics',['L17','Q14','Q31'])
fig,ax=plt.subplots(2,2,figsize=(10,7),layout='constrained')
val=np.array([z['core'] in R['validation_cores'] for z in p]);b=np.array([z['beta_index'] for z in p]);sel=val&(b>0)
for j,h in enumerate([2,4]):
    for bi in [1,2]:
        q=val&(b==bi);j0=R['horizons'].index(h);k=np.arange(17)
        ax[0,j].plot(k,d['baseline'][q,j0].mean(0),ls='--',label=f"Frozen {bi}")
        ax[0,j].plot(k,d['candidate'][q,j0].mean(0),ls='-',label=f"Candidate {bi}")
    ax[0,j].set(xlabel='New distinct actions',ylabel='Mean forecast mass',title=f'{h} waves');ax[0,j].legend(fontsize=8);ax[0,j].grid(alpha=.2)
hist=d['hist'][sel]/R['particles_per_batch'];tv=.5*abs(hist[:,0]-hist[:,1]).sum(-1)
ax[1,0].boxplot([tv[:,i] for i in range(3)],labels=['1','2','4']);ax[1,0].set(xlabel='Waves',ylabel='TV between independent batches',title='Particle sampling sensitivity')
fallback=np.array(f['fallback_counts']);ax[1,1].bar(np.arange(6),fallback/fallback.sum());ax[1,1].set(xlabel='Registered fallback level',ylabel='Simulated mark fraction',title='Training-pool fallback usage')
fig.suptitle('Distribution diagnostics; full-law mixture averages do not certify native closure')
save(fig,'forecast_pmf_sampling',['L28','Q15','Q31'])
dump(S/'PLOT_MANIFEST123.json',dict(status='GENERATED_STRUCTURALLY_CHECKED',count=4,figures=figs,sources={k:sha(S/k) for k in ['EVALUATION123.json','FORECAST123.npz','FORECAST_RECEIPT123.json','AUDIT123.json','plot123.py']},visual_qa='PNG decode and PDF parse done; independent visual review not run.'))
print('PLOTS',len(figs),flush=True)
