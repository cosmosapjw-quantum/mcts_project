from pathlib import Path
import json,csv,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import expit
S=Path(__file__).resolve().parent
def read(f):return json.load(open(S/f))
def rows(f):return list(csv.DictReader(open(S/f)))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=[]
def save(fig,n,ids):
 fig.tight_layout();p=S/'plots'/f'{n}.png';q=p.with_suffix('.pdf');fig.savefig(p,dpi=170);fig.savefig(q);plt.close(fig);manifest.append(dict(figure=n,ids=ids,png_sha=sha(p),pdf_sha=sha(q),png_bytes=p.stat().st_size,pdf_bytes=q.stat().st_size))
c=read('CALIBRATION121.json');fig,ax=plt.subplots(1,2,figsize=(10,4.3))
m=np.load(S/'ENERGY_METER121.npz');x=m['delta_lambda'];y=m['work'];x0=np.unique(x)
ax[0].errorbar(x0,[y[x==a].mean() for a in x0],yerr=[y[x==a].std(ddof=1)/np.sqrt((x==a).sum()) for a in x0],fmt='o',label='Independent meter')
z=np.linspace(0,1.05,100);ax[0].plot(z,-c['energy_star_estimate']*z,label='Fitted scale');ax[0].set(xlabel='Clamped control displacement',ylabel='Work (declared energy units)',title='Software energy calibration');ax[0].legend();ax[0].grid(alpha=.2)
g=np.linspace(-1.6,1.6,160)
for j,(name,b) in enumerate(zip(['hot','single','cold'],c['baths'])):
 ax[1].plot(g,expit(-g*b['estimate']),label=name);co=ax[1].lines[-1].get_color()
 ax[1].scatter(c['gaps'],np.array(b['calibration_counts'])/c['shots_per_gap'],s=15,color=co)
 ax[1].scatter(c['heldout_gaps'],np.array(b['heldout_counts'])/c['shots_per_gap'],marker='x',s=35,color=co)
ax[1].set(xlabel='Independent energy-gap standard',ylabel='Excited-state probability',title='Calibration dots; heldout crosses');ax[1].legend();ax[1].grid(alpha=.2);save(fig,'independent_software_calibration',['Q06','Q19','Q20'])
r=rows('CONTROLS121.csv');fig,ax=plt.subplots(1,2,figsize=(10,4.3))
for name in ['source_pair','source_prior']:
 a=[v for v in r if v['pair']==name];ax[0].scatter([float(v['gap']) for v in a],[float(v['hot_fraction']) for v in a],s=9,alpha=.4,label=name)
ax[0].set(xlabel='Declared energy gap',ylabel='Required hot-channel fraction',title='Same visible law requires retuned mixing');ax[0].legend();ax[0].grid(alpha=.2)
ls=[-.6,-.3,0,.3,.6];v=[[float(r0['fixed_error']) for r0 in r if float(r0['lambda_'])==l] for l in ls]
ax[1].boxplot(v,labels=[str(l) for l in ls],showfliers=True);ax[1].set(xlabel='Control field',ylabel='Absolute visible probability error',title='Fixed baseline mixture fails under control');ax[1].grid(alpha=.2);save(fig,'reservoir_mixing_identifiability',['Q06','Q19'])
r=rows('PROTOCOLS121.csv');fig,ax=plt.subplots(1,2,figsize=(10,4.5))
for j,name in enumerate(['open','cycle']):
 a=[v for v in r if v['protocol']==name];x=np.array([float(v['mean_entropy_visible']) for v in a]);y=np.array([float(v['mean_entropy_full']) for v in a]);ax[0].scatter(x,y,s=15,alpha=.6,label=name)
x=np.linspace(0,1.5,100);ax[0].plot(x,x,'k--',label='no hidden entropy');ax[0].set(xlabel='Visible dissipation (nat)',ylabel='Reservoir-labelled dissipation (nat)',title='Identical visible work, hidden dissipation');ax[0].legend();ax[0].grid(alpha=.2)
q=read('SUMMARY121.json')['groups'];x=np.arange(2);ax[1].bar(x-.18,[v['mean_heat_hot'] for v in q],.36,label='Hot heat into system');ax[1].bar(x+.18,[v['mean_heat_cold'] for v in q],.36,label='Cold heat into system');ax[1].axhline(0,color='black',lw=.8);ax[1].set_xticks(x,['open','cycle']);ax[1].set_ylabel('Mean heat (declared energy units)');ax[1].legend(fontsize=8);ax[1].grid(alpha=.2);save(fig,'visible_vs_resolved_thermodynamics',['Q06','Q19','Q20'])
fig,ax=plt.subplots(1,2,figsize=(10,4.4))
for name in ['open','cycle']:
 a=[v for v in r if v['protocol']==name]
 for k,ls0 in [('sample_J_F_ESS','-'),('sample_full_F_ESS','--')]:
  x=np.sort([float(v[k])/4096 for v in a]);ax[0].step(x,np.arange(1,len(x)+1)/len(x),where='post',ls=ls0,label=f'{name} {k.replace("sample_","").replace("_F_ESS","")}')
ax[0].set(xlabel='Sample ESS / N',ylabel='Empirical CDF',title='Work-only versus full entropy estimator');ax[0].set_xscale('log');ax[0].legend(fontsize=8);ax[0].grid(alpha=.2)
x=np.arange(2);ax[1].bar(x-.18,[v['sample_J_F_2se']/96 for v in q],.36,label='Work only');ax[1].bar(x+.18,[v['sample_full_F_2se']/96 for v in q],.36,label='Full entropy');ax[1].set_xticks(x,['open','cycle']);ax[1].set_ylim(0,1.05);ax[1].set_ylabel('Fraction within 2 sample SE of 1');ax[1].set_title('Finite sampling failures retained');ax[1].legend();ax[1].grid(alpha=.2);save(fig,'work_entropy_sampling_overlap',['Q19','Q20'])
(S/'PLOT_MANIFEST121.json').write_text(json.dumps(dict(figures=manifest,animations=[],sources={k:sha(S/k) for k in ['CALIBRATION121.json','ENERGY_METER121.npz','CONTROLS121.csv','PROTOCOLS121.csv','SUMMARY121.json','AUDIT121.json']}),indent=2)+'\n')
print('PLOTS',len(manifest))
