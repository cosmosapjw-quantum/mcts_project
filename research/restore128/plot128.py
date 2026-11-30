from common128 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import subprocess
E=read(S/'EVALUATION128.json');F=np.load(S/'FIELD128.npz');d=np.load(S/'PREDICT128.npz');manifest=[]
names=['Base','Near swap','Remote swap','90 deg rotation']
def save(fig,name,items):
 p=S/'plots'/f'{name}.png';q=p.with_suffix('.pdf');fig.savefig(p,dpi=170,bbox_inches='tight');fig.savefig(q,bbox_inches='tight');plt.close(fig)
 with Image.open(p) as im:im.verify()
 subprocess.run(['pdfinfo',str(q)],check=True,stdout=subprocess.DEVNULL)
 manifest.append(dict(figure=name,items=items,png_sha=sha(p),pdf_sha=sha(q),png_bytes=p.stat().st_size,pdf_bytes=q.stat().st_size))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,ax=plt.subplots(2,3,figsize=(11,7),layout='constrained');g=0;c=R['cores'][g];leg0=leg(g,0)
for j,arm in enumerate([1,2,3]):
 ax0=ax[0,j];a=np.full(169,np.nan);a[leg0]=F['marks'][g,arm].mean(1)-F['marks'][g,0].mean(1)
 im=ax0.imshow(a.reshape(13,13),vmin=-2,vmax=2,cmap='coolwarm',origin='upper')
 for t,b in enumerate(c['arms'][0]):y,x=divmod(b,13);ax0.scatter(x,y,c='black' if t%2==0 else 'white',edgecolors='black',s=30)
 if arm!=3:
  for b in [c['anchor'],c['near' if arm==1 else 'remote']]:y,x=divmod(b,13);ax0.scatter(x,y,s=100,facecolors='none',edgecolors='gold',linewidths=1.5)
 ax0.set(title=names[arm],xlabel='x',ylabel='y')
 a=np.full(169,np.nan);a[leg0]=d['obs'][g,arm,1,:159]-d['obs'][g,0,1,:159];lim=.035
 im1=ax[1,j].imshow(a.reshape(13,13),vmin=-lim,vmax=lim,cmap='coolwarm')
 ax[1,j].set(xlabel='x',ylabel='y',title='Second-draw law difference')
fig.colorbar(im,ax=ax[0,:].tolist(),shrink=.75,label='Signed mark change');fig.colorbar(im1,ax=ax[1,:].tolist(),shrink=.75,label='Probability difference (color clipped)')
fig.suptitle('Core 0, same legal support; rotated coordinates pulled back. Two independent field samples/site.')
save(fig,'geometry_mark_and_selector_fields',['L17','L28','Q14','Q31'])
fig,ax=plt.subplots(1,2,figsize=(10.5,4.5),layout='constrained')
x=np.arange(3)
for arm in [1,2,3]:
 rr=[z for z in E['ring_groups'] if z['arm']==arm and z['ring']!='all'];order={'r1_2':0,'r3_4':1,'r5plus':2};rr=sorted(rr,key=lambda z:order[z['ring']]);m=[r['metrics']['cross_energy'] for r in rr]
 ax[0].errorbar(x+(arm-2)*.08,[z['mean'] for z in m],yerr=[z['se'] for z in m],fmt='o-',capsize=3,label=names[arm])
ax[0].axhline(0,c='k',lw=.6);ax[0].set_xticks(x,['1–2','3–4','≥5']);ax[0].set(xlabel='Distance to swapped sites',ylabel='Split-product mean square',title='Noise-debiased field contrast');ax[0].legend(fontsize=8)
for j,k in enumerate(['prior_tv','second_tv']):
 rr=[z for z in E['contrast_groups'] if z['beta_index']==2]
 ax[1].bar(x+(j-.5)*.32,[z['metrics'][k]['mean'] for z in rr],.32,yerr=[z['metrics'][k]['se'] for z in rr],capsize=3,label=['Prior','Second draw (log n)'][j])
ax[1].set_xticks(x,[names[i] for i in [1,2,3]],rotation=15);ax[1].set(ylabel='TV distance',title='Aligned distribution contrast');ax[1].legend(fontsize=8)
for a in ax:a.grid(alpha=.2)
fig.suptitle('Eight matched geometry blocks; one block SE; ring sizes differ across interventions')
save(fig,'geometry_spatial_contrast',['L07','L17','Q14','Q31'])
fig,ax=plt.subplots(1,3,figsize=(12,4.4),layout='constrained')
rr=[z for z in E['groups'] if z['arm'] in [1,2]];xx=np.arange(4);labels=[names[z['arm']].split()[0]+', '+('10/3' if z['beta_index']==1 else 'log n') for z in rr]
for j,(key,base) in enumerate([('field_L2','zero_L2'),('field_logloss','zero_logloss'),('mark_mse','mark_zero_mse')]):
 for l,k in enumerate([base,key]):
  m=[z['metrics'][k] for z in rr];ax[j].bar(xx+(l-.5)*.32,[z['mean'] for z in m],.32,yerr=[z['se'] for z in m],capsize=2,label=['Zero mark','Field'][l])
 ax[j].set_xticks(xx,labels,rotation=25);ax[j].set(ylabel=['Squared L2','Log loss (nat)','Mark MSE'][j],title=['Conditional selector','Observed second choice','First-ever mark'][j]);ax[j].legend(fontsize=8);ax[j].grid(axis='y',alpha=.2)
fig.suptitle('Pre-outcome field versus zero-mark comparator; finite 4/4, robust 0/4')
save(fig,'first_update_predictive_transfer',['L07','Q14','Q15'])
fig,ax=plt.subplots(1,2,figsize=(10.5,4.5),layout='constrained');rr=E['contrast_groups'];xx=np.arange(6);lab=[names[z['arm']].split()[0]+', '+('10/3' if z['beta_index']==1 else 'log n') for z in rr]
for j,k in enumerate(['K2_prior','K2_mark']):
 ax[0].bar(xx+(j-.5)*.29,[z['metrics'][k]['mean'] for z in rr],.29,label=['Prior component','Mark component'][j])
ax[0].errorbar(xx,[z['metrics']['K2_difference']['mean'] for z in rr],yerr=[z['metrics']['K2_difference']['se'] for z in rr],fmt='ko',capsize=3,label='Sum (1 SE)')
for j,k in enumerate(['K80_D','K80_M']):
 ax[1].bar(xx+(j-.5)*.29,[z['metrics'][k]['mean'] for z in rr],.29,label=['Adaptive drift','Innovation'][j])
ax[1].errorbar(xx,[z['metrics']['K80_difference']['mean'] for z in rr],yerr=[z['metrics']['K80_difference']['se'] for z in rr],fmt='ko',capsize=3,label='Total (1 SE)')
for a in ax:a.axhline(0,c='k',lw=.6);a.set_xticks(xx,lab,rotation=27);a.legend(fontsize=7);a.grid(axis='y',alpha=.2)
ax[0].set(title='Two draws: hybrid attribution',ylabel='Expected discovery difference');ax[1].set(title='Native B=80: fixed-null decomposition',ylabel='Observed discovery difference')
fig.suptitle('Different horizons and different decompositions; no multi-wave closure claim')
save(fig,'geometry_discovery_attribution',['L07','L17','L28','Q15','Q31'])
dump(S/'PLOT_MANIFEST128.json',dict(status='GENERATED_STRUCTURALLY_CHECKED',count=len(manifest),figures=manifest,sources={k:sha(S/k) for k in ['EVALUATION128.json','FIELD128.npz','PREDICT128.npz','GEOMETRY_CONTRAST128.csv','AUDIT128.json','plot128.py']},visual_qa='PNG decode and PDF parse; independent visual review not run.'))
print('PLOTS',len(manifest))
