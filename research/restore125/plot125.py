from wave125 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import subprocess
def loadcsv(name):
 with (S/name).open() as f:return list(csv.DictReader(f))
rows=loadcsv('WAVE_CASES125.csv');sr=loadcsv('STARTUP125.csv');gr=loadcsv('GROWING_WIDTH125.csv');cr=loadcsv('CRITICAL_DISCRIMINATOR125.csv')
d=np.load(S/'WAVE_PMFS125.npz')
manifest=[]
def save(fig,name,items):
 p=S/'plots'/f'{name}.png';q=p.with_suffix('.pdf');fig.savefig(p,dpi=170,bbox_inches='tight');fig.savefig(q,bbox_inches='tight');plt.close(fig)
 with Image.open(p) as im:im.verify()
 subprocess.run(['pdfinfo',str(q)],check=True,stdout=subprocess.DEVNULL)
 manifest.append(dict(figure=name,items=items,png_sha=sha(p),pdf_sha=sha(q),png_bytes=p.stat().st_size,pdf_bytes=q.stat().st_size))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,ax=plt.subplots(2,3,figsize=(12,7),layout='constrained')
for i,f in enumerate([.25,.5]):
 om=2*f/(1+f)
 for j,mode in enumerate(['seq','native','all4']):
  v=startup(mode,om);A=np.zeros((9,13))
  good=(I<=8)&(J<=12);A[I[good],J[good]]=v[:-1][good]
  im=ax[i,j].imshow(A,origin='lower',aspect='auto',extent=(-.5,12.5,-.5,8.5),vmin=0,vmax=.7,cmap='viridis')
  ax[i,j].set(xlabel='Negative types at first refresh',ylabel='Positive types',title=f'f={f}, {mode}')
fig.colorbar(im,ax=ax.ravel().tolist(),shrink=.8,label='Joint probability')
fig.suptitle('Initial law at the end of first positive-containing wave (visible window)')
save(fig,'wave_startup_joint_law',['L07','L17','Q14','Q15'])
fig,ax=plt.subplots(2,2,figsize=(10,7),layout='constrained')
for i,f in enumerate([.25,.5]):
 for j,alpha in enumerate([2.,2.5]):
  for mode in ['native','all4']:
   r=[r for r in rows if float(r['f'])==f and float(r['alpha'])==alpha and float(r['theta'])==0 and float(r['rho'])==1 and r['schedule']==mode]
   ns=[int(x['n']) for x in r]
   ax[i,j].loglog(ns,[float(x['joint_tv']) for x in r],'o-',label=mode+' correct')
   ax[i,j].loglog(ns,[float(x['wrong_seq_joint_tv']) for x in r],'o--',label=mode+' sequential')
  ax[i,j].set(xlabel='Legal actions n',ylabel='Joint TV (cap80 + overflow)',title=f'f={f}, alpha={alpha}');ax[i,j].grid(alpha=.2);ax[i,j].legend(fontsize=8)
fig.suptitle('Finite wave law converges to its own initialization, not sequential law')
save(fig,'wave_joint_critical_convergence',['L07','L28','Q14','Q31'])
fig,ax=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
for j,alpha in enumerate([2.,2.5]):
 rr=[r for r in rows if float(r['f'])==.25 and float(r['alpha'])==alpha and float(r['rho'])==1 and float(r['theta'])==0 and int(r['n'])==2048 and r['schedule']=='native'];assert len(rr)==1
 r=rr[0];p,l,s=[marginal(d[r['key']+v]) for v in ['', '_limit','_seq']]
 k=np.arange(1,17);ax[j].plot(k,p[k],'o',label='Finite n=2048');ax[j].plot(k,l[k],'-',label='Native wave limit');ax[j].plot(k,s[k],'--',label='Sequential limit')
 ax[j].set(xlabel='Total discoveries',ylabel='Probability',title=f'alpha={alpha}, f=.25');ax[j].legend(fontsize=8);ax[j].grid(alpha=.2)
fig.suptitle('Equal critical P(K=1) does not imply equal full distribution')
save(fig,'wave_limit_total_discovery_pmf',['L17','Q14','Q15'])
fig,ax=plt.subplots(1,3,figsize=(12,4.4),layout='constrained')
for f in [.25,.5]:
 r=[r for r in rows if float(r['f'])==f and float(r['alpha'])==2 and float(r['rho'])==1 and float(r['theta'])==0 and r['schedule']=='native']
 ax[0].loglog([int(x['n']) for x in r],[float(x['joint_tv']) for x in r],'o-',label=f'f={f} measured')
 ax[0].loglog([int(x['n']) for x in r],[float(x['uncapped_analytic_bound']) for x in r],'s--',label=f'f={f} bound')
ax[0].set(xlabel='n',ylabel='TV',title='Conservative uncapped bound');ax[0].legend(fontsize=7);ax[0].grid(alpha=.2)
for gamma in [1/3,.4]:
 r=[r for r in gr if abs(float(r['gamma'])-gamma)<1e-12]
 ax[1].loglog([int(x['n']) for x in r],[float(x['expected_distinct']) for x in r],'o-',label=f'gamma={gamma:.3f}')
 ax[2].semilogx([int(x['n']) for x in r],[float(x['collision_bound']) for x in r],'o-',label=f'gamma={gamma:.3f}')
ax[1].set(xlabel='n',ylabel='Expected initial discoveries',title='Growing first wave');ax[2].set(xlabel='n',ylabel='Collision probability bound',title='Distinct-start control')
for a in ax[1:]:a.legend(fontsize=8);a.grid(alpha=.2)
fig.suptitle('Finite-width error control and necessity of bounded startup width')
save(fig,'wave_limit_bounds_and_growing_width',['L28','Q14','Q31'])
dump(S/'PLOT_MANIFEST125.json',dict(status='GENERATED_STRUCTURALLY_CHECKED',count=4,figures=manifest,sources={k:sha(S/k) for k in ['WAVE_CASES125.csv','WAVE_PMFS125.npz','STARTUP125.csv','GROWING_WIDTH125.csv','COROLLARY125.json','AUDIT125.json','plot125.py']},visual_qa='PNG decode and PDF parse; independent visual review not run.'))
print('PLOTS',len(manifest),flush=True)
