from common104 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import subprocess
N=read(S/'NATIVE104.json');T=read(S/'THERMO104.json');Q=read(S/'SUMMARY104.json');R=T['cases'];D=T['driven'];G=Q['feedback'];figs=[]
def save(f,n,ids):
 f.tight_layout();p=S/'plots'/n;f.savefig(str(p)+'.png',dpi=145);f.savefig(str(p)+'.pdf');plt.close(f)
 a=Path(str(p)+'.png');b=Path(str(p)+'.pdf')
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True);figs.append(dict(figure=n,ids=ids,png_sha=sha(a),pdf_sha=sha(b)))
def legend(a):a.legend(fontsize=7)
def band(a,x,z,l):
 z=np.asarray(z);a.plot(x,z[0],'o-',ms=2,label=l);a.fill_between(x,z[1],z[2],alpha=.12)
f,ax=plt.subplots(2,2,figsize=(11,7));f.suptitle('Actual native schedule information, not thermal work')
for v in N['groups']:
 z=np.array(v['ci']);x=np.arange(4,129,4);l='g'+str(v['generation'])
 for k,lab in [(2,'Pointwise label info'),(3,'Posterior entropy reduction'),(4,'Cumulative posterior JS'),(5,'Fixed equal-prior JS')]:band(ax[0,0],x,z[:,:,k],l+' '+lab)
 band(ax[0,1],x,z[:,:,5]-z[:,:,4] if False else z[:,:,4],l+' posterior JS')
 band(ax[0,1],x,z[:,:,5],l+' equal prior JS')
 band(ax[1,0],x,z[:,:,7],l+' own-law residual')
 ax[1,1].plot(x,z[0,:,9]-z[0,:,8],label=l)
for a,y in zip(ax.flat,['Information (nat)','Cumulative local JS (nat)','Information minus conditional KL','Surprisal minus conditional entropy']):
 a.set(xlabel='Actual backup count',ylabel=y);legend(a)
save(f,'L08_native_schedule_posterior_information',['L08','L18','L32'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('R85 actual-conditioned reference: signed system evolution and entropy')
for j,ep in enumerate([.05,.2,1.]):
 for al in ALPHAS:
  a=[r for r in R if (r['eps'],r['alpha'])==(ep,al)];z=np.array([r['stages'] for r in a]).mean(0);x=np.arange(5);l=f'alpha={al}'
  for k,label in [(0,'U'),(4,'W on'),(5,'Q in')]:ax[0,j].plot(x,z[:,k],'o-' if al==.25 else 's--',ms=3,label=l+' '+label)
  for k,label in [(1,'H(Y)'),(2,'H(M)'),(3,'I')]:ax[1,j].plot(x,z[:,k],'o-' if al==.25 else 's--',ms=3,label=l+' '+label)
 for i,y in [(0,'System energy units E*'),(1,'Entropy / information (nat)')]:ax[i,j].set(title=f'eps={ep}',xticks=x,xticklabels=['Measure','Quench','Relax','Restore H','Reset+Gibbs'],ylabel=y);ax[i,j].tick_params(axis='x',rotation=25);legend(ax[i,j])
save(f,'L06_L33_feedback_evolution',['L06','L08','L18','L33'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L32 | reset with actual terminal side information versus blind reset')
for j,ep in enumerate([0.,.05,.2]):
 for al in ALPHAS:
  v=next(r for r in G if (r['eps'],r['alpha'])==(ep,al));z=np.array([r['reset_mean'] for r in v['rows']]);l=f'alpha={al}'
  ax[0,j].plot(KS,z[:,0],'o-',label=l+' conditional');ax[0,j].plot(KS,z[:,1],'s--',label=l+' blind');ax[1,j].plot(KS,z[:,2],'o-',label=l+' finite saving');ax[1,j].axhline(v['means']['I1'],ls=':',label=l+' I1')
 for i,y in [(0,'beta W reset'),(1,'beta W blind minus side')]:ax[i,j].set(title=f'eps={ep}',xscale='log',xticks=KS,xticklabels=KS,xlabel='Full refresh steps',ylabel=y);legend(ax[i,j])
save(f,'L32_matched_record_reset_cost',['L08','L18','L32'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('Finite matched reference cycle: both reset alternatives, same measurement distribution')
for j,ep in enumerate([.05,.2,1.]):
 for al in ALPHAS:
  v=next(r for r in G if (r['eps'],r['alpha'])==(ep,al));z=np.array([r['cycle_mean'] for r in v['rows']]);l=f'alpha={al}'
  ax[0,j].plot(KS,z[:,2],'o-',label=l+' conditional');ax[0,j].plot(KS,z[:,3],'s--',label=l+' blind');ax[0,j].axhline(v['means']['sigma_rel']+v['means']['D_final'],ls=':',label=l+' side bound')
  ax[1,j].plot(KS,z[:,0],'o-',label=l+' measurement');ax[1,j].plot(KS,z[:,1],'s--',label=l+' meas diss')
 for i,y in [(0,'beta W total'),(1,'beta W measurement / dissipation')]:ax[i,j].set(title=f'eps={ep}',xscale='log',xticks=KS,xticklabels=KS,xlabel='Full refresh steps',ylabel=y);legend(ax[i,j])
save(f,'L08_L32_matched_cycle_work_and_dissipation',['L08','L18','L32','L33'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L18 | support-aware feedback fluctuation relation and finite-sample failures')
for j,ep in enumerate([0.,.05,.2]):
 for al in ALPHAS:
  r=[x for x in R if (x['eps'],x['alpha'])==(ep,al)];l=f'alpha={al}'
  ax[0,j].scatter([x['exact_support'] for x in r],[x['IFT'] for x in r],s=9,alpha=.6,label=l)
  ax[1,j].scatter([x['I0'] for x in r],[x['ess']/2048 for x in r],s=9,alpha=.6,label=l)
 a=ax[0,j];lim=max(a.get_xlim()[1],a.get_ylim()[1]);a.plot([0,lim],[0,lim],'k:');a.set(title=f'eps={ep}',xlabel='Exact supported reverse mass',ylabel='Sample mean exp(-sigma)');legend(a)
 ax[1,j].set(xlabel='Initial record I0 (nat)',ylabel='ESS/N');legend(ax[1,j])
save(f,'L18_feedback_support_and_sampling',['L18','L08'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L18 | independently drawn R100 archived forward/reverse work-heat samples')
for j,r in enumerate([.1,.5,1.]):
 g=next(x for x in D if x['context']==0 and x['refresh']==r)
 for k in range(2):
  z=g['rows'][k];a=ax[k,j];im=a.pcolormesh(z['W_edges'],z['Q_edges'],np.asarray(z['hist']).T/4096,shading='auto');f.colorbar(im,ax=a,shrink=.8);a.set(title=f'r={r}, '+('Forward' if k==0 else 'Reverse'),xlabel='W on (E*)',ylabel='Q in (E*)')
save(f,'L18_independent_work_heat_joint_law',['L18','L06'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L18/L33 | declared no-feedback reference and exact/sample comparisons')
for j,r in enumerate([.1,.5,1.]):
 g=[x for x in D if x['refresh']==r]
 ax[0,j].scatter([x['exact_cov'] for x in g],[x['rows'][0]['cov'] for x in g],s=9,alpha=.6);a=ax[0,j];lim=[min(a.get_xlim()[0],a.get_ylim()[0]),max(a.get_xlim()[1],a.get_ylim()[1])];a.plot(lim,lim,'k:');a.set(title=f'r={r}',xlabel='Exact W-Q covariance',ylabel='Sample W-Q covariance')
 for k in range(2):ax[1,j].scatter([x['rows'][k]['ESS']/4096 for x in g],[x['rows'][k]['logIFT'] for x in g],s=8,alpha=.6,label='F' if k==0 else 'R')
 ax[1,j].axhline(0,color='gray',ls=':');ax[1,j].set(xlabel='ESS/N',ylabel='Log sample Jarzynski ratio');legend(ax[1,j])
save(f,'L18_L33_driven_reference_covariance_and_IFT',['L18','L33'])
# Same-context comparison of conditional memory dynamics, stage clock not physical time.
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L33 | finite memory protocol stage ledger on first authenticated context')
v=next(x for x in R if (x['eps'],x['alpha'])==(.2,.25));r=v['reset'][-1]
for j,k in enumerate(['measurement','side','blind']):
 z=np.array(r[k+'_stages']);x=np.arange(len(z));ax[0,j].plot(x,z[:,0],label='beta W on');ax[0,j].plot(x,z[:,1],label='beta Q in');ax[0,j].set(title=k,xlabel='Declared stage index',ylabel='Dimensionless energy ledger');legend(ax[0,j])
 ax[1,j].plot(x,z[:,2]);ax[1,j].set(xlabel='Declared stage index',ylabel='Record entropy (conditional for side)')
save(f,'L33_memory_stage_ledger',['L33','L06','L32'])
dump(S/'PLOT_MANIFEST104.json',dict(figures=figs,animations=[],sources={k:sha(S/k) for k in ['NATIVE104.json','NATIVE104.npz','THERMO104.json','SUMMARY104.json','INDEPENDENT104.json','ORIGINAL_SOURCE104.json']},scope='Native posterior information and explicit matched thermal reference, no physical MCTS heat or controller energy.'))
print('PLOTS',len(figs),flush=True)
