from phase106 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import subprocess
P=read(S/'PHASE106.json');Q=read(S/'SUMMARY106.json');R=read(S/'REWEIGHT106.json');G=P['groups'];figs=[]
def save(f,n,ids):
 f.tight_layout();p=S/'plots'/n;f.savefig(str(p)+'.png',dpi=145);f.savefig(str(p)+'.pdf');plt.close(f)
 a=Path(str(p)+'.png');b=Path(str(p)+'.pdf')
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True);figs.append(dict(figure=n,ids=ids,png_sha=sha(a),pdf_sha=sha(b)))
def leg(a):a.legend(fontsize=7)
def get(L,bi,h=64,co=2,bud=64,arm=1,c=1.4):return next(x for x in G if (x['L'],x['cohort'],x['arm'],x['bi'],x['budget'],x['h'],x['c'])==(L,co,arm,bi,bud,h,c))
def curve(a,x,z,k,l):
 z=np.array(z);a.plot(x,z[0,:,k],'o-',ms=2,label=l);a.fill_between(x,z[1,:,k],z[2,:,k],alpha=.1)
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('Actual independent beta scans: finite control, not physical temperature')
for L in LS:
 gs=[get(L,bi) for bi in range(4)];z=np.stack([g['ci'] for g in gs],axis=1)
 for a,k in zip(ax.flat,[13,10,4,2,5,6]):curve(a,BT,z,k,f'L{L}')
for a,l in zip(ax.flat,['Predictable peak A','Empirical peak X','Mean conditional entropy','Frozen score Fisher','Beta squared Fisher','Centered reference free energy']):a.set(xlabel='Programmed beta',ylabel=l);leg(a)
save(f,'L45_finite_beta_observable_panels',['L45','L27','L14','L07','L17'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('Frozen last-selection spectra: exact finite response and grid maxima')
for j,bi in enumerate([0,1,3]):
 for L in LS:
  g=get(L,bi);curve(ax[0,j],GRID,g['frozen_ci'],5,f'L{L}');curve(ax[1,j],GRID,g['frozen_ci'],4,f'L{L}')
 for i,l in [(0,'Frozen beta squared Fisher'),(1,'Frozen entropy (nat)')]:ax[i,j].set(title=f'History control index {bi}',xlabel='Frozen reference beta',ylabel=l);leg(ax[i,j])
save(f,'L07_frozen_grid_peaks_partial',['L07','L17','L45','L27'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('Actual c_puct scan at beta=10/3, dense B16')
for L in LS:
 gg=[get(L,1,16,3 if c!=1.4 else 0,16,1,c) for c in [.7,1.4,2.8]];z=np.stack([g['ci'] for g in gg],1)
 for a,k in zip(ax.flat[:4],[13,10,4,5]):curve(a,[.7,1.4,2.8],z,k,f'L{L}')
 z=np.stack([g['topo_ci'] for g in gg],1)
 for a,k in [(ax[1,1],1),(ax[1,2],4)]:curve(a,[.7,1.4,2.8],z[:,:,0,:],k,f'L{L}')
for a,l in zip(ax.flat,['Predictable peak','Empirical peak','Conditional entropy','Frozen capacity','A finite lifetime sum','A truncated Betti area']):a.set(xlabel='c_puct',ylabel=l);leg(a)
save(f,'L01_cpuct_and_graph_observables',['L01','L27'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('Legal-site four-neighbor graph H0; permutation preserves density multiset')
for j,bi in enumerate([0,1,3]):
 for L in LS:
  g=get(L,bi);z=np.array(g['topo_ci'])[0];ax[0,j].plot(TH,z[0,5:],'o-',ms=3,label=f'L{L} A');ax[0,j].plot(TH,z[1,5:],'x--',ms=3,label=f'L{L} X')
  d=np.array(g['shuffle_delta_ci']);ax[1,j].errorbar(L-.15,d[0,0,1],yerr=[[d[0,0,1]-d[1,0,1]],[d[2,0,1]-d[0,0,1]]],fmt='o',label='A' if L==13 else None);ax[1,j].errorbar(L+.15,d[0,1,1],yerr=[[d[0,1,1]-d[1,1,1]],[d[2,1,1]-d[0,1,1]]],fmt='x',label='X' if L==13 else None)
 ax[0,j].set(title=f'beta index {bi}',xlabel='Relative-density threshold',ylabel='Number of components',xscale='log',xticks=TH,xticklabels=['1+','2','4','8','16']);leg(ax[0,j]);ax[1,j].set(xlabel='L',ylabel='Lifetime sum minus shuffle');ax[1,j].axhline(0,color='gray',lw=.5);leg(ax[1,j])
save(f,'L01_persistent_components_and_shuffle',['L01','L14','L27'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('Path likelihood transfer from beta=10/3: overlap and actual target contrast')
for j,b in enumerate(TGT):
 rr=[x for x in R['rows'] if x['target']==b and x['cohort']==2 and x['arm']==1 and x['budget']==64]
 for h in HS:
  x=sorted([v for v in rr if v['h']==h],key=lambda v:v['L']);a=np.array([v['ci'][0] for v in x]);ax[0,j].plot([v['L'] for v in x],a[:,1],'o-',label=f'h={h}');ax[1,j].plot([v['L'] for v in x],a[:,8],'o-',label=f'h={h}')
 ax[0,j].set(title=f'target beta={b}',xlabel='L',ylabel='Mean root log sample mass');ax[0,j].axhline(0,color='gray',lw=.5);leg(ax[0,j]);ax[1,j].set(xlabel='L',ylabel='Self-normalized minus actual X peak');ax[1,j].axhline(0,color='gray',lw=.5);leg(ax[1,j])
save(f,'L17_adaptive_path_overlap_partial',['L17','L14','L27'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L14 | signed connected distance covariance from authenticated R92')
s=read(B/'mqft_restore92_20261128'/'SUMMARY92.json')
for j,bi in enumerate([0,1,3]):
 for L in LS:
  g=next(x for x in s['binned'] if (x['L'],x['cohort'],x['arm'],x['bi'],x['budget'],x['h'])==(L,2,1,bi,64,64));z=np.array(g['bin_ci']);x=g['bin_centers'];ax[0,j].plot(x,z[0,0],'o-',ms=2,label=f'L{L} raw');ax[1,j].plot(x,z[0,2],'o-',ms=2,label=f'L{L} innovation')
 for i,l in [(0,'Signed raw shell covariance'),(1,'Signed innovation shell covariance')]:ax[i,j].set(title=f'beta index {bi}',xlabel='Normalized distance',ylabel=l);ax[i,j].axhline(0,color='gray',lw=.5);leg(ax[i,j])
save(f,'L14_signed_radial_covariance_R92',['L14','L17'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('R76/R87/R99 critical-model evidence retained; no exponent certification')
s=read(B/'mqft_restore99_20261129'/'FITS99.json');v=s['comparisons'];names=['smooth','crossover','entropy_shift','critical_width']
for j,h in enumerate(HS):
 a=[x for x in v if x['h']==h];x=np.array([[r['RMSE'][k] for k in names] for r in a]);ax[0,j].bar(range(4),np.sum(x==x.min(1,keepdims=True),0));ax[0,j].set(title=f'Prefix {h}',xticks=range(4),xticklabels=['smooth','cross','entropy','critical'],ylabel='Lowest heldout RMSE count');ax[0,j].tick_params(axis='x',rotation=20)
 z=np.array([r['critical_minus_dev_selected_mse_ci'] for r in a]);ax[1,j].errorbar(np.arange(len(z)),z[:,0],yerr=[z[:,0]-z[:,1],z[:,2]-z[:,0]],fmt='o',ms=3);ax[1,j].axhline(0,color='gray',lw=.5);ax[1,j].set(xlabel='Prior comparison',ylabel='Critical minus selected noncritical MSE')
save(f,'L28_prior_critical_model_comparison_partial',['L28','L07','L14','L17','L27'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('Actual finite size and budget: order and path-score bracket')
for j,bi in enumerate([0,1,3]):
 for bud in [16,64]:
  gs=[get(L,bi,bud,0,bud,1) for L in LS];z=np.stack([g['ci'] for g in gs],1);curve(ax[0,j],LS,z,10,f'Independent B{bud}');curve(ax[1,j],LS,z,8,f'Independent B{bud}')
 for i,l in [(0,'Empirical peak X'),(1,'Predictable score bracket')]:ax[i,j].set(title=f'beta index {bi}',xlabel='L',ylabel=l);leg(ax[i,j])
save(f,'L14_independent_size_budget_and_score_bracket',['L14','L27','L17','L45'])
dump(S/'PLOT_MANIFEST106.json',dict(figures=figs,animations=[],sources={k:sha(S/k) for k in ['PHASE106.json','PHASE106.npz','REWEIGHT106.json','SUMMARY106.json','INDEPENDENT106.json','ORIGINAL_SOURCE106.json']},scope='Actual finite scan, frozen score response, path likelihood and H0; no physical critical exponent.'))
print('PLOTS',len(figs),flush=True)
