from common110 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import subprocess
A=read(S/'CLOSURE110.json');R=read(S/'SUMMARY110.json');B0=read(S/'BUDGET110.json');figs=[]
FAMS=['g0','g3','Rapfi'];M=A['models'];G=[x for x in A['groups'] if x['cohort']==5]
def save(f,n,ids):
 f.tight_layout();p=S/'plots'/n;f.savefig(str(p)+'.png',dpi=145);f.savefig(str(p)+'.pdf');plt.close(f)
 a=Path(str(p)+'.png');b=Path(str(p)+'.pdf')
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True);figs.append(dict(figure=n,ids=ids,png_sha=sha(a),pdf_sha=sha(b),scope='R110 actual prospective fixed-root validation, root-block pointwise uncertainty. Finite horizon, not exact closure or physical relaxation.'))
def get(g,b):return next(x for x in G if (x['family'],x['budget'])==(g,b))
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L40/L43 | Prospective autonomous forecasts on independently acquired budgets')
for i,b in enumerate([64,128]):
 for j,g in enumerate(range(3)):
  a=ax[i,j];v=get(g,b)['endpoints'];h=[x['h'] for x in v];z=np.array([x['rollout_ci'] for x in v])
  for k,name in enumerate(A['rollout_models']):
   a.plot(h,z[:,0,k,0],'o-',ms=3,label=name)
   if name in ['clock','PV']:a.fill_between(h,z[:,1,k,0],z[:,2,k,0],alpha=.12)
  a.set(title=f'{FAMS[g]} B{b}',xlabel='Horizon (backups)',ylabel='Endpoint NLL (nat)',xticks=h);a.legend(fontsize=7)
save(f,'L40_L43_prospective_autonomous_marked_closure',['L40','L43','L48','L49','L37','L38'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L43 | Equal target, direct vs autonomous state propagation')
for i,b in enumerate([64,128]):
 for j,g in enumerate(range(3)):
  a=ax[i,j];v=get(g,b)['endpoints'];h=[x['h'] for x in v]
  for k,label in [('PV_vs_clock_ci','PV vs clock'),('PV_vs_lag2_ci','PV vs lag2'),('PV_vs_P_ci','PV vs P'),('PV_direct_vs_rollout_ci','PV direct vs rollout')]:
   z=np.array([x[k] for x in v]);a.errorbar(h,z[:,0,0],yerr=[z[:,0,0]-z[:,1,0],z[:,2,0]-z[:,0,0]],fmt='o-',ms=3,label=label,alpha=.8)
  a.axhline(0,ls=':',color='gray');a.set(title=f'{FAMS[g]} B{b}',xlabel='Horizon (backups)',ylabel='NLL gain (nat)',xticks=h);a.legend(fontsize=7)
save(f,'L43_direct_and_autonomous_ablations',['L40','L43','L48'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L41 | Actual full-history frozen count law vs compressed conditional mixture')
for i,b in enumerate([64,128]):
 for j,g in enumerate(range(3)):
  a=ax[i,j];r=get(g,b)['one_wave'];z=np.asarray(r['decomposition_mean']);x=np.arange(5)
  a.bar(x,z[:,1],label='Within-cell information');a.bar(x,z[:,2],bottom=z[:,1],label='Mixture estimation/transfer');a.plot(x,r['single_binomial_KL_ci'][0],'kx',label='Single binomial KL');a.set(title=f'{FAMS[g]} B{b}',xticks=x,xticklabels=M,ylabel='Expected conditional KL (nat)');a.legend(fontsize=7)
save(f,'L41_conditional_count_KL_decomposition',['L41','L42','L43','L38'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L40/L44 | Same-root same-clock same-PV-state conditional count law collisions')
from fit110 import bins
for i,b in enumerate([64,128]):
 for j,g in enumerate(range(3)):
  a=ax[i,j];r=get(g,b)['one_wave']['collision'][-1]['max_gap_witness'];p,q=r['p'];x=np.arange(5);a.bar(x-.17,bins(p),.34,label=f'p={p:.4f}');a.bar(x+.17,bins(q),.34,label=f'p={q:.4f}');a.set(title=f'{FAMS[g]} B{b}: TV={r["TV"]:.3f}\nroot {r["root"]}, h={r["h"]}, state={r["state"]}',xlabel='Count in next 4-backup wave',ylabel='Exact conditional probability',xticks=x);a.legend(fontsize=8)
save(f,'L40_L44_actual_same_state_collision_witnesses',['L40','L41','L44','L49'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L41/L43 | Joint mark-count prediction and equal-clock independent-budget comparison')
for j,g in enumerate(range(3)):
 a=ax[0,j];x=np.arange(5)
 for b,dx in [(64,-.15),(128,.15)]:
  z=np.asarray(get(g,b)['one_wave']['joint_ci'])[:,:,0];a.errorbar(x+dx,z[0],yerr=[z[0]-z[1],z[2]-z[0]],fmt='o',ms=4,label=f'B{b}')
 a.set(title=FAMS[g],xticks=x,xticklabels=M,ylabel='Joint count-mark NLL (nat)');a.legend(fontsize=8)
 a=ax[1,j];r=[v for v in B0['groups'] if v['family']==g];h=[v['h'] for v in r];z=np.array([v['PV_gain_difference_ci'] for v in r]);a.errorbar(h,z[:,0],yerr=[z[:,0]-z[:,1],z[:,2]-z[:,0]],fmt='o-',ms=4);a.axhline(0,ls=':',color='gray');a.set(xlabel='Common horizon (backups)',xticks=h,ylabel='PV gain B128 minus B64 (nat)')
save(f,'L41_L43_joint_mark_and_independent_budget',['L41','L43','L44','L48','L49'])
dump(S/'PLOT_MANIFEST110.json',dict(figures=figs,animations=[],sources={f:sha(S/f) for f in ['CLOSURE110.json','SUMMARY110.json','BUDGET110.json','CONTROLS110.json','INDEPENDENT110.json','ORIGINAL_SOURCE110.json']},scope='Five new substantive prospective closure diagnostics, no new GIF and no acceptance inflation.'))
print('PLOTS',len(figs),flush=True)
