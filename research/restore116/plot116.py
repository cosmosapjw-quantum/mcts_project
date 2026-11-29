from common116 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import subprocess
S0=read(S/'SUMMARY116.json');F0=read(S/'FINITE_SIZE116.json');G=S0['groups'];R=S0['source_response'];N=S0['null_controls'];figs=[]
labels=['beta=0','beta=10/3','beta=ln n'];cols=['#346eaa','#c9762a','#378052']
def save(f,n,ids,scope):
 f.tight_layout();p=S/'plots'/n;f.savefig(str(p)+'.png',dpi=150);f.savefig(str(p)+'.pdf');plt.close(f)
 a=Path(str(p)+'.png');b=Path(str(p)+'.pdf')
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True);figs.append(dict(figure=n,ids=ids,png_sha=sha(a),pdf_sha=sha(b),scope=scope))
def gg(b,bi):return sorted([g for g in G if g['budget_kind']==b and g['beta_index']==bi and g['h']==0],key=lambda x:x['L'])
def curve(a,b,bi,v,label=None,**kw):
 q=gg(b,bi);x=[g['L'] for g in q];z=np.array([v(g) for g in q]);ls='--' if b=='fixed' else '-'
 a.plot(x,z[:,0],marker='o',ms=3,ls=ls,c=cols[bi],label=label or labels[bi]+(' B64' if b=='fixed' else ' B~n'),**kw)
 if b=='joint':a.fill_between(x,z[:,1],z[:,2],alpha=.12,color=cols[bi])
f,ax=plt.subplots(2,2,figsize=(12,8));f.suptitle('Actual native joint size / budget: independent B64 and B≈n')
for a,k,title in zip(ax.flat,[5,7,6,10],['Visited legal fraction','Normalized occupancy entropy','Maximum endpoint occupancy','Mean conditional maximum p']):
 for b in ['fixed','joint']:
  for bi in range(3):curve(a,b,bi,lambda g:np.array(g['mean_ci'])[:,k])
 a.set(xlabel='Board side L',ylabel=title)
 if k==5:
  q=gg('joint',0);a.plot([g['L'] for g in q],[g['null_occ'][0] for g in q],':',c='black',label='Exact uniform joint null')
 if k==10:a.set_yscale('log')
ax[0,0].legend(fontsize=7,ncol=2)
save(f,'critical_native_joint_size_budget_occupancy',['L07','L17','L28','Q10','Q14','Q31'],'Actual R49 source-matched native paths on five new nested geometry sizes, fixed and joint budgets distinct; no physical critical point inferred.')
f,ax=plt.subplots(2,2,figsize=(12,8));f.suptitle('Exploration bonus depletion and spatial contact in actual quiescent waves')
a=ax[0,0]
for bi in range(3):
 q=gg('joint',bi);x=[g['L'] for g in q];v=np.array([g['high_bonus_ci'] for g in q]);a.plot(x,v[:,0,1,0],'o-',c=cols[bi],label=labels[bi]+' selected');a.plot(x,v[:,0,1,1],':',c=cols[bi],label=labels[bi]+' predicted');a.fill_between(x,v[:,1,1,0],v[:,2,1,0],color=cols[bi],alpha=.1)
a.set(xlabel='L',ylabel='High-bonus fraction (epsilon=.25)',title='Joint budget: selected and predictable');a.legend(fontsize=7,ncol=2)
a=ax[0,1]
for bi in range(3):
 q=gg('joint',bi);x=[g['L'] for g in q];v=np.array([g['contact_ci'] for g in q]);a.plot(x,v[:,0,0],'o-',c=cols[bi],label=labels[bi]+' actual');a.plot(x,v[:,0,1],':',c=cols[bi],label=labels[bi]+' expected')
a.set(xlabel='L',ylabel='Same-wave adjacent pairs per path',title='Absolute contact count');a.legend(fontsize=7,ncol=2)
a=ax[1,0]
for b in ['fixed','joint']:
 for bi in range(3):curve(a,b,bi,lambda g:np.array(g['contact_ci'])[:,1]/g['budget'])
a.set(xlabel='L',ylabel='Predictable adjacent pairs / backup',yscale='log',title='Finite density diagnostic');a.legend(fontsize=7,ncol=2)
a=ax[1,1];rr=[r for L in [13,15,17,19,21] for r in read(S/f'AUDIT_L{L}_116.json')['rows']]
for i,ep in enumerate([.1,.25,.5,1.]):
 q=[r['high'][i]['actual_high']/r['high'][i]['integer_bound'] for r in rr if r['high'][i]['integer_bound']>0];a.boxplot(q,positions=[i],widths=.5,showfliers=False)
a.axhline(1,ls=':',c='black',label='Exact per-action overshoot bound');a.set(xticks=range(4),xticklabels=['.1','.25','.5','1'],xlabel='epsilon',ylabel='Actual / deterministic bound',title='800 actual paths; zero-bound cases omitted');a.legend(fontsize=8)
save(f,'critical_high_bonus_depletion_and_spatial_contacts',['L07','L17','L28','Q10','Q14','Q31'],'Pathwise high-bonus depletion bound and predictable contact law in actual native trajectories; fixed-beta mathematical extension distinguished from finite experiment.')
f,ax=plt.subplots(2,2,figsize=(12,8));f.suptitle('Connected covariance: fixed-total occupancy and adaptive decomposition')
a=ax[0,0]
for b in ['fixed','joint']:
 for bi in range(3):curve(a,b,bi,lambda g:np.array(g['B_covariance_ci'])[:,0,0])
a.axhline(1,ls=':',c='gray',label='Uniform large-n null');a.set(xlabel='L',ylabel='B times connected trace',title='Within-root two-replicate covariance');a.legend(fontsize=7,ncol=2)
a=ax[0,1]
for bi in range(3):
 q=gg('joint',bi);x=[g['L'] for g in q];v=np.array([g['B_covariance_ci'] for g in q]);a.plot(x,v[:,0,1,0],'o-',c=cols[bi],label=labels[bi]+' drift');a.plot(x,v[:,0,2,0],':',c=cols[bi],label=labels[bi]+' innovation');a.plot(x,2*v[:,0,3,0],'x--',c=cols[bi],alpha=.8,label=labels[bi]+' cross*2')
a.axhline(0,c='gray',lw=.8);a.set(xlabel='L',ylabel='B-scaled trace component',title='X=A+D, signed cross retained');a.legend(fontsize=6,ncol=3)
a=ax[1,0]
for bi in range(3):
 q=gg('joint',bi);x=[g['L'] for g in q];v=np.array([g['B_covariance_ci'] for g in q]);a.plot(x,v[:,0,0,1],'o-',c=cols[bi],label=labels[bi]+' low');a.plot(x,v[:,0,0,2],':',c=cols[bi],label=labels[bi]+' high')
a.set(xlabel='L',ylabel='B-scaled pair-sum DCT variance',title='No physical xi from fixed total');a.legend(fontsize=7,ncol=2)
a=ax[1,1];q=[r for r in F0['fits'] if r['budget_kind']=='joint' and r['field']=='Btrace'];x=np.arange(3);names=[z['model'] for z in q[0]['comparisons']]
for i,name in enumerate(names):a.bar(x+(i-2)*.15,[r['comparisons'][i]['absolute_error'] for r in q],.15,label=name.replace('_',' '))
a.set(xticks=x,xticklabels=labels,ylabel='Absolute error of L21 mean',title='L13–19 trend fit, L21 size holdout');a.legend(fontsize=6,ncol=2)
save(f,'critical_joint_connected_covariance_and_holdout',['L07','L17','L28','Q10','Q14','Q15','Q31'],'Actual two-replicate within-geometry covariance, predictable drift/innovation and signed cross; descriptive holdout not critical exponent or correlation length.')
f,ax=plt.subplots(2,2,figsize=(12,8));f.suptitle('Actual local logit source: path response, finite intervention and overlap')
for bi,a in zip([1,2],ax[0]):
 q=[r for r in R if r['beta_index']==bi];x=np.arange(5)
 for j,(k,label) in enumerate([('actual_secant_ci','Actual h±.5 secant'),('score_raw_ci','Score derivative estimate'),('score_cov_unbiased_ci','Paired covariance estimate')]):
  v=np.array([r[k] for r in q])[:,:,0];a.errorbar(x+(j-1)*.14,v[:,0],yerr=[v[:,0]-v[:,1],v[:,2]-v[:,0]],fmt='o',capsize=2,label=label)
 a.plot(x,[r['frozen_count_response'] for r in q],'k:',label='Frozen bracket');a.axhline(0,c='gray',lw=.7);a.set(xticks=x,xticklabels=[r['L'] for r in q],xlabel='L',ylabel='Source count response',title=labels[bi]);a.legend(fontsize=7)
a=ax[1,0]
for bi in [1,2]:
 q=[r for r in R if r['beta_index']==bi];x=[r['L'] for r in q]
 for j,(k,ls) in enumerate([('raw_IS_minus_actual_ci','-'),('SNIS_minus_actual_ci',':')]):
  v=np.array([r[k] for r in q])[:,:,0];a.plot(x,v[:,0],'o',ls=ls,c=cols[bi],label=labels[bi]+(' raw IS' if j==0 else ' SNIS'));a.fill_between(x,v[:,1],v[:,2],alpha=.09,color=cols[bi])
a.axhline(0,c='gray',lw=.7);a.set(xlabel='L',ylabel='Predicted minus actual secant',title='Reweighting h0 to ±.5');a.legend(fontsize=7)
a=ax[1,1]
for bi in [1,2]:
 q=[r for r in R if r['beta_index']==bi];x=[r['L'] for r in q]
 for j in range(2):a.plot(x,[r['ESS_root_mean'][j] for r in q],'o',ls='-' if j==0 else ':',c=cols[bi],label=labels[bi]+(' +.5' if j==0 else ' -.5'))
a.axhline(2,ls=':',c='black',label='Max possible with 2 reps');a.set(xlabel='L',ylabel='Mean per-root ESS',ylim=(1,2.08),title='High ESS not independent large sample');a.legend(fontsize=7)
save(f,'critical_native_local_source_path_response',['L17','L07','Q10','Q14','Q31'],'Actual full-path local logit source response on joint budgets, finite secants vs score derivative and likelihood-ratio estimates; not bulk susceptibility or physical fluctuation dissipation.')
dump(S/'PLOT_MANIFEST116.json',dict(figures=figs,animations=[],sources={f:sha(S/f) for f in ['SUMMARY116.json','INDEPENDENT116.json','FINITE_SIZE116.json','CONTROLS116.json','ORIGINAL_SOURCE116.json']+[f'AUDIT_L{L}_116.json' for L in [13,15,17,19,21]]},scope='Four distinct scientific pairs, no new original acceptance or physical certification.'))
print('PLOTS',len(figs),flush=True)
