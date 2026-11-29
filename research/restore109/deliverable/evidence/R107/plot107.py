from record107 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import subprocess
A=read(S/'RECORD107.json');Q=read(S/'SUMMARY107.json');B0=read(S/'SEQUENCE107.json');CV=read(S/'COMPREHENSIVE107.json');figs=[]
def save(f,n,ids):
 f.tight_layout();p=S/'plots'/n;f.savefig(str(p)+'.png',dpi=145);f.savefig(str(p)+'.pdf');plt.close(f)
 a=Path(str(p)+'.png');b=Path(str(p)+'.pdf')
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True);figs.append(dict(figure=n,ids=ids,png_sha=sha(a),pdf_sha=sha(b)))
def leg(a):a.legend(fontsize=7)
def find(pr,mode,d,xi,ptr,k):return next(g for g in Q['groups'] if (g['protocol'],g['mode'],g['depth'],g['xi'],g['pointer'],g['size'])==(pr,mode,d,xi,ptr,k))
PR=['native_repeat','pair_diagnostic'];FAMS=['g0','g3','Rapfi'];HS=[32,64,96,128]
# R107 declared record diagnostics with actual disjoint fragments
f,ax=plt.subplots(2,2,figsize=(11,8));f.suptitle('L15/L30 | fixed-pointer SBS distance intervals, full fragment union at depth3')
for i,pr in enumerate(PR):
 for j,ptr in enumerate(['first_record','system_Z']):
  a=ax[i,j];k=2 if j==0 else 3
  for x0,xi in enumerate([0.,.5,1.]):
   for k0,mode in enumerate(['plus81','base81','eraseplus81']):
    g=find(pr,mode,3,xi,ptr,k);v=np.asarray(g['ci'])[0];x=x0+(k0-1)*.16
    a.plot([x,x],[v[9],v[10]],'o-',color=f'C{k0}',label=mode if x0==0 else None,ms=3)
  a.set(title=pr+' '+ptr,xticks=range(3),xticklabels=['0','.5','1'],xlabel='Record coherence tag',ylabel='Mean lower / explicit SBS candidate distance',ylim=(0,1.03));leg(a)
save(f,'L15_SBS_distance_intervals',['L15','L30','L19'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L15 | declared record information and conditional correlation, system-Z pointer')
for i,pr in enumerate(PR):
 for j,xi in enumerate([0.,.5,1.]):
  a=ax[i,j]
  for k,l in [(2,'QMI'),(3,'Holevo'),(4,'Conditional total correlation'),(15,'Product readout MI')]:
   g=[find(pr,'plus81',3,xi,'system_Z',s) for s in [1,2,3]];v=np.array([x['ci'] for x in g]);a.plot([1,2,3],v[:,0,k],'o-',ms=3,label=l);a.fill_between([1,2,3],v[:,1,k],v[:,2,k],alpha=.10)
  a.set(title=pr+f' xi={xi}',xticks=[1,2,3],xlabel='Number of disjoint record qubits',ylabel='Information (nat)');leg(a)
save(f,'L15_fragment_information_and_conditional_correlation',['L15','L30'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L30 | simultaneous local rank-one readout and independent-product comparison')
for i,pr in enumerate(PR):
 for j,xi in enumerate([0.,.5,1.]):
  a=ax[i,j];g=[find(pr,'plus81',3,xi,'system_Z',s) for s in [1,2,3]]
  for k,l in [(11,'Actual all correct'),(13,'Product of conditional marginals'),(14,'Fixed Z all correct'),(12,'Consensus wrong')]:
   v=np.array([x['ci'] for x in g]);a.plot([1,2,3],v[:,0,k],'o-',ms=3,label=l);a.fill_between([1,2,3],v[:,1,k],v[:,2,k],alpha=.10)
  a.set(title=pr+f' xi={xi}',xticks=[1,2,3],xlabel='Number of record qubits',ylabel='Probability',ylim=(0,1.03));leg(a)
save(f,'L30_joint_readout_vs_factorized',['L30','L15'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L30 | achieved/upper accessible information and actual disjoint packing (R96)')
for j,xi in enumerate([0.,.5,1.]):
 for i,pr in enumerate(PR):
  a=ax[i,j]
  for ptr,n in [('first_record',2),('system_Z',3)]:
   rr=[r for r in A['rows'] if (r['protocol'],r['mode'],r['depth'],r['xi'])==(pr,'plus81',3,xi)]
   lo=[];hi=[]
   for s in range(1,n+1):
    z=[r0 for r in rr for r0 in r['fragments'] if r0['pointer']==ptr and len(r0['fragment'])==s and r0['values'][0]>1e-6]
    lo.append(np.mean([r['prior_accessible_lower']/r['values'][0] for r in z]));hi.append(np.mean([r['prior_accessible_upper']/r['values'][0] for r in z]))
   x=np.arange(1,n+1)/n;a.plot(x,lo,'o-',ms=3,label=ptr+' achieved');a.plot(x,hi,'x--',ms=3,label=ptr+' upper')
   f0=[r0['prior_packing'][-1] for r in rr for r0 in r['fragments'] if r0['pointer']==ptr and len(r0['fragment'])==n and r0['prior_packing']]
   a.text(.02,.06+.07*(n-2),ptr+f' packing>=2: {sum(v[0]>=2 for v in f0)}/{len(f0)}',transform=a.transAxes,fontsize=7)
  a.axhline(.9,color='gray',ls=':');a.set(title=pr+f' xi={xi}',xlabel='Fraction of available disjoint record qubits',ylabel='Accessible info / pointer H',ylim=(-.02,1.06));leg(a)
save(f,'L30_information_plateau_and_packing',['L30','L15','L02'])
# conditional coherence evolution tied to actual native selection clock, not physical time
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L15 | actual history-conditioned local channels and declared prefix readout')
with np.load(B/'mqft_restore101_20261129'/'QUANTUM101.npz') as z:
 m=z['meta'];v=z['values']
 for j,g in enumerate(range(3)):
  for ar,lab in [(0,'plus'),(2,'eraseplus'),(5,'base')]:
   x=v[(m[:,0]==g)&(m[:,3]==ar)];a=ax[0,j];a.plot(np.arange(33,45),np.mean(np.sqrt(x[:,:,14]**2+x[:,:,15]**2),axis=0),'o-',ms=2,label=lab)
  ax[0,j].set(title=FAMS[g],xlabel='Selection clock',ylabel='Programmed qubit transverse Bloch norm');leg(ax[0,j])
 for j,xi in enumerate([0.,.5,1.]):
  a=ax[1,j]
  for pr in PR:
   vv=[find(pr,'plus81',d,xi,'system_Z',d) for d in [1,2,3]];x=np.array([g['ci'][0] for g in vv]);a.plot([1,2,3],x[:,15],'o-',label=pr+' MI');a.plot([1,2,3],x[:,18],'x--',label=pr+' success weighted chi')
  a.set(title=f'xi={xi}',xlabel='Declared record prefix depth',xticks=[1,2,3],ylabel='Record information (nat)');leg(a)
save(f,'L15_coherence_and_prefix_information_flow',['L15','L19','L02'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L19 | actual visited tree prefixes, cumulative versus disjoint 32-backup windows')
for j,g in enumerate(range(3)):
 r=next(x for x in B0['groups'] if (x['family'],x['arm'])==(g,0));z=np.array(r['ci'])
 for i,k in [(0,6),(1,7)]:
  a=ax[i,j]
  for t,lab in [(0,'Cumulative'),(1,'Disjoint')]:
   a.plot(HS[1:],z[0,t,1:,k],'o-',ms=3,label=lab);a.fill_between(HS[1:],z[1,t,1:,k],z[2,t,1:,k],alpha=.12)
  a.set(title=FAMS[g],xlabel='Backup endpoint',ylabel='JS (nat)' if i==0 else 'TV',ylim=(0,.75 if i==0 else 1.05));leg(a)
save(f,'L19_sequence_cumulative_vs_disjoint',['L19','L02'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L19 | actual depth-three coverage and independent repetition validation')
for j,g in enumerate(range(3)):
 r=next(x for x in Q['sequence'] if (x['family'],x['arm'])==(g,0));d=r['depth3'];a=ax[0,j];a.bar(HS,d['windows_nonempty'],width=18);a.axhline(d['paths'],ls=':',color='gray');a.set(title=FAMS[g],xlabel='Disjoint window endpoint',ylabel='Histories with depth>=3')
 x=[v for v in Q['sequence'] if v['family']==g];a=ax[1,j];a.plot(range(6),[v['heldout'][0] for v in x],'o-',label='Train modal mass');a.plot(range(6),[v['heldout'][1] for v in x],'s--',label='Heldout late mass');a.set(xticks=range(6),xticklabels=['+','-','e+','e-','swap','base'],xlabel='Programmed arm',ylabel='Actual sequence mass');leg(a)
save(f,'L19_depth_three_and_heldout_modal_mass',['L19','L12'])
# actual archived complete game validation and unadjudicated failure
f,ax=plt.subplots(1,2,figsize=(11,4.7));f.suptitle('L12 | archived 15x15 complete-game cross-validation; no new games')
g=CV['game_groups'];lab=[x['match'].replace('internal_','int_').replace('recovery','rec') for x in g];z=np.array([[x['W'],x['D'],x['L'],x['failed']] for x in g]);bot=np.zeros(len(g))
for j,k in enumerate(['Win','Draw','Loss','Unresolved']):
 ax[0].bar(range(len(g)),z[:,j],bottom=bot,label=k);bot+=z[:,j]
ax[0].set(xticks=range(len(g)),xticklabels=lab,ylabel='Registered games');ax[0].tick_params(axis='x',rotation=30);leg(ax[0])
a=ax[1];v=np.asarray([x['registered_score_bounds'] for x in g]);a.errorbar(range(len(g)),v.mean(1),yerr=(v[:,1]-v[:,0])/2,fmt='o');a.axhline(.5,color='gray',ls=':');a.set(xticks=range(len(g)),xticklabels=lab,ylabel='Finite dataset score bounds',ylim=(0,1));a.tick_params(axis='x',rotation=30)
save(f,'L12_archived_games_and_failures',['L12','L02'])
# Original ten panels, every value typed, not a pooled score.
f,ax=plt.subplots(4,3,figsize=(14,12));f.suptitle('L02 | complete original panel crosswalk, scoped evidence only')
for a,p in zip(ax.flat,CV['panels']):
 a.axis('off');a.text(.04,.92,p['id']+' '+p['panel'],transform=a.transAxes,fontsize=11,weight='bold',va='top');a.text(.04,.73,f"{p['value']:,}",transform=a.transAxes,fontsize=19,va='top');a.text(.04,.52,p['unit'],transform=a.transAxes,fontsize=9,va='top',wrap=True);a.text(.04,.36,p['status'],transform=a.transAxes,fontsize=8,va='top',weight='bold');a.text(.04,.23,p['limit'],transform=a.transAxes,fontsize=8,va='top',wrap=True)
for a in ax.flat[10:]:a.axis('off')
save(f,'L02_original_ten_panel_typed_report',['L02','L12','L15','L19','L30'])
# Numerical original ten-panel summary, with actual typed axes and explicit partial labels.
f,ax=plt.subplots(4,3,figsize=(14,12));f.suptitle('L02 | Original ensemble panels reconstructed with typed finite observables')
u=read(B/'mqft_restore103_20261129'/'SUMMARY103.json');v=read(B/'mqft_restore104_20261129'/'SUMMARY104.json');w=read(B/'mqft_restore106_20261129'/'SUMMARY106.json')
a=ax[0,0]
for bi,lab in [(0,'0'),(1,'10/3'),(3,'16')]:
 r=[x for x in u['fresh'] if x['bi']==bi];a.plot([x['L'] for x in r],[x['beta_projection'][0][1] for x in r],'o-',ms=3,label='X fit '+lab);a.axhline(r[0]['beta'],ls=':',lw=.6)
a.set(title='L03 conditional vs occupancy slope',xlabel='L',ylabel='Algorithmic beta');leg(a)
a=ax[0,1];ss=u['scaling_selection'];a.bar(['wins/ties','not best'],[sum(x['selected_wins'] for x in ss),sum(not x['selected_wins'] for x in ss)]);a.set(title='L04 held-size model selection',ylabel='Registered comparisons')
a=ax[0,2];c=u['counts'];a.bar(['Identified','Flat'],[c['R87_identified'],c['R87_flat']]);a.set(title='L05 score-law quality',ylabel='Selections')
a=ax[1,0]
for k,l in [(2,'conditional'),(3,'blind')]:
 z=[np.mean([g['rows'][j]['cycle_mean'][k] for g in v['feedback'] if g['eps']>0]) for j in range(4)];a.plot([1,4,16,64],z,'o-',label=l)
a.set(title='L06 matched reference cycle',xlabel='Refresh steps',ylabel='Reference beta W',xscale='log');leg(a)
a=ax[1,1];a.plot([0,10/3,8,16],[x['mean'][5] for x in w['fresh']],'o-');a.set(title='L07 finite curvature; critical unresolved',xlabel='Programmed beta',ylabel='Frozen beta² Fisher')
a=ax[1,2];x=v['native'];a.bar(np.arange(2)-.16,[g['means'][4] for g in x],.32,label='Posterior JS');a.bar(np.arange(2)+.16,[g['means'][5] for g in x],.32,label='Equal prior JS');a.set(title='L08 native label information',xticks=range(2),xticklabels=['g0','g3'],ylabel='nat');leg(a)
a=ax[2,0]
with np.load(B/'mqft_restore101_20261129'/'QUANTUM101.npz') as z:
 m=z['meta'];x=z['values']
 for ar,l in [(0,'plus'),(2,'eraseplus'),(5,'base')]:
  q=x[m[:,3]==ar];a.plot(np.arange(33,45),np.mean(np.sqrt(q[:,:,14]**2+q[:,:,15]**2),0),label=l)
a.set(title='L09 declared instrument coherence',xlabel='Selection clock',ylabel='Transverse Bloch norm');leg(a)
a=ax[2,1];z=read(B/'mqft_restore88_20261128'/'BARRIER88.json');p=[r for r in z['paths'] if r['eligible']];a.hist([[r['height'] for r in p if r.get('event',False)],[r['height'] for r in p if not r.get('event',False)]],bins=16,stacked=True,label=['Hit','Censored']);a.set(title='L10 score barrier, not tunneling',xlabel='Score barrier height',ylabel='At-risk paths');leg(a)
a=ax[2,2];r=read(B/'mqft_restore95_20261128'/'ENTANGLE95.json')['rows']
for j,pr in enumerate(PR):
 q=[sum(x['cut_negativity'][0]>1e-10 for x in r if (x['protocol'],x['mode'],x['depth'],x['xi'])==(pr,'plus81',3,xi)) for xi in [0.,.5,1.]];a.bar(np.arange(3)+(j-.5)*.32,q,.32,label=pr)
a.set(title='L11 declared record cut NPT',xticks=range(3),xticklabels=['0','.5','1'],xlabel='Coherence tag',ylabel='Contexts (first listed cut)');leg(a)
a=ax[3,0];a.axis('off');a.text(.02,.95,'L12: cross-validation\n80 registered, 78 complete, 2 failed\n853 native searches; 471 external moves\nPinned evaluator family, different search\nNo matched wall-cost or Elo claim',transform=a.transAxes,va='top',fontsize=10)
a=ax[3,1];a.axis('off');a.text(.02,.95,'Unresolved physical identifications\nTemperature: none\nCritical points: none\nQuantum tunneling: not measured\nNative quantum coherence: not observed',transform=a.transAxes,va='top',fontsize=10)
a=ax[3,2];a.axis('off');a.text(.02,.95,'L15 / L19 / L30\nDeclared record and SBS bounds\nActual disjoint sequence statistics\nSee companion figures and panel manifest',transform=a.transAxes,va='top',fontsize=10)
save(f,'L02_original_numerical_ensemble_panels',['L02','L12'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L19 | Schmidt compensated swaps of explicit purification, not native envariance')
e=read(S/'ENVARIANCE107.json')
for j,xi in enumerate([0.,.5,1.]):
 for i,pr in enumerate(PR):
  a=ax[i,j]
  for k,l in [(0,'system'),(1,'first record')]:
   for mode,ls in [('plus81','o-'),('base81','x--')]:
    v=[next(x for x in e['groups'] if (x['protocol'],x['mode'],x['depth'],x['xi'])==(pr,mode,d,xi)) for d in [1,2,3]]
    a.plot([1,2,3],[x['ci'][0][k][2] for x in v],ls,label=l+' '+mode)
  a.set(title=pr+f' xi={xi}',xlabel='Record prefix depth',xticks=[1,2,3],ylabel='Compensated Schmidt swap residual');leg(a)
save(f,'L19_declared_purification_compensated_swaps',['L19','L15'])
dump(S/'PLOT_MANIFEST107.json',dict(figures=figs,animations=[],sources={k:sha(S/k) for k in ['RECORD107.json','SEQUENCE107.json','SEQUENCE107.npz','COMPREHENSIVE107.json','ENVARIANCE107.json','SUMMARY107.json','INDEPENDENT107.json','ORIGINAL_SOURCE107.json']},scope='Actual record instrument and native sequence, typed original panel report; physical claims unresolved.'))
print('PLOTS',len(figs),flush=True)
