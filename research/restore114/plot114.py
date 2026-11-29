from common114 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import subprocess
A=read(S/'SPATIAL114.json');S0=read(S/'SUMMARY114.json');T=read(S/'TRANSFER114.json');R=read(S/'RECORD114.json');figs=[]
def save(f,n,ids,scope):
 f.tight_layout();p=S/'plots'/n;f.savefig(str(p)+'.png',dpi=150);f.savefig(str(p)+'.pdf');plt.close(f)
 a=Path(str(p)+'.png');b=Path(str(p)+'.pdf')
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True);figs.append(dict(figure=n,ids=ids,png_sha=sha(a),pdf_sha=sha(b),scope=scope))
sc='Q36 explicit declared spatial pure-state entanglement; actual frozen selector fields, controlled coherent preparation and independent geometry. No native physical quantum identification.'
f,ax=plt.subplots(2,3,figsize=(15,8.5));f.suptitle('Q36 | Corrected spatial entanglement scaling: explicit state families, no mock entropy')
u=S0['uniform'];l=[r['L'] for r in u]
a=ax[0,0]
for k,label in [('S_local','Local matchings (mean S)'),('S_far','Distant pairing'),('S_fock','Four-boson coherent lift')]:a.loglog(l,[r[k] for r in u],'o-',label=label)
a.set(xlabel='L (independent reference size)',ylabel='Half-strip entropy (nat)',title='Area / volume / bounded');a.legend(fontsize=8)
a=ax[0,1];x=np.arange(5);fits=[r for r in S0['geometry_fits'] if r['phi']==np.pi/2]
for j,(typ,pred,mark) in enumerate([('local',0,'o'),('local',1,'s'),('far',0,'o'),('far',1,'s')]):
 rr=[r for r in fits if r['target']==typ];a.plot(x,[r['scores'][pred]['heldout_RMSE'] for r in rr],mark+'-',label=f'{typ} / '+['area','volume'][pred])
a.set(xlabel='Native selector beta index',ylabel='Held-out L21 RMSE (nat)',yscale='log',xticks=x,title='Unweighted geometry fit, L13–19 only');a.legend(fontsize=7)
a=ax[0,2];sp=[r for r in A['spectra'] if r['L']==21 and r['phi']==np.pi/2]
for r in sp:
 p=np.array(r['top64']);i=p>0;a.semilogy(np.arange(1,len(p)+1)[i],p[i],'o-',ms=2,label=f'{r["kind"].replace("local_crossing_matching","local")}, beta{r["beta_index"]}')
a.set(xlabel='Leading Schmidt eigenvalue rank',ylabel='Eigenvalue',title='L21 actual fields, exact factorized spectrum');a.legend(fontsize=7)
a=ax[1,0];g=S0['groups']
for b in [0,1,2,3,4]:
 rr=[r for r in g if r['phi']==np.pi/2 and r['beta']==b];x=[r['L'] for r in rr];y=[r['mean_ci'][0][1]/(r['L']/4) for r in rr];a.plot(x,y,'o-',ms=3,label=f'beta{b}')
a.axhline(u[0]['s'],ls=':',color='gray',label='Uniform all legal');a.set(xlabel='Native board L',ylabel='4 mean local S / boundary length',title='Finite-size and field/occupancy effects');a.legend(fontsize=7)
a=ax[1,1]
for r in S0['fermion']:
 q=r['half'];a.semilogx([v['L'] for v in q],[v['S_row'] for v in q],'o-',label=f'Chain dimerization {r["delta"]}')
a.set(xlabel='Independent chain length L',ylabel='Entropy per row (nat)',title='Defined gapless vs gapped reference');a.legend(fontsize=8)
a=ax[1,2];q=S0['native_descriptive_slopes'];q=[r for r in q if r['phi']==np.pi/2];x=np.arange(5)
a.plot(x,[r['local'] for r in q],'o-',label='Native-field local');a.plot(x,[r['far'] for r in q],'s-',label='Native-field far');a.axhline(1,ls=':',c='gray',label='Uniform area 1');a.axhline(2,ls='--',c='gray',label='Uniform volume 2')
a.set(xlabel='Native selector beta index',ylabel='Descriptive log–log slope',title='Geometric slopes, not critical exponents',xticks=x);a.legend(fontsize=7)
save(f,'Q36_entropy_scaling_actual_spatial_states',['Q36'],sc)
f,ax=plt.subplots(2,2,figsize=(11,8));f.suptitle('Q36 | Same classical populations, distinct spatial preparations')
a=ax[0,0]
for b in [0,3]:
 q=[r for r in S0['groups'] if r['phi']==np.pi/2 and r['beta']==b];x=[r['L'] for r in q]
 for k,l in [(0,'Fock S'),(1,'local S'),(2,'far S'),(3,'visit Shannon H')]:
  a.plot(x,[r['mean_ci'][0][k] for r in q],'o-',ms=3,label=f'{l}, beta{b}')
a.set(xlabel='Native L',ylabel='Separate observables (nat)',title='Native fixed-wave lift vs Poissonized state');a.legend(fontsize=7,ncol=2)
a=ax[0,1];q=S0['rectangles'];x=np.arange(3);keys=['rect_2x6','rect_3x4','rect_3x5'];a.bar(x-.18,[q[k]['local'] for k in keys],.36,label='Local');a.bar(x+.18,[q[k]['far'] for k in keys],.36,label='Far');a.set(xticks=x,xticklabels=[f'{k[5:]}\nA={q[k]["area"]}, V={q[k]["volume"]}' for k in keys],ylabel='Entropy (nat)',title='Uniform L48: vary area and volume separately');a.legend()
a=ax[1,0]
for phi in [np.pi/2,np.pi]:
 q=[r for r in S0['groups'] if r['phi']==phi and r['L']==21];x=np.arange(5);a.plot(x,[r['mean_ci'][0][6] for r in q],'o-',label=f'phi={phi/np.pi:g} pi')
a.axhline(0,ls=':',c='gray',label='Dephased / phi0');a.set(xticks=x,xlabel='Selector beta index',ylabel='Max crossing-pair negativity, root mean',title='Mixed-state witness vs pure preparations');a.legend(fontsize=8)
a=ax[1,1]
for phi in [np.pi/2,np.pi]:
 q=[r for r in S0['groups'] if r['phi']==phi and r['L']==21];a.plot(x,[r['mean_ci'][0][5] for r in q],'o-',label=f'phi={phi/np.pi:g} pi')
a.axhline(0,ls=':',c='gray',label='Dephased / phi0');a.set(xticks=x,xlabel='Selector beta index',ylabel='Fixed imaginary-coherence probe',title='Phase-sensitive readout (declared model)');a.legend(fontsize=8)
save(f,'Q36_native_diagonal_and_spatial_cut_controls',['Q36','Q35','Q37','Q45'],sc+' Same-diagonal controls and fixed probe.')
f,ax=plt.subplots(1,2,figsize=(10.5,4.4));f.suptitle('STAT-TRANSFER-04 | Unrestricted fixed-mixture obstruction')
a=ax[0];J=np.array([r['J'] for r in T['bounds']]);a.plot(J,J,'k-',label='Two legal: exact W')
a.plot(J,[r['W4_upper'] for r in T['bounds']],'k:',label='Four legal: rigorous upper bound')
for r in T['groups']:
 if r['legal']==4:a.plot(J,r['W'],'o-',label=f'Empirical g{[0,3][r["family"]]}, four legal')
a.set(xlabel='Count source J',ylabel='W(J,0)',title='B128, beta10/3, same evaluator');a.legend(fontsize=7)
a=ax[1];a.plot(J,[r['minimax_error'] for r in T['bounds']],'o-');a.set(xlabel='J',ylabel='Worst-case error lower bound (nat)',title='Any root-independent W');a.grid(alpha=.2)
save(f,'L16_Q32_fixed_reference_transfer_obstruction',['L16','Q32','G07'],'Exact valid-root unrestricted transfer counterexample; near-full roots outside ordinary training domain. Native 32 actual histories descriptive, not population equality.')
f,ax=plt.subplots(1,2,figsize=(11,4.4));f.suptitle('Q-RECORD-03 | Observational equivalence is not coherent-state identification')
a=ax[0];q=R['rows'];x=np.array([r['block_success'] for r in q]);y=np.array([r['conditional_negativity'] for r in q]);a.scatter(x,y,s=6,alpha=.6,label='Coherent copy');a.axhline(0,ls=':',c='gray',label='Dephased copy');a.set(xscale='log',xlabel='Actual two-history block probability',ylabel='Conditional negativity',title='Same native diagonal, different entanglement');a.legend()
a=ax[1];b=sorted(set(r['beta_index'] for r in q));co=[np.mean([r['weighted_probe'] for r in q if r['beta_index']==i]) for i in b];a.plot(b,co,'o-',label='Coherent, weighted by block success');a.axhline(0,ls=':',c='gray',label='Dephased');a.set(xlabel='Selector beta index',xticks=b,ylabel='Success-weighted noncommuting probe',title='Different declared probe outcomes');a.legend(fontsize=8)
save(f,'Q35_Q45_same_record_nonidentification',['L15','Q25','Q35','Q37','Q45'],'Causal coherent/dephased history-copy alternatives under identical classical trajectory law; no native phase measurement.')
dump(S/'PLOT_MANIFEST114.json',dict(figures=figs,animations=[],sources={f:sha(S/f) for f in ['SPATIAL114.json','SUMMARY114.json','TRANSFER114.json','RECORD114.json','BLOCKER_AUDIT114.json','INDEPENDENT114.json','ORIGINAL_SOURCE114.json','CONTROLS114.json']},scope='Four new substantive scientific pairs, including canonical corrected Q36 replacement.'))
print('PLOTS',len(figs),flush=True)
