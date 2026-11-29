from common112 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import subprocess
A=read(S/'SUMMARY112.json');E=read(S/'EVALUATION112.json');T=read(S/'STRATA112.json')['rows'];G=read(S/'SUPPORT_GAIN112.json')['groups'];figs=[]
fam=['g0','g3','Rapfi'];mods=E['path_models'];lab=[f'{fam[x["family"]]} B{x["budget"]}' for x in A['fresh']]
def save(f,n,ids):
 f.tight_layout();p=S/'plots'/n;f.savefig(str(p)+'.png',dpi=145);f.savefig(str(p)+'.pdf');plt.close(f)
 a=Path(str(p)+'.png');b=Path(str(p)+'.pdf')
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True);figs.append(dict(figure=n,ids=ids,png_sha=sha(a),pdf_sha=sha(b),scope='R112 exact source-scoped frontier support and prospective approximate marked-law diagnostics, no physical timescale or exact downstream closure.'))
f,ax=plt.subplots(1,2,figsize=(11,4.5));f.suptitle('Native wave frontier: exact first-visit repetition vs rare visited-branch duplicates')
rs=[read(S/f'TOPOLOGY_{r}112.json')['counts'] for r in ['old','r110','r111','fresh']];names=['R86','R110','R111','R112']
x=np.arange(4);ax[0].bar(x-.17,[r['unvisited_repeat'] for r in rs],.34,label='Unvisited repeats');ax[0].bar(x+.17,[r['visited_repeat'] for r in rs],.34,label='Visited nonterminal repeats')
ax[0].set(xticks=x,xticklabels=names,yscale='log',ylabel='Actual events');ax[0].legend()
a=ax[1];p=[r['visited_repeat_same_leaf']/r['visited_repeat'] for r in rs];a.bar(x-.17,[1]*4,.34,label='Unvisited same leaf');a.bar(x+.17,p,.34,label='Visited same leaf')
for i,r in enumerate(rs):a.text(i+.17,p[i]+.025,f'{r["visited_repeat_same_leaf"]}/{r["visited_repeat"]}',ha='center',fontsize=8,rotation=20)
a.set(xticks=x,xticklabels=names,ylabel='Fraction of repeat with same leaf',ylim=(0,1.12));a.legend(fontsize=8)
save(f,'L40_L41_wave_frontier_duplicate_structure',['L39','L40','L41','L42','L43'])
f,ax=plt.subplots(2,2,figsize=(12,8));f.suptitle('Projected marked path likelihood: exact support and copy gains, separate tactical design')
x=np.arange(6);a=ax[0,0];y=np.array([r['path_mean_NLL'] for r in A['fresh']])
for j,m in enumerate(mods):a.plot(x,y[:,j],'o-',label=m,ms=4)
a.set(xticks=x,xticklabels=lab,ylabel='Path NLL/event (nat)');a.tick_params(axis='x',rotation=25);a.legend(ncol=3,fontsize=8)
for a,typ in zip([ax[0,1],ax[1,0]],['random','tactical_four']):
 r=[z for z in T if z['kind']=='path' and z['type']==typ];xx=np.arange(6);v=[]
 for g in range(3):
  for b in [64,128]:
   rr=[z['gain_T_vs_M_ci'][0] for z in r if (z['family'],z['budget'])==(g,b)];v.append(rr)
 a.boxplot(v,tick_labels=lab,showmeans=True);a.set(ylabel='T gain over M (nat/event)',title=f'{typ}: all start/horizon condition means');a.tick_params(axis='x',rotation=25)
a=ax[1,1];k=['terminal','unvisited_nonterminal','visited_nonterminal'];v=[sum(r['total_support_gain'][j] for r in G) for j in k]
a.bar(range(3),v);a.set(xticks=range(3),xticklabels=['Terminal','Unvisited nonterm.','Visited nonterm.'],yscale='log',ylabel='Total exact S gain (nat)',title='Full budget from clock0, distinct diagnostic');a.tick_params(axis='x',rotation=15)
save(f,'L16_L43_support_likelihood_stratified',['L16','L38','L40','L41','L43','L48','L49'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('Autonomous finite-horizon prediction, same nine-state endpoint')
for i,b in enumerate([64,128]):
 for j,g in enumerate(range(3)):
  a=ax[i,j];r=next(r for r in E['rollout_groups'] if r['role']=='fresh' and (r['family'],r['budget'])==(g,b));z=[v for v in r['forecasts'] if v['start']==16];h=[v['h'] for v in z];v=np.array([x['scores_ci'] for x in z])
  for m,name in enumerate(E['rollout_models']):
   a.plot(h,v[:,0,m,0],'o-',label=name,ms=3)
   if name in ['M','T']:a.fill_between(h,v[:,1,m,0],v[:,2,m,0],alpha=.12)
  a.set(title=f'{fam[g]} B{b}',xlabel='Horizon (backups)',ylabel='NLL (nat)',xticks=h);a.legend(fontsize=7,ncol=2)
save(f,'L40_L43_autonomous_support_vs_unconstrained',['L37','L39','L40','L43','L44','L48','L49'])
f,ax=plt.subplots(1,2,figsize=(11,4.5));f.suptitle('Simulated support correctness (all prospective particle waves)')
v=np.array(A['simulation_violations']);el=np.array(A['simulation_eligible'])
for j,a in enumerate(ax):
 a.bar(np.arange(6),100*v[:,j]/el[:,j]);a.set(xticks=np.arange(6),xticklabels=mods,ylabel='Violation fraction (%)',title=['Root/depth/terminal support','Unvisited repeat symbol equality'][j])
 for k,n in enumerate(v[:,j]):a.text(k,100*n/el[k,j]+.12,str(n),ha='center',fontsize=8)
 a.set_ylim(0,100 if j else 16)
save(f,'L41_L44_simulated_support_violation_removal',['L40','L41','L42','L43','L44','L48','L49'])
dump(S/'PLOT_MANIFEST112.json',dict(figures=figs,animations=[],sources={f:sha(S/f) for f in ['SUMMARY112.json','EVALUATION112.json','STRATA112.json','SUPPORT_GAIN112.json','SOURCE_CONTRACT112.json','CONTROLS112.json','INDEPENDENT112.json','ORIGINAL_SOURCE112.json']},scope='Four substantive static diagnostics, no figure inflation.'))
print('PLOTS',len(figs),flush=True)
