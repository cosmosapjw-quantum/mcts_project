from common111 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import subprocess
P=read(S/'PATH111.json');R=read(S/'ROLLOUT111.json');U=read(S/'SUPPORT111.json');F=read(S/'SUMMARY111.json')
figs=[];fam=['g0','g3','Rapfi'];M=['C','M','D']
def save(f,n,ids):
 f.tight_layout();p=S/'plots'/n;f.savefig(str(p)+'.png',dpi=145);f.savefig(str(p)+'.pdf');plt.close(f)
 a=Path(str(p)+'.png');b=Path(str(p)+'.pdf')
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True);figs.append(dict(figure=n,ids=ids,png_sha=sha(a),pdf_sha=sha(b),scope='R111 prospective finite marked model; exact initial selector and approximate emission. Independent geometry blocks; no physical timescale or exact downstream closure.'))
def get(v,g,b):return next(x for x in v['groups'] if x['role']=='fresh' and (x['family'],x['budget'])==(g,b))
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('Continuous selector: projected-history action KL and rigorous conditional upper bound')
for i,b in enumerate([64,128]):
 for j,g in enumerate(range(3)):
  a=ax[i,j];r=get(P,g,b);z=[v for v in r['forecasts'] if v['start']==16];h=[x['h'] for x in z]
  a.plot(h,[x['selector_path_upper_empirical_ci'][0] for x in z],'o-',label='Empirical sum of full-history KL')
  a.plot(h,[x['selector_Hoeffding_sum_ci'][0] for x in z],'s-',label='Empirical Hoeffding bound')
  a.plot(h,[(x-4)/72 for x in h],'k:',label='Uniform real-arithmetic bound')
  a.set(title=f'{fam[g]} B{b}, start 16',xlabel='Forecast horizon (backups)',ylabel='Selector-only path bound (nat)',yscale='log',xticks=h);a.legend(fontsize=7)
save(f,'L16_L41_quantized_selector_path_bound',['L16','L41','L42','L43','L38'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('Projected joint action-mark-depth path scores: actual future symbols, no true mark entropy')
for i,b in enumerate([64,128]):
 for j,g in enumerate(range(3)):
  a=ax[i,j];r=get(P,g,b);z=[v for v in r['forecasts'] if v['start']==16];h=[x['h'] for x in z]
  for k,m in enumerate(M):
   x=np.array([v['total_path_per_event_ci'] for v in z])[:,:,k];a.plot(h,x[:,0],'o-',label=m);a.fill_between(h,x[:,1],x[:,2],alpha=.12)
  a.set(title=f'{fam[g]} B{b}, start16',xlabel='Horizon (backups)',ylabel='Projected path NLL / event (nat)',xticks=h);a.legend()
save(f,'L40_L43_projected_marked_path_likelihood',['L40','L41','L43','L48','L49'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('Autonomous endpoint forecast: exact initial state, no observed future inputs')
for i,b in enumerate([64,128]):
 for j,g in enumerate(range(3)):
  a=ax[i,j];z=[v for v in get(R,g,b)['forecasts'] if v['start']==16];h=[x['h'] for x in z];v=np.array([x['scores_ci'] for x in z])
  for k,m in enumerate(R['models']):
   a.plot(h,v[:,0,k,0],'o-',ms=3,label=m)
   if m in ['PV','M']:a.fill_between(h,v[:,1,k,0],v[:,2,k,0],alpha=.12)
  a.set(title=f'{fam[g]} B{b}, start16',xlabel='Horizon (backups)',ylabel='Same nine-state endpoint NLL (nat)',xticks=h);a.legend(fontsize=7)
save(f,'L40_L43_autonomous_continuous_state_forecast',['L37','L39','L40','L43','L44','L48','L49'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('Autonomous prediction of continuous selector probability and mean mark')
for i,b in enumerate([64,128]):
 for j,g in enumerate(range(3)):
  a=ax[i,j];z=[v for v in get(R,g,b)['forecasts'] if v['start']==16];h=[x['h'] for x in z];v=np.array([x['squared_error_ci'][0] for x in z]);c=a.twinx()
  for k,m in enumerate(M):
   l=a.plot(h,v[:,k,2],'o-',ms=3,label=m+' selector p MSE')[0];c.plot(h,v[:,k,1],'s--',ms=3,c=l.get_color(),label=m+' mark MSE')
  a.set(title=f'{fam[g]} B{b}',xlabel='Horizon (backups)',ylabel='Sector-p MSE',xticks=h);c.set_ylabel('Mean-mark MSE')
  if i==0 and j==0:a.legend(fontsize=7,loc='upper left');c.legend(fontsize=7,loc='lower right')
save(f,'L39_L44_continuous_selector_mark_moments',['L39','L41','L42','L44','L38'])
f,ax=plt.subplots(1,2,figsize=(12,4.8));f.suptitle('Downstream approximation residual: observed structural support and joint wave prediction')
z=[x for x in U['groups'] if x['role']=='fresh'];lab=[f'{fam[x["family"]]} B{x["budget"]}' for x in z];a=ax[0];x=np.arange(6)
for j,m in enumerate(M):a.bar(x+(j-1)*.25,[v['mean_off_support'][j] for v in z],.24,label=m)
a.set(xticks=x,xticklabels=lab,yscale='log',ylabel='Mean model mass at depth >1\nfirst unvisited action, observed violations 0');a.tick_params(axis='x',rotation=30);a.legend()
a=ax[1];rows=[(g,b,v) for g in range(3) for b in [64,128] for v in get(R,g,b)['first_wave']];x=np.arange(len(rows));a.plot(x,[v['PV_joint_score'][0][0] for g,b,v in rows],'ko-',ms=3,label='R110 PV');
for j,m in enumerate(M):a.plot(x,[v['models'][j]['joint_score'][0][0] for g,b,v in rows],'o-',ms=3,label=m)
a.set(xticks=x,xticklabels=[f'{fam[g]} {b}/{v["start"]}' for g,b,v in rows],ylabel='Joint count/mean-mark bin NLL (nat)');a.tick_params(axis='x',rotation=70,labelsize=7);a.legend(fontsize=8)
save(f,'L41_L43_structural_support_and_joint_wave',['L40','L41','L43','L44','L48','L49'])
dump(S/'PLOT_MANIFEST111.json',dict(figures=figs,animations=[],sources={f:sha(S/f) for f in ['PATH111.json','ROLLOUT111.json','SUMMARY111.json','SUPPORT111.json','CONTROLS111.json','INDEPENDENT111.json','ORIGINAL_SOURCE111.json']},scope='Five distinct scientific diagnostic pairs; no acceptance inflation.'))
print('PLOTS',len(figs),flush=True)
