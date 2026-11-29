from common108 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import subprocess
A=read(S/'TRAINING108.json');E=read(S/'EVALUATION108.json');Q=read(S/'SUMMARY108.json');R=read(S/'RELAXATION108.json')
figs=[]
def save(f,n,ids):
 f.tight_layout();p=S/'plots'/n;f.savefig(str(p)+'.png',dpi=145);f.savefig(str(p)+'.pdf');plt.close(f)
 a=Path(str(p)+'.png');b=Path(str(p)+'.pdf')
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True);figs.append(dict(figure=n,ids=ids,png_sha=sha(a),pdf_sha=sha(b)))
def leg(a):a.legend(fontsize=8)
f,ax=plt.subplots(3,2,figsize=(12,10));f.suptitle('L46/L47 | archived actual optimizer updates and separate validation datasets')
for i in [1,2,3]:
 z=[x for x in A['losses'] if x['generation']==i];x=[r['iteration'] for r in z]
 for j,k in enumerate(['policy_loss','value_loss','total_loss']):
  a=ax.flat[j];a.plot(x,[r[k] for r in z],alpha=.45,lw=.7,label=f'g{i} recorded batches');a.set(xlabel='Cumulative recorded optimizer update',ylabel=k);leg(a)
 a=ax[1,1];a.plot(x,[r['learning_rate'] for r in z],label=f'g{i}');a.set(xlabel='Cumulative recorded updates',ylabel='Learning rate',yscale='log');leg(a)
 for j,k in [(0,'policy_loss'),(1,'value_loss')]:
  a=ax[2,j];r=[x for x in A['cuts'] if x['generation']==i]
  for sp,ls in [('train','o-'),('validation','x--')]:a.plot([v['iteration'] for v in r],[v[sp][k] for v in r],ls,ms=3,label=f'g{i} {sp}')
  a.set(xlabel='Cumulative update, dataset boundary kept',ylabel=k);leg(a)
save(f,'L46_L47_actual_optimizer_and_dataset_cuts',['L46','L47'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('L47 | four immutable checkpoints on each fixed validation cohort')
for j,i in enumerate([1,2,3]):
 z=[x for x in E['rows'] if x['dataset']==i]
 for k,l in [(0,'Policy CE'),(2,'Policy KL'),(3,'Value MSE'),(5,'Total')]:
  y=np.array([r['single_ci'] for r in z])[:,:,k];a=ax[0,j];a.plot(range(4),y[:,0],'o-',ms=3,label=l);a.fill_between(range(4),y[:,1],y[:,2],alpha=.12)
 ax[0,j].set(title=f'Validation {i}, {z[0]["games"]} games',xlabel='Checkpoint generation',xticks=range(4),ylabel='Game-weighted loss');leg(ax[0,j])
 a=ax[1,j];v=[r['single_ci'][0] for r in z];a.bar(np.arange(4),[q[1] for q in v],label='Target entropy');a.bar(np.arange(4),[q[2] for q in v],bottom=[q[1] for q in v],label='Policy KL');a.set(xticks=range(4),xlabel='Checkpoint generation',ylabel='CE = H(target) + KL');leg(a)
save(f,'L47_fixed_cohort_checkpoint_transfer',['L46','L47'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('D4 orientation mixture is a diagnostic, not deployed optimization')
for j,i in enumerate([1,2,3]):
 z=[x for x in E['rows'] if x['dataset']==i];a=ax[0,j]
 for k,l in [(0,'CE'),(3,'Value MSE'),(5,'Total')]:
  v=np.array([x['ensemble_gain_over_single_ci'] for x in z])[:,:,k];a.plot(range(4),v[:,0],'o-',ms=3,label=l);a.fill_between(range(4),v[:,1],v[:,2],alpha=.12)
 a.axhline(0,color='gray',ls=':');a.set(title=f'Validation {i}',xticks=range(4),xlabel='Checkpoint',ylabel='Single minus D4 ensemble loss');leg(a)
 a=ax[1,j]
 for k,l in [(0,'CE'),(3,'Value MSE')]:
  v=np.array([x['jensen_gap_ci'] for x in z])[:,:,k];a.plot(range(4),v[:,0],'o-',label=l);a.fill_between(range(4),v[:,1],v[:,2],alpha=.12)
 a.set(xticks=range(4),xlabel='Checkpoint',ylabel='Mean orientation minus ensemble loss');leg(a)
save(f,'L47_orientation_Jensen_and_single_comparison',['L46','L47'])
f,ax=plt.subplots(2,2,figsize=(12,8));f.suptitle('L47 | actual color-paired arena and measured historical command cost')
pairs=['10','21','32','30'];xx=np.arange(4)
for h,dx in [(32,-.17),(128,.17)]:
 z=[next(x for x in A['arena'] if x['tag']==f'a{p}b{h}') for p in pairs];y=np.array([x['score'] for x in z]);c=np.array([x['bootstrap_95'] for x in z]);ax[0,0].errorbar(xx+dx,y,yerr=[y-c[:,0],c[:,1]-y],fmt='o',label=f'B{h}');ax[1,0].bar(xx+dx,[x['cost']['wall_seconds'] for x in z],.32,label=f'B{h}')
for a,l in [(ax[0,0],'Score on matched openings'),(ax[1,0],'Observed command wall seconds')]:a.set(xticks=xx,xticklabels=pairs,xlabel='New vs old generation',ylabel=l);leg(a)
ax[0,0].axhline(.5,color='gray',ls=':');a=ax[0,1];z=np.array([r['difference_ci'] for r in Q['arena']]);a.errorbar(xx,z[:,0],yerr=[z[:,0]-z[:,1],z[:,2]-z[:,0]],fmt='o');a.axhline(0,color='gray',ls=':');a.set(xticks=xx,xticklabels=pairs,ylabel='B128 minus B32 score (paired)')
a=ax[1,1];z=[r for r in A['stats'] if r['tag'].startswith('self')];a.bar([1,2,3],[r['games_per_second'] for r in z]);a.set(xticks=[1,2,3],xlabel='Generation (different budget/workers)',ylabel='Historical games/s incl. I/O')
save(f,'L47_matched_arena_and_cost',['L46','L47'])
f,ax=plt.subplots(2,3,figsize=(13,7));f.suptitle('384 unique initial searches: changed evaluator, same openings and budget')
for g in Q['matched']:
 z=np.array(g['means']);l=f'B{g["budget"]}'
 for a,k in zip(ax.flat,[0,1,2,3,4,8]):a.plot(range(4),z[:,k],'o-',ms=3,label=l)
for a,l in zip(ax.flat,['Visit entropy (nat)','Prior entropy (nat)','Visit-prior KL (nat)','Negative mean root mark','Actual mark variance','Peak visit share']):a.set(xticks=range(4),xlabel='Checkpoint',ylabel=l);leg(a)
save(f,'L47_actual_matched_root_observables',['L47'])
f,ax=plt.subplots(1,2,figsize=(11,4.7));f.suptitle('L44 partial | exact constructed relaxation moment ambiguity, not a fit')
k=np.arange(161);a=ax[0];a.plot(k,R['baseline_cov'],label='Baseline',lw=2)
for r in R['rows']:a.plot(k,r['cov'],label='r='+r['r'])
a.set(xlabel='Lag k',ylabel='C(k)',yscale='log',xlim=(0,160),ylim=(1e-5,1.05));leg(a)
a=ax[1];x=[float(__import__('fractions').Fraction(r['r'])) for r in R['rows']];a.plot([1-v for v in x],[r['tau_numeric'] for r in R['rows']],'o-',label='Exact mixture');a.axhline(float(__import__('fractions').Fraction(R['baseline_tau'])),ls=':',color='gray',label='Baseline');a.set(xscale='log',yscale='log',xlabel='1-r',ylabel='One-sided integrated time');a.invert_xaxis();leg(a)
save(f,'L44_exact_relaxation_moment_ambiguity_partial',['L44'])
dump(S/'PLOT_MANIFEST108.json',dict(figures=figs,animations=[],sources={k:sha(S/k) for k in ['TRAINING108.json','TRAINING_METRICS_ORIGINAL_FORMAT108.json','EVALUATION108.json','EVALUATION108.npz','RELAXATION108.json','SCIENCE_OBLIGATIONS108.json','SUMMARY108.json','INDEPENDENT108.json','ORIGINAL_SOURCE108.json']},scope='Archived training plus fixed validation, exact constructed L44 control; no new optimizer or physical clock.'))
print('PLOTS',len(figs),flush=True)
