from acquire124 import S,R,read,sha,dump
import numpy as np
from scipy.stats import t as student
import csv,math,time
def savecsv(n,rows):
 with (S/n).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def summary(rr,k):
 blocks=[float(np.mean([r[k] for r in rr if r['g']==g])) for g in sorted({r['g'] for r in rr})]
 return dict(mean=float(np.mean(blocks)),se=float(np.std(blocks,ddof=1)/np.sqrt(len(blocks))) if len(blocks)>1 else 0.,blocks=blocks)
def main():
 st=time.monotonic();fr=read(S/'FORECAST_RECEIPT124.json');ex=read(S/'EXTRACT124.json');assert sha(S/'FORECAST124.npz')==fr['output_sha']
 assert all(sha(S/k)==v for k,v in fr['inputs'].items());assert sha(S/'TARGETS124.json')==ex['files']['TARGETS124.json']
 xs=read(S/'PREFIXES124.json');tgt={x['key']:x for x in read(S/'TARGETS124.json')};d=np.load(S/'FORECAST124.npz');assert list(d['keys'])==[x['key'] for x in xs]
 rows=[];maxnorm=0.
 def loss(p,cap,y):
  assert np.min(p)>=0 and np.max(p[cap+1:],initial=0)<1e-12
  return -math.log((1-R['smoothing'])*p[y]+R['smoothing']/(cap+1))
 for i,x in enumerate(xs):
  assert x['initial_K']>0
  for j,h in enumerate(R['horizons']):
   y=tgt[x['key']]['D'][j];cap=min(4*h,x['n']-x['initial_K']);assert 0<=y<=cap
   ps=[d['baseline'][i,j],d['models'][i,0,j],d['models'][i,1,j]]
   if h==1:assert np.array_equal(ps[0],ps[1]) and np.array_equal(ps[0],ps[2])
   r=dict(key=x['key'],g=x['g'],beta_index=x['beta_index'],beta=x['beta'],rep=x['rep'],clock=x['t'],horizon=h,observed=y)
   for name,p in zip(['base','empirical','field'],ps):
    maxnorm=max(maxnorm,abs(float(p.sum())-1));assert abs(p.sum()-1)<1e-10
    mu=float(np.arange(17)@p);r.update({name+'_mean':mu,name+'_bias':(mu-y)/(4*h),name+'_mae':abs(mu-y)/(4*h),name+'_loss':loss(p,cap,y),name+'_zero':int(p[y]==0)})
   r['delta_base']=r['field_loss']-r['base_loss'];r['delta_empirical']=r['field_loss']-r['empirical_loss'];r['empirical_delta_base']=r['empirical_loss']-r['base_loss']
   if h>1:
    h0=d['hist'][i,:, :,j]/R['particles'];assert np.array_equal(ps[1],h0[0].mean(0)) and np.array_equal(ps[2],h0[1].mean(0))
    b=[loss(p,cap,y) for p in h0[1]];e=[loss(p,cap,y) for p in h0[0]]
    r['mc_bias_half']=float((h0[1,0]-h0[1,1])@np.arange(17)/2/(4*h));r['mc_base_half']=(b[0]-b[1])/2;r['mc_emp_half']=((b[0]-e[0])-(b[1]-e[1]))/2
   else:r['mc_bias_half']=r['mc_base_half']=r['mc_emp_half']=0.
   rows.append(r)
 groups=[]
 for bi in [1,2]:
  for h in R['horizons']:
   rr=[r for r in rows if (r['beta_index'],r['horizon'])==(bi,h)];assert len(rr)==16
   metrics={k:summary(rr,k) for k in ['base_bias','empirical_bias','field_bias','base_mae','empirical_mae','field_mae','base_loss','empirical_loss','field_loss','delta_base','delta_empirical','empirical_delta_base']}
   mcb,mcl,mce=[float(np.sqrt(sum(r[k]**2 for r in rr))/len(rr)) for k in ['mc_bias_half','mc_base_half','mc_emp_half']]
   tcrit=float(student.ppf(.975,3));b=metrics['field_bias'];u=metrics['delta_base'];v=metrics['delta_empirical']
   finite=h>1 and abs(b['mean'])+2*mcb<=.05 and u['mean']<0 and v['mean']<0
   robust=h>1 and abs(b['mean'])+tcrit*b['se']+2*mcb<=.05 and u['mean']+tcrit*u['se']+2*mcl<0 and v['mean']+tcrit*v['se']+2*mce<0
   groups.append(dict(beta_index=bi,horizon=h,metrics=metrics,mc_bias_se=mcb,mc_base_se=mcl,mc_empirical_se=mce,finite_gate=bool(finite),robust_gate=bool(robust),interpretation='EXACT_CONTROL' if h==1 else 'ROBUST_SCOPED' if robust else 'FINITE_COHORT_ONLY' if finite else 'FAIL_FINITE_GATE'))
 with (S/'FIRST_MARKS124.csv').open() as f:
  marks=list(csv.DictReader(f))
 for r in marks:
  for k in r:r[k]=float(r[k])
 mark_groups=[]
 for label,subset in [('all_first',marks),('post_prefix',[r for r in marks if 16<=r['clock']<32 or 64<=r['clock']<80])]:
  for bi in [1,2]:
   rr=[r for r in subset if int(r['beta_index'])==bi];assert len({r['g'] for r in rr})==4
   metrics={k:summary(rr,k) for k in ['observed','field_mean','empirical_mean','field_error','empirical_error','field_mse','empirical_mse','field_brier','empirical_brier','negative','field_negative','empirical_negative']}
   rr2=[dict(r,delta_mse=r['field_mse']-r['empirical_mse'],delta_brier=r['field_brier']-r['empirical_brier'],field_mae=abs(r['field_error']),empirical_mae=abs(r['empirical_error'])) for r in rr]
   metrics.update({k:summary(rr2,k) for k in ['delta_mse','delta_brier','field_mae','empirical_mae']})
   mark_groups.append(dict(subset=label,beta_index=bi,events=len(rr),metrics=metrics))
 savecsv('VALIDATION124.csv',rows)
 out=dict(status='COMPLETE_SCOPED',comparisons=len(rows),mark_groups=mark_groups,groups=groups,finite_passes=sum(g['finite_gate'] for g in groups),robust_passes=sum(g['robust_gate'] for g in groups),max_pmf_normalization=maxnorm,zero_hits={k:sum(r[k+'_zero'] for r in rows) for k in ['base','empirical','field']},files={'VALIDATION124.csv':sha(S/'VALIDATION124.csv')},input_forecast=fr['output_sha'],input_target=ex['files']['TARGETS124.json'],seconds=time.monotonic()-st,scope='Prospective four new geometry blocks; target isolated from forecasts. Four queries/action empirical field not exact mark distribution. MC half-difference diagnostics; descriptive t3 intervals.')
 dump(S/'EVALUATION124.json',out)
 for g in groups:
  m=g['metrics'];print('FORECAST',g['beta_index'],g['horizon'],g['interpretation'],'bias',m['field_bias']['mean'],'base',m['base_bias']['mean'],'emp',m['empirical_bias']['mean'],'loss delta base/emp',m['delta_base']['mean'],m['delta_empirical']['mean'],'SE',m['delta_base']['se'],m['delta_empirical']['se'])
 for g in mark_groups:
  m=g['metrics'];print('MARK',g['subset'],g['beta_index'],g['events'],'mean',m['observed']['mean'],m['field_mean']['mean'],m['empirical_mean']['mean'],'MSE',m['field_mse']['mean'],m['empirical_mse']['mean'],'deltaSE',m['delta_mse']['se'],'brier',m['field_brier']['mean'],m['empirical_brier']['mean'])
 print('EVALUATION',out['finite_passes'],out['robust_passes'],out['zero_hits'])
if __name__=='__main__':main()
