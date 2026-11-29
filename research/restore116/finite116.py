from common116 import *
s=read(S/'SUMMARY116.json');e={}
# Descriptive size extrapolation at fixed beta and beta=ln n separately.
# No optimization of a critical exponent or transition location; training sizes exclude L21.
# B-scaled endpoint sample covariance is noisy at two reps/root.
groups=s['groups'];fits=[]
def vals(g):
 a=np.array(g['mean_ci'])[0];b=np.array(g['B_covariance_ci'])[0]
 return dict(mean_pmax=float(a[10]),entropy=float(a[7]),occupied=float(a[5]),top=float(a[6]),Btrace=float(b[0,0]),Blow=float(b[0,1]),Bhigh=float(b[0,2]),contact=float(g['contact_ci'][0][0]/g['budget']),predictable_contact=float(g['contact_ci'][0][1]/g['budget']))
for budget in ['fixed','joint']:
 for bi in [0,1,2]:
  gg=sorted([g for g in groups if g['budget_kind']==budget and g['beta_index']==bi and g['h']==0],key=lambda x:x['L']);assert [g['L'] for g in gg]==[13,15,17,19,21]
  n=np.array([g['n'] for g in gg],float);v=[vals(g) for g in gg]
  for field in ['mean_pmax','entropy','occupied','top','Btrace','Blow','Bhigh','predictable_contact']:
   y=np.array([x[field] for x in v]);results=[]
   # Constant; analytic smooth in inverse sqrt(n); fixed powers for growth/decay (single amplitude).
   for name,X in [('constant',np.ones((5,1))),('smooth_inv_sqrt_n',np.c_[np.ones(5),1/np.sqrt(n)]),('power_growth_1_4',n[:,None]**.25),('power_growth_1_2',n[:,None]**.5),('power_decay_1_2',n[:,None]**-.5)]:
    c=np.linalg.lstsq(X[:4],y[:4],rcond=None)[0];pred=float(X[4]@c);results.append(dict(model=name,parameters=len(c),predicted=pred,absolute_error=abs(pred-y[4]),train_RMSE=float(np.sqrt(np.mean((X[:4]@c-y[:4])**2)))))
   fits.append(dict(budget_kind=budget,beta_index=bi,field=field,n=n.astype(int).tolist(),observed=y.tolist(),heldout_L=21,comparisons=results,best=min(results,key=lambda x:x['absolute_error'])['model']))
# Conservative summaries for actual diagnostics, preserve negative findings.
q=[g for g in groups if g['budget_kind']=='joint' and g['h']==0]
r=s['source_response']
def nz(v):return int(v[1]>0 or v[2]<0)
rr=dict(secant_positive=sum(x['actual_secant_ci'][0][0]>0 for x in r),secant_positive_CI=sum(x['actual_secant_ci'][1][0]>0 for x in r),raw_score_positive_CI=sum(x['score_raw_ci'][1][0]>0 for x in r),raw_IS_difference_excludes_zero=sum(nz(np.array(x['raw_IS_minus_actual_ci'])[:,0]) for x in r),SNIS_difference_excludes_zero=sum(nz(np.array(x['SNIS_minus_actual_ci'])[:,0]) for x in r),score_mean_excludes_zero=sum(nz(np.array(x['diagnostic_ci'])[:,0]) for x in r),score_square_bracket_excludes_zero=sum(nz(np.array(x['diagnostic_ci'])[:,2]) for x in r),mean_root_ESS_range=[min(min(x['ESS_root_mean']) for x in r),max(max(x['ESS_root_mean']) for x in r)],null_residual_excludes_zero={k:sum(nz(x[k]) for x in s['null_controls']) for k in ['occ_residual_ci','collision_residual_ci','trace_residual_ci','contact_residual_ci']})
# compare scaled covariance innovation expectation, and raw minus iid null, pointwise intervals.
for g in groups:
 if g['h']!=0:continue
 v=np.array(g['B_covariance_ci']);assert np.all(np.isfinite(v))
dump(S/'FINITE_SIZE116.json',dict(status='DESCRIPTIVE_ONLY',fits=fits,source_diagnostics=rr,scope='Train L13..19, heldout size L21 with nested matched geometry, not independent geometry. Candidate finite-size trend models not critical scaling hypotheses; no critical point or exponent inferred. Absolute error of group mean, no multiplicity claim.'))
print('FINITESIZE',rr)
for bi in [0,1,2]:
 print('JOINT TREND',bi,[(f['field'],f['best'],[round(x['absolute_error'],5) for x in f['comparisons']]) for f in fits if f['budget_kind']=='joint' and f['beta_index']==bi])
