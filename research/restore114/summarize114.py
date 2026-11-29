from common114 import *
from collections import defaultdict,Counter
from math import log
A=read(S/'SPATIAL114.json');T=read(S/'TRANSFER114.json');R=read(S/'RECORD114.json');v=read(S/'INDEPENDENT114.json');e={}
rows=[]
for s in A['states']:
 for r in s['rows']:rows.append(dict(L=s['L'],core=s['core'],arm=s['arm'],rep=s['rep'],beta=s['beta_index'],phi=s['phi'],**r))
assert len(rows)==22400 and len(A['states'])==1600
# Unweighted geometry descriptors fit on L13..19; L21 is not used in fitting.
fits=[]
for phi in [np.pi/2,np.pi]:
 for beta in range(5):
  tr=[r for r in rows if r['phi']==phi and r['beta']==beta and r['L']<21];te=[r for r in rows if r['phi']==phi and r['beta']==beta and r['L']==21]
  for target in ['local','far']:
   z=np.array([r[target] for r in tr]);y=np.array([r[target] for r in te]);scores=[]
   for pred in ['area','volume']:
    x=np.array([r[pred] for r in tr]);c=float(x@z/(x@x));x0=np.array([r[pred] for r in te]);r=(c*x0-y)**2
    root=np.array([r[np.array([t['core']==k for t in te])].mean() for k in range(8)])
    scores.append(dict(predictor=pred,coefficient=c,heldout_RMSE=float(np.sqrt(r.mean())),heldout_root_MSE=root.tolist()))
   diff=np.array(scores[1]['heldout_root_MSE'])-np.array(scores[0]['heldout_root_MSE'])
   fits.append(dict(phi=float(phi),beta=beta,target=target,train_cut_cases=len(tr),test_cut_cases=len(te),scores=scores,area_gain_MSE_CI=ci(diff).tolist()))
# Mean per size/phase/beta, half-strip, not a critical exponent.
groups=[]
for L in [13,15,17,19,21]:
 for phi in [np.pi/2,np.pi]:
  for beta in range(5):
   rr=[r for r in rows if r['L']==L and r['phi']==phi and r['beta']==beta and r['cut']==f'strip_{L//2}'];assert len(rr)==32
   fields=['occupancy_pure','local','far','native_visit_H','native_p_H','phase_probe_mean','local_neg_max','far_neg_max']
   root=np.array([[np.mean([r[f] for r in rr if r['core']==k]) for f in fields] for k in range(8)])
   groups.append(dict(L=L,phi=float(phi),beta=beta,fields=fields,mean_ci=ci(root).tolist(),roots=8,states=len(rr)))
uni=[]
for r in A['uniform']:
 L=r['L'];q=next(x for x in r['rows'] if x['cut']==f'strip_{L//2}');uni.append(dict(L=L,area=q['area'],volume=q['volume'],S_local=q['local'],S_far=q['far'],S_fock=q['occupancy_pure'],s=r['pair_entropy'],area_residual=q['local']-r['pair_entropy']*q['area']/4,volume_residual=q['far']-r['pair_entropy']*q['volume']))
L=np.array([x['L'] for x in uni]);sl=float(np.polyfit(np.log(L),np.log([x['S_local'] for x in uni]),1)[0]);sv=float(np.polyfit(np.log(L),np.log([x['S_far'] for x in uni]),1)[0]);ck(e,'uniform_geometric_exponent',[sl,sv],[1,2])
# Native half-strip descriptive slope across all 5 sizes (not universal).
slopes=[]
for phi in [np.pi/2,np.pi]:
 for beta in range(5):
  rr=[x for x in groups if x['phi']==phi and x['beta']==beta];m=np.array([x['mean_ci'][0] for x in rr]);l=np.log([x['L'] for x in rr]);slopes.append(dict(phi=float(phi),beta=beta,local=float(np.polyfit(l,np.log(np.maximum(1e-300,m[:,1])),1)[0]),far=float(np.polyfit(l,np.log(np.maximum(1e-300,m[:,2])),1)[0])))
ff=[]
for delta in [0,.6]:
 z=[x for x in A['fermion_reference'] if x['delta']==delta];ent=[dict(L=r['L'],gap=r['gap'],S_row=next(v['entropy'] for v in r['values'] if v['w']==r['L']//2),S_stack=next(v['stack_entropy'] for v in r['values'] if v['w']==r['L']//2)) for r in z]
 b=np.polyfit(np.log([r['L'] for r in ent[-4:]]),[r['S_row'] for r in ent[-4:]],1);ff.append(dict(delta=delta,half=ent,tail_log_slope=float(b[0])))
# Equal volume versus equal area controls (even L48 uniform data).
r=A['uniform'][-1];rect={x['cut']:x for x in r['rows'] if x['cut'] in ['rect_2x6','rect_3x4','rect_3x5']}
assert rect['rect_2x6']['volume']==rect['rect_3x4']['volume'] and rect['rect_2x6']['area']==rect['rect_3x5']['area']
ck(e,'same_area_entropy',rect['rect_2x6']['local'],rect['rect_3x5']['local'])
ck(e,'same_volume_entropy',rect['rect_2x6']['far'],rect['rect_3x4']['far'])
record=dict(n=len(R['rows']),success_min=min(x['block_success'] for x in R['rows']),success_max=max(x['block_success'] for x in R['rows']),mean_success=float(np.mean([x['block_success'] for x in R['rows']])),conditional_neg_min=min(x['conditional_negativity'] for x in R['rows']),conditional_neg_max=max(x['conditional_negativity'] for x in R['rows']),mean_weighted_neg=float(np.mean([x['weighted_negativity'] for x in R['rows']])),mean_weighted_probe=float(np.mean([x['weighted_probe'] for x in R['rows']])))
assert all(x['conditional_negativity']>0 for x in R['rows'])
result=dict(status='PASS_SCOPED',counts=v['counts'],checks=e,geometry_fits=fits,groups=groups,uniform=uni,uniform_exponents=[sl,sv],native_descriptive_slopes=slopes,fermion=ff,rectangles=rect,record=record,transfer=dict(bounds=T['bounds'],groups=T['groups']),Q36_acceptance='ACCEPTED_CORRECTED_SCOPED',negative_dispositions=['STAT-TRANSFER-04','Q-RECORD-03'],scope='Original Q36 declared spatial coherent family and actual vN spectra; native physical identification not certified. Two negative claim dispositions explicitly distinguished from positive scientific identification.')
dump(S/'SUMMARY114.json',result)
print('SUMMARY counts',v['counts'], 'uniform',uni,'exponents',sl,sv,flush=True)
print('FIT pi/2',[(f['beta'],f['target'],[s['heldout_RMSE'] for s in f['scores']]) for f in fits if f['phi']==np.pi/2],flush=True)
print('GROUPS pi/2 beta0 and beta3',[(x['L'],x['beta'],x['mean_ci'][0][:5]) for x in groups if x['phi']==np.pi/2 and x['beta'] in [0,3]],flush=True)
print('RECORD',record,'FERMION',ff,'rectangles',[(k,x['volume'],x['area'],x['local'],x['far']) for k,x in rect.items()],flush=True)
