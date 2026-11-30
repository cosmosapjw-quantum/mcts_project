from pathlib import Path
import json,csv,hashlib,math,collections,time
import numpy as np
from scipy.stats import t as student
S=Path(__file__).resolve().parent;B=S.parent
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for c in iter(lambda:f.read(8<<20),b''):h.update(c)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n')
def rows(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
def write(p,rr):
 with Path(p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rr[0]),lineterminator='\n');w.writeheader();w.writerows(rr)
R=read(S/'REGISTRATION.json');assert sha(S/'THEORY_REGISTERED129.md')==R['contract_sha']
LS=[13,15,17,19,21];BT=[0.,10/3,8.,16.];TC=float(student.ppf(.975,7))
def stage(k,f):
 d=list(B.glob(f'mqft_restore{k}_20*'));assert len(d)==1
 p=d[0]/f;assert sha(p)==R['source_hashes'][str(p.relative_to(B))]
 return p
def stats(x):
 x=np.asarray(x,float);assert x.shape==(8,)
 m=float(x.mean());se=float(x.std(ddof=1)/math.sqrt(8))
 return dict(mean=m,se=se,lo=m-TC*se,hi=m+TC*se,blocks=x.tolist())
def uniform(n,t):
 rho=t/n;q=1-1/n;a=-math.expm1(t*math.log1p(-1/n))
 # Exact occupancy variance normalized by n^2. Pair absence difference stable.
 c=q**(2*t)*math.expm1(t*math.log1p(-1/(n-1)**2)) if n>2 else ((1-2/n)**t-q**(2*t))
 var=(n*a*(1-a)+n*(n-1)*c)/n**2
 lim=-math.expm1(-rho);bound=math.exp(-rho)*rho/(2*(n-1))
 assert -1e-14<=a-lim<=bound+1e-14 and var>=-1e-14
 return a,var,lim,bound
def main():
 st=time.monotonic();assert all(sha(B/p)==h for p,h in R['source_hashes'].items())
 a76=read(stage(76,'CRITICAL76.json'));a87=read(stage(87,'CRITICAL87.json'));a99=read(stage(99,'FITS99.json'));a106=read(stage(106,'PHASE106.json'));a116=read(stage(116,'SUMMARY116.json'));a128=read(stage(128,'EVALUATION128.json'))
 peaks=a76['peaks'];peak_summary={o:dict(total=len([z for z in peaks if z['observable']==o]),interior=sum(z['interior'] for z in peaks if z['observable']==o),positions={str(v):sum(z['observable']==o and z['beta']==v for z in peaks) for v in BT}) for o in ['capacity','chi_top','chi_fixed']}
 s76=[]
 for z in a76['groups']:
  s76.append(dict(L=z['L'],B=z['B'],arm=z['arm'],beta=z['beta'],means={k:z['means'][k] for k in ['top','capacity','chi_top','chi_fixed','entropy','conditional_H','low','high','null_low','null_high','legal','trace']},ci={k:z['ci'][k] for k in ['top','capacity','chi_top','chi_fixed','entropy','conditional_H','low','high','trace']},ratio=z['ratio'],ratio_bootstrap=z['ratio_bootstrap'],null_ratio=z['null_ratio'],binder=z['binder'],binder_bootstrap=z['binder_bootstrap']))
 assert len(s76)==80
 # Q15 source loss demonstration using illustrative actual R76 curves, no fit.
 y=np.array([[next(z['means']['top'] for z in s76 if (z['L'],z['B'],z['arm'],z['beta'])==(L,64,1,b)) for b in BT] for L in LS]);exps=np.linspace(.1,2,20);cost=[];err=0
 for x in exps:
  scale=np.array(LS,dtype=float)**x;v=y*scale[:,None];vs=(y+np.arange(5)[:,None]*.25)*scale[:,None]
  old=float(v.var(1).sum());shift=float(vs.var(1).sum());closed=float(np.sum(scale**2*y.var(1)));err=max(err,abs(old-closed),abs(old-shift))
  cost.append(dict(exponent=float(x),legacy_loss=old,shifted_legacy_loss=shift,between_size_scatter=float(v.var(0).mean()),legacy_derivative=float(np.sum(2*np.log(LS)*scale**2*y.var(1)))))
 assert np.all(np.diff([z['legacy_loss'] for z in cost])>0) and err<1e-9
 constant=np.broadcast_to(np.arange(5)[:,None],(5,4));assert constant.var(1).sum()==0 and constant.var(0).mean()>0
 write(S/'COLLAPSE_OBJECTIVE129.csv',cost)
 # Published model comparisons, identical tests, no refit or pooling.
 model=[]
 for z in a87['gates']:
  v=z['errors'];m=min(v['smooth'],v['crossover']);assert z['critical_win']==(v['critical']<m)
  model.append(dict(stage=87,arm=z['arm'],cohort=z['cohort'],h=64,observable=z['observable'],critical=v['critical'],best_noncritical=m,ratio=v['critical']/m,win=z['critical_win']))
 for z in a99['comparisons']:
  v=z['RMSE'];m=min(v[k] for k in ['smooth','crossover','entropy_shift']);assert z['critical_win_all']==(v['critical_width']<m)
  model.append(dict(stage=99,arm=z['arm'],cohort=z['cohort'],h=z['h'],observable=z['observable'],critical=v['critical_width'],best_noncritical=m,ratio=v['critical_width']/m,win=z['critical_win_all']))
 write(S/'MODEL_COMPARISON129.csv',model)
 models=dict(R87_total=8,R87_wins=sum(z['win'] for z in model if z['stage']==87),R87_crossing_cases=len(a87['crossings']),R87_common=sum(bool(z['common_brackets']) for z in a87['crossings']),R87_max_bootstrap=max(z['bootstrap_common_fraction'] for z in a87['crossings']),R99_total=48,R99_wins=sum(z['win'] for z in model if z['stage']==99),R99_h64_total=sum(z['stage']==99 and z['h']==64 for z in model),R99_h64_wins=sum(z['win'] for z in model if z['stage']==99 and z['h']==64),R99_dev_selected_CI_critical_favored=sum(z['critical_minus_dev_selected_mse_ci'][2]<0 for z in a99['comparisons']),R99_dev_selected_CI_noncritical_favored=sum(z['critical_minus_dev_selected_mse_ci'][1]>0 for z in a99['comparisons']))
 # Primary reference ratios and exponents; box intervals, no unearned independence.
 nu,eta=R['reference']['nu'],R['reference']['eta'];dn,de=R['reference']['nu_error'],R['reference']['eta_error']
 def ex(n,e):return np.array([n,e,n*(1+e)/2,n*(2-e),2-3*n,(1+e)/2,2-e])
 ref=ex(nu,eta);corners=np.array([ex(n,e) for n in [nu-dn,nu+dn] for e in [eta-de,eta+de]])
 guide=np.array([.85,.15,.42,1.57,-.41,.42/.85,1.57/.85]);lo=np.array([.8,.12,.38,1.49,-.51,.38/.9,1.49/.9]);hi=np.array([.9,.18,.46,1.65,-.31,.46/.8,1.65/.8])
 refrows=[dict(name=k,guide=float(guide[i]),guide_lo=float(lo[i]),guide_hi=float(hi[i]),reference=float(ref[i]),reference_lo=float(corners[:,i].min()),reference_hi=float(corners[:,i].max()),reference_type='primary numerical estimate' if i<2 else 'derived standard 3D Ising scaling relation',guide_disjoint=bool(hi[i]<corners[:,i].min() or lo[i]>corners[:,i].max())) for i,k in enumerate(['nu','eta','beta_crit','gamma','alpha','beta_over_nu','gamma_over_nu'])]
 assert all(z['guide_disjoint'] for z in refrows[:5]);write(S/'ISING_REFERENCE129.csv',refrows)
 # R106 fixed-score vs adaptive finite data and R116 independent full budget groups.
 phase=[]
 for z in a106['groups']:
  if (z['cohort'],z['arm'],z['budget'],z['h'])!=(2,1,64,64) or z['bi'] not in [0,1,3]:continue
  fields=a106['fields'];names=['entropy','beta2F','native_surprisal','Xentropy_norm','Fisher']
  phase.append(dict(L=z['L'],bi=z['bi'],beta={0:0.,1:10/3,3:16.}[z['bi']],actual={k:[c[fields.index(k)] for c in z['ci']] for k in names},frozen_beta_grid=a106['grid'],frozen_beta2F=[ [t[5] for t in c] for c in z['frozen_ci']],frozen_entropy=[[t[4] for t in c] for c in z['frozen_ci']]))
 assert len(phase)==15
 full=[]
 for z in a116['groups']:
  if z['h']!=0:continue
  full.append(dict(L=z['L'],n=z['n'],beta=z['beta'],bi=z['beta_index'],B=z['budget'],kind=z['budget_kind'],ci={k:[c[z['fields'].index(k)] for c in z['mean_ci']] for k in ['occupied_fraction','normalized_entropy','top_occupancy','mean_pmax','mean_score_span','n_collision']},cov=z['B_covariance_ci'],cov_fields=z['covariance_fields'],cov_modes=z['covariance_modes']))
 assert len(full)==30
 # Reconstruct all 240 actual first-hit trajectories from recorded wave ledger.
 w=rows(stage(122,'NATIVE_WAVES122.csv'));p=rows(stage(122,'NATIVE_PATHS122.csv'));assert len(w)==17040 and len(p)==240
 pm={z['id']:z for z in p};by=collections.defaultdict(list)
 for z in w:by[z['id']].append(z)
 assert set(pm)==set(by);allcurves=collections.defaultdict(list);endpoint_err=0
 for k,a in by.items():
  q=pm[k];n,L,core,rep,bi,B0=[int(q[v]) for v in ['n','L','core','rep','beta_index','budget']]
  t=K=0
  allcurves[L,bi,0].append((core,rep,0,n,B0))
  for z in sorted(a,key=lambda z:int(z['t'])):
   assert int(z['t'])==t and int(z['K_before'])==K and int(z['unvisited'])==n-K
   t+=int(z['width']);K+=int(z['D_actual']);assert K==int(z['K_after']) and 0<=K<=n
   allcurves[L,bi,t].append((core,rep,K,n,B0))
  assert t==B0 and K==int(q['final_K'])
  endpoint_err=max(endpoint_err,abs(K/n-float(q['occupancy'])))
 assert endpoint_err<1e-15
 curve=[];lookup={}
 for (L,bi,t),v in sorted(allcurves.items()):
  assert len(v)==16 and len({(x[0],x[1]) for x in v})==16 and len({x[3] for x in v})==len({x[4] for x in v})==1
  n=v[0][3];B0=v[0][4];x=stats([np.mean([k/n for c,r,k,nn,b in v if c==g]) for g in range(8)])
  a,var,lim,bd=uniform(n,t);rho=t/n
  rec=dict(L=L,bi=bi,n=n,B=B0,t=t,rho=rho,mean=x['mean'],se=x['se'],lo=x['lo'],hi=x['hi'],null=a,null_variance=var,limit=lim,finite_bound=bd,residual=x['mean']-a,block_values=json.dumps(x['blocks']))
  curve.append(rec);lookup[L,bi,t]=rec
 selected=[]
 for L in LS:
  for bi in range(3):
   rr=[z for z in curve if (z['L'],z['bi'])==(L,bi)];n=rr[0]['n'];B0=rr[0]['B']
   for rho in R['selected_rho']+['terminal']:
    t=B0 if rho=='terminal' else max(z['t'] for z in rr if z['t']<=rho*n)
    selected.append(dict(target_rho=str(rho),**lookup[L,bi,t]))
 assert len(selected)==60;write(S/'DISCOVERY_CURVES129.csv',curve);write(S/'DISCOVERY_CUTS129.csv',selected)
 cutgroups=[]
 for L in LS:
  for bi in range(3):
   rr=[z for z in selected if (z['L'],z['bi'])==(L,bi)]
   cutgroups.append(dict(L=L,bi=bi,rmse_uniform=float(math.sqrt(np.mean([z['residual']**2 for z in rr]))),rmse_continuum=float(math.sqrt(np.mean([(z['mean']-z['limit'])**2 for z in rr]))),max_finite_null_bias=max(z['null']-z['limit'] for z in rr),terminal=rr[-1]))
 # Prior source and geometry result rows retain full block uncertainty.
 cov=[{k:(float(v) if k not in ['mode'] and not k.endswith('_blocks') and v not in ['True','False'] else v) for k,v in z.items()} for z in rows(stage(126,'SPATIAL_COV126.csv')) if z['h']=='0.0' and z['mode'] in ['total','low','high']]
 resp=[{k:(float(v) if k not in ['mode'] and not k.endswith('_blocks') and v not in ['True','False'] else v) for k,v in z.items()} for z in rows(stage(126,'SPATIAL_RESPONSE126.csv')) if z['mode'] in ['total','source','r1_2','r3_4','r5plus']]
 pulse=[]
 for z in rows(stage(127,'PULSE_RESPONSE127.csv')):
  if z['kind']=='delayed' and z['mode'] in ['total','r5plus']:
   pulse.append({k:float(z[k]) for k in ['family','clock','direct_mean','reference_mean','excess_mean','excess_se','control_LR_mean','control_LR_se']}|dict(mode=z['mode']))
 geom=[]
 for z in a128['ring_groups']:
  if z['ring']=='all':geom.append(dict(arm=z['arm'],energy=z['metrics']['cross_energy']))
 assert len(geom)==3
 wave=rows(stage(125,'WAVE_CASES125.csv'));wn=[{k:float(z[k]) for k in ['n','alpha','joint_tv','wrong_seq_joint_tv']} for z in wave if z['schedule']=='native' and float(z['f'])==.25 and float(z['rho'])==1 and float(z['theta'])==0]
 slopes=[z for z in a99['slopes'] if z['arm']==1 and z['cohort']==2 and z['h']==64 and z['bi'] in [1,3] and z['observable'] in ['pmax','Fisher','concentration','KL_norm']]
 # Distinct prior cohorts are labelled, never merged as independent trials.
 result=dict(status='PASS_SCOPED_RECONSTRUCTION_DATA',peak_summary=peak_summary,peaks=peaks,scan76=s76,crossings87=a87['crossings'],models=models,model_rows=model,reference=refrows,loss=cost,phase106=phase,budget116=full,discovery_cuts=selected,cutgroups=cutgroups,spatial_cov=cov,spatial_response=resp,pulse=pulse,geometry=geom,wave_control=wn,local_slopes=slopes,source116=[dict(L=z['L'],bi=z['beta_index'],ci=z['actual_secant_ci'],score_ci=z['score_cov_unbiased_ci'],fields=z['fields']) for z in a116['source_response']],checks=dict(legacy_shift_and_closed_loss=err,endpoint_fraction=endpoint_err),counts=dict(published_groups76=80,held_size_comparisons=56,reference_rows=7,phase_groups106=15,budget_groups116=30,reused_histories=240,reused_waves=17040,discovery_curve_rows=len(curve),discovery_cut_rows=60,physical_new_histories=0),scope='Reconstruction from authenticated prior derived data; no new native sampling or model refitting. Only finite algorithmic quantities.')
 dump(S/'PANEL_DATA129.json',result)
 out=dict(status=result['status'],counts=result['counts'],models=models,peak_summary=peak_summary,checks=result['checks'],largest_size=[z for z in cutgroups if z['L']==21],files={f:sha(S/f) for f in ['PANEL_DATA129.json','COLLAPSE_OBJECTIVE129.csv','MODEL_COMPARISON129.csv','ISING_REFERENCE129.csv','DISCOVERY_CURVES129.csv','DISCOVERY_CUTS129.csv']},seconds=time.monotonic()-st)
 dump(S/'RECONSTRUCTION129.json',out);print('RESULT',json.dumps(out),flush=True)
if __name__=='__main__':main()
