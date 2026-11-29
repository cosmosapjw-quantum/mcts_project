from common108 import *
from fractions import Fraction as F
from itertools import combinations
from collections import Counter
R=B/'mqft_restore60_20261126'
def exact_relax():
 x=[F(j,6) for j in range(5)];eps=F(1,1000)
 def l(j,r):return math.prod((r-x[k])/(x[j]-x[k]) for k in range(5) if k!=j)
 bounds=[abs(l(j,F(1))) for j in range(5)];assert bounds==[5,24,45,40,15] and min(F(1,5)-eps*b for b in bounds)==F(31,200)
 def moments(xs,w,n):return [sum(wi*ri**k for wi,ri in zip(w,xs)) for k in range(n)]
 base=[F(1,5)]*5;m=moments(x,base,5);T=sum(w/(1-r) for w,r in zip(base,x));rows=[]
 for r in [F(9,10),F(99,100),F(999,1000),F(9999,10000)]:
  w=[F(1,5)-eps*l(j,r) for j in range(5)]+[eps];y=x+[r];assert min(w)>=eps and sum(w)==1 and moments(y,w,5)==m
  t=sum(a/(1-b) for a,b in zip(w,y));assert t>eps/(1-r)
  rows.append(dict(r=str(r),weights=list(map(str,w)),moment5=str(moments(y,w,6)[-1]),tau=str(t),tau_numeric=float(t),cov=[float(v) for v in moments(y,w,161)]))
 # Original tentative eps=.01 rejected by positivity check at .99.
 bad=[F(1,5)-F(1,100)*l(j,F(99,100)) for j in range(5)];assert min(bad)<0
 return dict(status='DERIVED_EXACT',nodes=list(map(str,x)),epsilon=str(eps),max_abs_basis_bounds=list(map(str,bounds)),min_original_mode_weight='31/200',baseline_moments=list(map(str,m)),baseline_tau=str(T),baseline_cov=[float(v) for v in moments(x,base,161)],rows=rows,invalid_candidate_min_weight=str(min(bad)),scope='Constructed positive stationary covariance mixtures, not fit to actual MQFT data. Finite moments 0..4 fixed, one-sided integrated time unbounded. Positive definite on Z by positive mixture of AR(1) kernels.')
def signflip(delta):
 # exact randomization conditional on blockwise sign exchangeability, not a design-based causal test
 x=np.rint(2*np.array(delta)).astype(int);assert np.allclose(x,2*np.array(delta))
 dp={0:1}
 for a in x:
  q=Counter()
  for k,v in dp.items():q[k+a]+=v;q[k-a]+=v
  dp=dict(q)
 s=abs(int(x.sum()));n=sum(v for k,v in dp.items() if abs(k)>=s);return float(F(n,2**len(x))),int(np.count_nonzero(x)),int(x.sum())
def main():
 t=time.monotonic();a=read(S/'TRAINING108.json');b=read(S/'EVALUATION108.json');src=a['source_hashes'].copy();err={}
 assert sha(S/'EVALUATION108.npz')==b['array_sha'];assert all(sha(B/k)==v for k,v in src.items())
 raw=a['raw_receipts'];assert len(raw)==1592
 # Actual matched initial search from full arenas, independent reduction of event arrays and exact dedup.
 roots={}
 for arm in read(R/'SCALE_REGISTRATION.json')['arms']:
  tag=arm['tag'];pair=[arm['new'],arm['old']]
  for j in read(R/'plans'/f'{tag}.json'):
   p=R/'data'/tag/(j['id']+'.json');assert sha(p)==raw[str(p.relative_to(B))];q=read(p)['rows'][0];gen=pair[q['model']];key=(arm['budget'],tuple(j['opening']),gen)
   v={k:q[k] for k in ('counts','prior','w','s2','search_seed','state_hash')}
   if key in roots:assert v==roots[key]
   else:roots[key]=v
 assert len(roots)==384
 prior=read(R/'MATCHED_ROOTS60.json')['rows'];look={(v['budget'],tuple(v['opening']),v['generation']):v for v in prior}
 fields=['entropy_visit','entropy_prior','KL_visit_prior','score_energy','mark_variance','within','between','effective_actions','top_share'];rv=[]
 for k,v in sorted(roots.items()):
  h=k[0];n=np.array(v['counts']);p=np.array(v['prior']);w=np.array(v['w']);s2=np.array(v['s2']);pi=n/h;ii=n>0;mu=w.sum()/h;Q=np.divide(w,n,out=np.zeros_like(w),where=ii);var=s2.sum()/h-mu*mu;bv=np.sum(pi*(Q-mu)**2);wv=np.sum(s2-n*Q**2)/h;ck(err,'matched_mark_variance',var,wv+bv)
  vv=[float(H(pi)),float(H(p)),float(np.sum(pi[ii]*np.log(pi[ii]/p[ii]))),float(-mu),float(var),float(wv),float(bv),float(1/(pi@pi)),float(pi.max())];ck(err,'matched_root_R60',vv,[look[k][s] for s in fields],1e-9);assert v['state_hash']==look[k]['root_hash'] and v['search_seed']==look[k]['seed']
  rv.append(dict(budget=h,opening=k[1],generation=k[2],values=vv))
 match=[]
 for h in [32,128]:
  r=np.array([x['values'] for x in rv if x['budget']==h]).reshape(48,4,9);match.append(dict(budget=h,means=r.mean(0).tolist(),g3_g0_ci=ci(r[:,3]-r[:,0]).tolist()))
 arena=[]
 for pair in ['10','21','32','30']:
  x,y=[next(r for r in a['arena'] if r['tag']==f'a{pair}b{h}') for h in [32,128]]
  # common paired openings and seeds between budgets, including color swap.
  jobs=[read(R/'plans'/f'a{pair}b{h}.json') for h in [32,128]]
  assert [(j['opening'],j['seed'],j['swap']) for j in jobs[0]]==[(j['opening'],j['seed'],j['swap']) for j in jobs[1]]
  delta=np.array(y['pair_scores'])-x['pair_scores'];p,n,s=signflip(delta)
  arena.append(dict(pair=pair,score32=x['score'],score128=y['score'],difference_ci=ci(delta).tolist(),sign_exchange_p=p,nonzero_blocks=n,integer_sum=s,scope='descriptive exact sign exchange conditional on block sign symmetry; not randomized budget assignment'))
 # independent aggregation of all fixed validation losses from preserved arrays and game weights.
 with np.load(S/'EVALUATION108.npz') as z:
  for r in b['rows']:
   i=r['dataset'];g=r['checkpoint'];v=z[f'M{i}'][g];game=z[f'G{i}'];weights=np.array([1/(len(set(game))*sum(game==k)) for k in game])
   for j,key in enumerate(['single_ci','ensemble_ci','mean_orientation_ci']):ck(err,'independent_game_weight',weights@v[j],r[key][0])
 # Prior source locks and remaining precise physical obligations.
 evidence={}
 for n,f in [(76,'ORIGINAL_CLAIM_AUDIT76.json'),(77,'ORIGINAL_RG_AUDIT77.json'),(87,'CRITICAL87.json'),(99,'FITS99.json'),(100,'SUMMARY100.json'),(101,'SUMMARY101.json'),(102,'SUMMARY102.json'),(103,'SUMMARY103.json'),(104,'SUMMARY104.json'),(105,'SUMMARY105.json'),(106,'SUMMARY106.json'),(107,'SUMMARY107.json')]:
  p=pin(n,f,src);evidence[n]=read(p)
 old=read(B/'mqft_restore107_20261129'/'CONVERGENCE107.json');oldq=B/'mqft_restore107_20261129'/'QUALITY_MATRIX107.csv';src[str(oldq.relative_to(B))]=sha(oldq);src[str((B/'mqft_restore107_20261129'/'CONVERGENCE107.json').relative_to(B))]=sha(B/'mqft_restore107_20261129'/'CONVERGENCE107.json')
 import csv
 qm={r['id']:r for r in csv.DictReader(open(oldq))}
 remain=[r for k,r in qm.items() if k not in old['corrected_report_artifacts_accepted'] and k not in ('L46','L47')];assert len(remain)==16
 critical=['L07','L17','L28','Q02','Q10','Q14','Q15','Q30','Q31'];thermo=['Q06','Q19','Q20']
 details={}
 for k in critical:details[k]=dict(open_claims=['SCALE-CRITICAL-03'],status='DEFERRED_NO_IDENTIFIED_CRITICAL_LIMIT',evidence=['R76 Ising mismatch','R87 crossing/width tests','R99 held-size model competition','R106 frozen capacity and adaptive overlap'],gap='Independent physical control and conjugate response, controlled limit and crossover discrimination; correlation length/gap where required.',resume='Specify microscopic family and observable with controlled L,budget limits and independent control response; prospectively test heldout scaling against noncritical mechanisms. Do not rerun same finite grid.')
 details['L37']=dict(open_claims=['SCALE-CRITICAL-03','MEM-CLOSURE-04'],status='PARTIAL_AUTONOMOUS_FLOW_NOT_IDENTIFIED',evidence=['R77 original fixed-point residual','R98 projection noncommutation','R105 exact scalar collision'],gap='Autonomous closed effective coupling map with admissible physical fixed point.',resume='Construct extended coarse state with demonstrable conditional sufficiency/error bound, then flow and stability; exact pushforward alone insufficient.')
 details['L44']=dict(open_claims=['MEM-CLOSURE-04'],status='PARTIAL_FINITE_LAG_NONIDENTIFICATION',evidence=['R102 actual finite lag/clock diagnostics','R108 exact positive relaxation spectrum'],gap='Separate system/environment clocks and controlled long-time spectral restrictions.',resume='Declare clock and stationary regime; independently constrain spectral support or acquire longer independent trajectories; first falsify mixture/clock alternatives.')
 for k in thermo:details[k]=dict(open_claims=['THERMO-PHYSICAL-04'],status='DEFERRED_NO_NATIVE_PHYSICAL_CALIBRATION',evidence=['R103 score affine gauge','R100 finite independent F/R reference','R104 matched system-memory reference'],gap='Native energy and reservoir calibration, physical reverse dynamics and protocol work/heat (common state variables for Q06).',resume='Specify independent physical system/controller and energy/work measurements or explicitly restrict the question to reference dynamics. Repeated reference IFT cannot identify native bath.')
 details['Q36']=dict(open_claims=['Q-RECORD-03','SCALE-CRITICAL-03'],status='PARTIAL_NO_SPATIAL_COHERENT_SIZE_SERIES',evidence=['R97 declared record cut spectra','R92 separate native size measures','R107 SBS obstruction'],gap='Spatial subsystem factorization, geometry and independently varied coherent size/partition family.',resume='Construct explicit spatial Hilbert factorization and coherent dynamics with independently varying cuts; test area/volume alternatives on actual state family, not visit entropy.')
 details['Q43']=dict(open_claims=['Q-RECORD-03','THERMO-PHYSICAL-04'],status='PARTIAL_ACTION_PHASE_SCALE_UNIDENTIFIED',evidence=['R101 field and declared complex instruments','R103 energy-scale gauge','R107 conditional record structure'],gap='Complex path amplitude/measure, independent action and hbar calibration, physical continuum/loop control.',resume='Specify a complex amplitude model with independent phase-sensitive measurement and calibrated action units, derive generating and path-integral relation; no physical hbar from score.')
 assert set(details)=={x['id'] for x in remain}
 science=[]
 for r in remain:
  d=details[r['id']].copy()
  if r['id'] in ('L17','Q02','Q31'):d['open_claims']+=['THERMO-PHYSICAL-04']
  science.append(dict(id=r['id'],source_member=r['source_member'],source_span=r['source_span'],original_acceptance=r['final_acceptance'],previous_scope=r['latest_scope'],**d))
 fit=evidence[99]['comparisons'];nwin=sum(x['critical_win_all'] for x in fit);assert nwin==12 and len(fit)==48;cross=evidence[87]['crossings'];assert len(cross)==12 and not any(x['common_brackets'] for x in cross)
 rel=exact_relax();dump(S/'RELAXATION108.json',rel)
 dump(S/'SCIENCE_OBLIGATIONS108.json',dict(status='AUDITED_NO_FINAL_PHYSICAL_ADMISSION',items=science,open_claims=[x['id'] for x in old['claims'] if x['status'].startswith('OPEN')],prior_controls=dict(critical_wins=nwin,critical_comparisons=len(fit),common_crossings=sum(bool(x['common_brackets']) for x in cross),physical_T=evidence[103]['counts']['physical_temperature_identified'],physical_SBS=evidence[107]['counts']['physical_SBS_certified'],physical_fixed_points=evidence[105]['counts']['physical_fixed_points_certified']),scope='Finite route-specific disposition; not a universal no-go or retirement of scientific question. Prior experiments pinned, not all rerun.'))
 counts=dict(raw_paths=len(raw),archived_games=1592,searched_plies=11956,backups=1132064,eval_calls=871025,archived_optimizer_updates=1400,new_optimizer_updates=0,validation_positions=1124,validation_games=152,orientation_evaluations=b['orientation_evaluations'],independent_numpy_positions=b['independent_numpy_positions'],matched_roots=len(rv),fixed_validation_cells=len(b['rows']),residual_physical_items=len(science),exact_relaxation_cases=len(rel['rows']))
 dump(S/'SUMMARY108.json',dict(status='PASS_SCOPED',counts=counts,fields=fields,matched=match,arena=arena,validation=b['rows'],relaxation=rel,science_items=[dict(id=x['id'],status=x['status']) for x in science],scope='Preserved training reconstruction and fixed validation audit; exact constructed relaxation ambiguity; physical obligations unchanged.'))
 dump(S/'INDEPENDENT108.json',dict(status='PASS_SCOPED',counts=counts,checks={**a['checks'],**b['checks'],**err},raw_receipts=raw,source_hashes=src,software=dict(python=sys.version,numpy=np.__version__,platform=platform.platform(),inference=b['software']),independence='Independent raw game rule/root moment audit and exact training tensors, NumPy direct convolution, game weights, actual matched roots, exact rational moment check; same-agent.'))
 print('COUNTS',counts,'CHECKS',err,'runtime',time.monotonic()-t,flush=True)
 print('ARENA',arena,flush=True);print('RELAX',[(x['r'],x['tau_numeric']) for x in rel['rows']],'baseline',rel['baseline_tau'],flush=True);print('MATCH',match,flush=True)
if __name__=='__main__':main()
