from common116 import *
from fractions import Fraction
import gzip,zipfile,csv,subprocess,itertools
from collections import Counter
R=B/'mqft_restore115_20261129';REG=read(S/'REGISTRATION.json')
LS=[13,15,17,19,21]
FIELDS=['source_count','mode_x','mode_y','mean_mark','mean_depth','occupied_fraction','top_occupancy','normalized_entropy','n_collision','contact_per_backup']
def ci0(v):return ci(np.asarray(v)).tolist()
def pair_trace(x,y):
 # independent replicate sample variance/cross-covariance; 2 reps
 d=x[0]-x[1];e=y[0]-y[1]
 return .5*float(d@e)
def exact_controls(e):
 n=5;B0=4;Q=Fraction(n-1,n)**B0;R0=Fraction(n-2,n)**B0
 mu=n*(1-Q);var=n*Q*(1-Q)+n*(n-1)*(R0-Q*Q)
 k=[len(set(x)) for x in itertools.product(range(n),repeat=B0)];mu0=Fraction(sum(k),len(k));v0=sum((Fraction(x)-mu0)**2 for x in k)/len(k)
 assert (mu,var)==(mu0,v0)==(Fraction(369,125),Fraction(6964,15625))
 P=[Fraction(2,5),Fraction(1,10),Fraction(1,10),Fraction(2,5)];x=list(itertools.product([0,1],repeat=2));s=[Fraction(a,1)-Fraction(1,2)+Fraction(b,1)-([Fraction(1,5),Fraction(4,5)][a]) for a,b in x]
 assert sum(p*q for p,q in zip(P,s))==0 and sum(p*q*q for p,q in zip(P,s))==Fraction(41,100)
 assert sum(p*q*sum(a) for p,q,a in zip(P,s,x))==Fraction(14,25)
 # Independent exhaustive artificial high-bonus overshoot, all width compositions up to total 8, positive priors (including 0).
 cc=0
 for prior in [np.array([1.,0.]),np.array([.6,.4]),np.array([.25,.75]),np.array([.5,.5])]:
  for ep in [.1,.5,1.,2.]:
   for a in itertools.product(range(2),repeat=8):
    n0=np.zeros(2,int);z=0
    for t,w in [(0,1),(1,1),(2,2),(4,4)]:
     H0=1.4*math.sqrt(t)*prior/(1+n0)>=ep;z+=sum(H0[i] for i in a[t:t+w])
     for i in a[t:t+w]:n0[i]+=1
    bound=4*1.4*math.sqrt(8)/ep;rr=1.4*math.sqrt(8)*prior/ep;ib=np.where(rr>=1,np.floor(rr)+3,0).sum()
    assert z<=min(bound,ib)+1e-12;cc+=1
 dump(S/'CONTROLS116.json',dict(status='PASS_EXACT',occupancy_mu=str(mu),occupancy_variance=str(var),adaptive_score_variance='41/100',adaptive_count_response='14/25',frozen_bracket='41/100',high_bonus_exhaustive_paths=cc,Wolfram='Exact values independently returned by two Wolfram Language calls.',scope='Exact small allocation and adaptive path examples, artificial exhaustive width1/1/2/4 high bonus bound.'))
def main():
 t=time.monotonic();src=REG['source_hashes'].copy();e={};raw={};groups=[];response=[];records=[];nulls=[];counts=Counter()
 assert sha(S/'THEORY_REGISTERED116.md')==REG['contract_sha'] and sha(R/'DAG.json')==REG['parent_dag_sha']
 for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(R/f)==sha(B/'mqft_restore69_20261126'/f)
 for n,f in [(115,'SCIENCE_OBLIGATIONS115.json'),(115,'ORIGINAL_SOURCE115.json'),(115,'CONVERGENCE115.json'),(115,'SUMMARY115.json'),(115,'THEORY.md'),(106,'THEORY.md'),(99,'FITS99.json'),(87,'CRITICAL87.json'),(76,'THEORY.md')]:pin(n,f,src)
 orig=read(R/'ORIGINAL_SOURCE115.json');archives={'quantum.zip':Path.home()/'quantum.zip','omoknuni_quantum-main.zip':Path.home()/'Dropbox/omoknuni_quantum-main.zip','mcts_study.zip':Path.home()/'Dropbox/personal_projects/mcts_study.zip'}
 assert all(sha(p)==orig['archives'][k] for k,p in archives.items())
 ids={x['id'] for x in read(R/'SCIENCE_OBLIGATIONS115.json')['items']};assert len(ids)==13
 zips={k:zipfile.ZipFile(p) for k,p in archives.items()};items=[]
 for r in orig['items']:
  if r['id'] not in ids:continue
  a=zips[r['archive']].read(r['member']);assert hashlib.sha256(a).hexdigest()==r['member_sha'];l,u=r['source_lines'];ls=a.decode().splitlines();assert '\n'.join(f'{i+1}: {v}' for i,v in enumerate(ls[l-1:u],l-1))+'\n'==r['exact_source_span'];items.append(r)
 assert len(items)==13
 for r in orig['study']:
  a=zips['mcts_study.zip'].read(r['member']);assert hashlib.sha256(a).hexdigest()==r['sha256'];ls=a.decode().splitlines();assert all(ls[x['line']-1]==x['text'] for x in r['matching_lines'])
 dump(S/'ORIGINAL_SOURCE116.json',dict(archives=orig['archives'],items=items,study=orig['study'],scope='All13 outstanding original source spans and nine study docs reauthenticated.'))
 helper=B/'mqft_restore46_20261126/runtime/mqft-rng-replay';src[str(helper.relative_to(B))]=sha(helper);assert sha(helper)==read(B/'mqft_restore46_20261126/PHYSICS_RESULTS.json')['rng_replay_sha256']
 for L in LS:
  q=read(S/f'AUDIT_L{L}_116.json');r=read(S/f'REGISTRATION_L{L}.json');assert q['status']=='PASS_SCOPED' and q['paths']==160 and sha(S/f'OBS_L{L}_116.npz')==q['array_sha']
  assert q['backups']==sum(p['backups'] for p in r['plans'].values()) and q['independent_streams']==32
  c=read(S/f'GEN_L{L}.json');assert c['paths']==q['paths'] and c['backups']==q['backups'] and sum(x['bytes'] for x in q['raw_receipts'])==c['raw_bytes']
  counts.update(paths=q['paths'],backups=q['backups'],independent_streams=q['independent_streams'],candidate_samples=q['candidate_samples'],raw_bytes=c['raw_bytes'])
  for k,v in q['checks'].items():e[k]=max(e.get(k,0.),v)
  P0=B/'mqft_restore49_20261126'/'family'/f'L{L}';man=read(P0/'SOURCE_MANIFEST.json')
  for k in ['backend/src/mqft.rs','backend/src/mqft_law.rs','backend/src/mcts/select.rs','backend/src/mcts/backup.rs','python/mqft/path_law.py','python/mqft/campaign.py','python/mqft/client.py','python/mqft/rapfi.py']:
   p=P0/k;assert sha(p)==man['files'][k];src[str(p.relative_to(B))]=sha(p)
  for k,h in r['model']['files'].items():
   p=B/'mqft_restore39_20261125/repo/.external/rapfi'/k;assert sha(p)==h;src[str(p.relative_to(B))]=h
  for rec in q['raw_receipts']:
   assert rec['path'] not in raw and sha(B/rec['path'])==rec['sha256'];raw[rec['path']]=rec['sha256']
  rows=q['rows'];records+=rows
  with np.load(S/f'OBS_L{L}_116.npz') as z:M=z['meta'];X=z['X'];A=z['A'];F=z['modes']
  assert len(M)==len(rows)==160 and np.array_equal(M,np.array([[r['L'],r['core'],r['rep'],r['budget'],r['beta_index'],r['h']] for r in rows]))
  D=X-A;ck(e,'X_normalization',X.sum(1),1);ck(e,'A_normalization',A.sum(1),1);ck(e,'D_zero_mode',D.sum(1),0)
  n=r['nlegal'];bj=r['Bjoint']
  for B0,bi,h in sorted(set((x['budget'],x['beta_index'],x['h']) for x in rows)):
   ix=np.flatnonzero((M[:,3]==B0)&(M[:,4]==bi)&(M[:,5]==h));assert len(ix)==16
   rr=[rows[i] for i in ix];vals=[];cov=[];hi=[];score=[];contact=[]
   for core in range(8):
    j=ix[M[ix,1]==core];assert len(j)==2 and len(set(M[j,2]))==2
    r0=[rows[i] for i in j];x=X[j];a=A[j];d=D[j];z=x@F;aa=a@F;dd=d@F
    # Trace and modes: sample covariance from exactly two independent streams within root.
    cv=np.array([[pair_trace(u,v),pair_trace(u0,v0),pair_trace(u1,v1)] for u,v,u0,v0,u1,v1 in [
     (x,x,z[:,:2],z[:,:2],z[:,2:],z[:,2:]),(a,a,aa[:,:2],aa[:,:2],aa[:,2:],aa[:,2:]),(d,d,dd[:,:2],dd[:,:2],dd[:,2:],dd[:,2:]),(a,d,aa[:,:2],dd[:,:2],aa[:,2:],dd[:,2:])]])*B0
    ck(e,'covariance_decomposition',cv[0],cv[1]+cv[2]+2*cv[3])
    # mode trace uses sum over two axes, not average; matching conditional reference below.
    cond=np.array([np.mean([v['conditional_trace'] for v in r0]),sum(np.mean([v['conditional_mode_var'] for v in r0],axis=0)[:2]),sum(np.mean([v['conditional_mode_var'] for v in r0],axis=0)[2:])])
    cov.append(np.vstack([cv,cond]))
    vals.append(np.mean([v['obs']+[v['mean_pmax'],v['max_pmax'],v['mean_score_span'],v['source_expected']] for v in r0],axis=0))
    hi.append(np.array([[np.mean([v['high'][k]['actual_high']/B0 for v in r0]),np.mean([v['high'][k]['predictable_high']/B0 for v in r0]),np.mean([v['high'][k]['mass_residual']/B0 for v in r0]),np.mean([v['high'][k]['regular_max_count'] for v in r0])] for k in range(4)]))
    score.append(np.mean([[v['score'],v['bracket'],v['score2_minus_bracket']] for v in r0],axis=0))
    contact.append(np.mean([[v['contact'],v['contact_predictable'],v['contact']-v['contact_predictable'],v['collision'],v['collision_predictable']] for v in r0],axis=0))
   g=dict(L=L,n=n,budget=B0,budget_kind='joint' if B0==bj else 'fixed',beta_index=bi,beta=rr[0]['beta'],h=h,roots=8,paths=16,fields=FIELDS+['mean_pmax','max_pmax','mean_score_span','source_expected'],mean_ci=ci0(vals),covariance_fields=['X','A','innovation','cross','conditional_innovation'],covariance_modes=['full','low_pair_sum','high_pair_sum'],B_covariance_ci=ci0(cov),high_bonus_ci=ci0(hi),high_eps=[.1,.25,.5,1.],high_fields=['actual_fraction','predictable_fraction','residual_fraction','regular_max_count'],score_ci=ci0(score),contact_ci=ci0(contact),contact_fields=['observed','predictable','residual','collision','collision_predictable'],null_occ=rr[0]['null_occ'],null_collision=rr[0]['null_collision'],null_trace=rr[0]['null_trace'])
   groups.append(g)
   if bi==0 and h==0:
    q0=rr[0]['null_occ'];z=np.array(vals);cov0=np.array(cov);c0=np.array(contact)
    nulls.append(dict(L=L,budget=B0,mean_occ=q0[0],var_occ=q0[1],observed_occ_ci=ci0(z[:,5]),occ_residual_ci=ci0(z[:,5]-q0[0]),n_collision_exact=rr[0]['null_collision'],observed_n_collision_ci=ci0(z[:,8]),collision_residual_ci=ci0(z[:,8]-rr[0]['null_collision']),B_trace_exact=rr[0]['null_trace'],B_trace_observed_ci=ci0(cov0[:,0,0]),trace_residual_ci=ci0(cov0[:,0,0]-rr[0]['null_trace']),mean_source_exact=B0/n,source_count_ci=ci0(z[:,0]),source_fisher_exact=B0/n*(1-1/n),score_bracket_ci=ci0(np.array(score)[:,1]),contact_residual_ci=ci0(c0[:,2])))
  # Matched finite source intervention and same-history likelihood ratios.
  for bi in [1,2]:
   g0=[x for x in rows if x['budget']==bj and x['beta_index']==bi and x['h']==0];gp=[x for x in rows if x['budget']==bj and x['beta_index']==bi and x['h']==.5];gm=[x for x in rows if x['budget']==bj and x['beta_index']==bi and x['h']==-.5];assert len(g0)==len(gp)==len(gm)==16
   gt=[];se=[];rawR=[];sn=[];diag=[];base=[];pr=[];ess=[]
   for core in range(8):
    a,b,c=[sorted([x for x in q if x['core']==core],key=lambda x:x['rep']) for q in [g0,gp,gm]];assert len(a)==2 and [x['seed'] for x in a]==[x['seed'] for x in b]==[x['seed'] for x in c]
    O0,Op,Om=[np.array([x['obs'] for x in q]) for q in [a,b,c]];S0=np.array([x['score'] for x in a]);J=np.array([x['bracket'] for x in a]);b0=O0.mean(0);base.append(b0);pr.append([Op.mean(0),Om.mean(0)])
    gt.append(Op.mean(0)-Om.mean(0));se.append([np.mean(O0*S0[:,None],0),.5*(O0[0]-O0[1])*(S0[0]-S0[1])]);wp,wm=[np.exp([next(v['logR'] for v in x['lr'] if v['target']==h) for x in a]) for h in [.5,-.5]]
    # Raw IS for signed contrast, SNIS per root for descriptive comparison.
    rawR.append(np.mean((wp-wm)[:,None]*O0,0));sn.append(wp@O0/wp.sum()-wm@O0/wm.sum())
    ess.append([float(wp.sum()**2/(wp@wp)),float(wm.sum()**2/(wm@wm))]);diag.append([float(S0.mean()),float(J.mean()),float(np.mean(S0**2-J)),float(wp.mean()),float(wm.mean()),float(np.mean([next(v['conditional_KL_sum'] for v in x['lr'] if v['target']==.5) for x in a])),float(np.mean([next(v['conditional_KL_sum'] for v in x['lr'] if v['target']==-.5) for x in a]))])
   gt=np.asarray(gt);se=np.asarray(se);rawR=np.asarray(rawR);sn=np.asarray(sn);diag=np.asarray(diag);ess=np.asarray(ess)
   response.append(dict(L=L,n=n,beta_index=bi,beta=g0[0]['beta'],budget=bj,paths_per_h=16,roots=8,fields=FIELDS,base_ci=ci0(base),actual_plus_minus_means_ci=ci0(pr),actual_secant_ci=ci0(gt),score_raw_ci=ci0(se[:,0]),score_cov_unbiased_ci=ci0(se[:,1]),raw_IS_secant_ci=ci0(rawR),SNIS_secant_ci=ci0(sn),raw_IS_minus_actual_ci=ci0(rawR-gt),SNIS_minus_actual_ci=ci0(sn-gt),diagnostic_fields=['score_mean','bracket','score2_minus_bracket','plus_weight_mean','minus_weight_mean','plus_conditional_KL','minus_conditional_KL'],diagnostic_ci=ci0(diag),ESS_root_mean=ess.mean(0).tolist(),ESS_root_min=ess.min(0).tolist(),frozen_count_response=float(diag[:,1].mean()),scope='Local source h±.5 constant full path, actual finite secant vs h0 score derivative, raw RN and root SNIS finite sample; 2 reps/root, pointwise root-block uncertainty.'))
  print('AGGREGATE',L,flush=True)
 assert counts['paths']==REG['expected_paths']==800 and counts['backups']==REG['expected_backups']==169920 and len(raw)==800 and counts['independent_streams']==160 and len(groups)==50 and len(response)==10 and len(nulls)==10
 assert all(sha(B/k)==h for k,h in src.items());exact_controls(e)
 dump(S/'SUMMARY116.json',dict(status='PASS_SCOPED',counts=dict(counts),groups=groups,null_controls=nulls,source_response=response,fields=FIELDS,scope='Actual joint size/budget and local logit intervention, fixed-beta dilute occupancy theorem, no physical criticality or finite size exponent admitted. All groups and uncertainty retained.'))
 dump(S/'INDEPENDENT116.json',dict(status='PASS_SCOPED',counts=dict(counts),checks=e,raw_receipts=raw,source_hashes=src,software=dict(python=sys.version,numpy=np.__version__,platform=platform.platform()),independence='Existing independent root chronology and RNG replay, separate wave-score/likelihood and cuts, per-action threshold bound and exact small controls, root-block covariance decomposition; same-agent.'))
 print('VERIFIED',dict(counts),e,flush=True)
 for g in groups:
  if g['budget_kind']=='joint' and g['h']==0:
   print('JOINT',g['L'],g['beta_index'],'occ',g['mean_ci'][0][5],'entropy',g['mean_ci'][0][7],'pmax',g['mean_ci'][0][10],'contacts',g['contact_ci'][0][:2],'high .25',g['high_bonus_ci'][0][1][:2],'B trace',g['B_covariance_ci'][0][0][0],flush=True)
 for g in response:print('RESPONSE',g['L'],g['beta_index'],'secant',g['actual_secant_ci'][0][0],'score',g['score_raw_ci'][0][0],'cov',g['score_cov_unbiased_ci'][0][0],'frozen',g['frozen_count_response'],'IS',g['raw_IS_secant_ci'][0][0],'ESS',g['ESS_root_mean'],flush=True)
 print('SECONDS',time.monotonic()-t,flush=True)
if __name__=='__main__':main()
