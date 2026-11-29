from fit110 import *
import gzip,zipfile,subprocess,csv
from fractions import Fraction as Fr
from collections import defaultdict
def rng_one(r):
 with gzip.open(B/r['path'],'rt') as f:q=__import__('json').load(f)
 return r['seed'],[e['root_selection']['law']['u'] for e in q['trace']['events']]
def independently_encoded(f):
 y=f[:,:,0].astype(int);p=(f[:,:,1]>=1/16).astype(int)+(f[:,:,1]>=1/4);v=(f[:,:,2]>=.05).astype(int)+(f[:,:,2]>=.25)
 prev=np.roll(y,1,axis=1);prev[:,0]=0
 return [y,9*y+prev,3*y+p,3*y+v,9*y+3*p+v]
def main():
 t0=time.monotonic();src=read(S/'HISTORY_SOURCE110.json');e={};reg=read(S/'REGISTRATION.json');freeze=read(S/'MODEL_FREEZE110.json');acq=read(S/'ACQUISITION110.json')
 assert freeze['model_sha']==sha(S/'MODELS110.npz') and acq['model_freeze_sha']==sha(S/'MODEL_FREEZE110.json')
 assert freeze['registration_sha']==sha(S/'REGISTRATION.json') and sha(S/'THEORY_REGISTERED110.md')==reg['contract_sha']
 for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(B/'mqft_restore69_20261126'/f)==sha(B/'mqft_restore109_20261129'/f)
 for n,f in [(102,'MARKOV102.json'),(102,'SUMMARY102.json'),(105,'SUMMARY105.json'),(108,'RELAXATION108.json'),(108,'SCIENCE_OBLIGATIONS108.json'),(109,'CONVERGENCE109.json'),(109,'deliverable/tables/ORIGINAL_SOURCES109.json'),(109,'STUDY_SYNTHESIS109.md'),(109,'RELEASE_PACKAGE109.json'),(86,'REGISTRATION.json'),(86,'RNG_AUDIT86.json'),(86,'pulse74.patch')]:pin(n,f,src)
 p=B/'mqft_restore109_20261129/deliverable/tables/ORIGINAL_SOURCES109.json';osrc=read(p);archives={'quantum.zip':Path.home()/'quantum.zip','omoknuni_quantum-main.zip':Path.home()/'Dropbox/omoknuni_quantum-main.zip','mcts_study.zip':Path.home()/'Dropbox/personal_projects/mcts_study.zip'}
 assert all(sha(p)==osrc['archives'][k] for k,p in archives.items())
 ids=['L16','L37','L38','L39','L40','L41','L42','L43','L44','L48','L49'];orig=[];study=[]
 with zipfile.ZipFile(archives['omoknuni_quantum-main.zip']) as z:
  for r in osrc['items']:
   if r['id'] not in ids:continue
   b=z.read(r['member']);assert hashlib.sha256(b).hexdigest()==r['member_sha'];lo,hi=r['source_lines'];ls=b.decode().splitlines()
   ex='\n'.join(f'{i+1}: {v}' for i,v in enumerate(ls[lo-1:hi],lo-1))+'\n'
   assert hashlib.sha256(ex.encode()).hexdigest()==r['excerpt_sha'];orig.append(dict(**r,exact_source_span=ex))
 assert len(orig)==11
 topics=['v3.0/qft-mcts-foundations.md','v3.0/qft-mcts-statistical.md','v3.0/qft-mcts-decoherence.md','v6.0/quantum_mcts_foundation.md','v6.0/quantum_mcts_validation.md','v5.0/COMPREHENSIVE_PLOT_DOCUMENTATION.md','qft-mcts-math-foundations.md','v2.0/qft-mcts-math-foundations-v2.md','v2.0/quantum-theory-foundations-v2.md']
 with zipfile.ZipFile(archives['mcts_study.zip']) as z:
  for r in osrc['study_members']:
   if r['member'].removeprefix('mcts_study/') not in topics:continue
   b=z.read(r['member']);assert hashlib.sha256(b).hexdigest()==r['sha256'];ls=b.decode().splitlines();hits=[dict(line=i+1,text=v) for i,v in enumerate(ls) if any(s in v.lower() for s in ['markov','memory kernel','autocorrelation','relaxation','non-markov'])][:12];study.append(dict(member=r['member'],sha256=r['sha256'],matching_lines=hits))
 assert len(study)==9
 dump(S/'ORIGINAL_SOURCE110.json',dict(archives=osrc['archives'],items=orig,study=study,scope='Exact original functions and source text; R109 atlas preserved.'))
 a=read(S/'HISTORY110_AUDIT.json');f=read(S/'FRESH110_AUDIT.json');c=read(S/'COMPAT110_AUDIT.json');raw={r['path']:r['sha256'] for q in [a,f,c] for r in q['raw_receipts']};assert len(raw)==8652 and len(f['raw_receipts'])==1152
 for q,name in [(a,'HISTORY110'),(f,'FRESH110'),(c,'COMPAT110')]:
  assert all(sha(S/f'{name}_B{b}.npz')==h for b,h in q['arrays'].items())
  for k,v in q['checks'].items():e[k]=max(e.get(k,0.),v)
 for k,v in freeze['checks'].items():e[k]=v
 streams={}
 with cf.ProcessPoolExecutor(max_workers=8) as pool:
  for sd,u in pool.map(rng_one,f['raw_receipts'],chunksize=8):
   if sd in streams:assert streams[sd]==u
   else:streams[sd]=u
 assert len(streams)==768 and sum(map(len,streams.values()))==73728
 dump(S/'RNG_INPUT110.json',[dict(seed=k,u=v) for k,v in sorted(streams.items())])
 p=B/'mqft_restore61_20261126/mqft_trained_rng61';assert sha(p)==read(B/'mqft_restore86_20261127/RNG_AUDIT86.json')['binary_sha'];src[str(p.relative_to(B))]=sha(p)
 rg=__import__('json').loads(subprocess.check_output([str(p),str(S/'RNG_INPUT110.json')],text=True));assert rg['streams']==768 and rg['independent_uniforms']==73728 and rg['max_error']<2e-16;rg.update(binary_sha=sha(p),input_sha=sha(S/'RNG_INPUT110.json'));dump(S/'RNG_AUDIT110.json',rg)
 comp=read(S/'COMPAT110.json');assert len(comp['replays'])==12 and all(not any(r['mismatch'].values()) and not any(r['max_diff'].values()) for r in comp['replays'])
 # Independently check new D4 geometry against all recorded development/external root registrations and R60 training orbits.
 old=set((B/'mqft_restore61_20261126/R60_ORBITS.txt').read_text().splitlines())
 for n in [79,80,81,82,84,86]:
  p=next(B.glob(f'mqft_restore{n}_20*'))/'REGISTRATION.json';q=read(p)
  old.update(r['orbit'] for r in q.get('cores',[]) if 'orbit' in r)
 for x in reg['cores']:
  m=x['moves'];key=orbit(board(m)).hex();assert key==x['orbit'] and key not in old;old.add(key)
 # independent training counts via explicit loops and compare old R102 baseline.
 with np.load(S/'HISTORY110_B128.npz') as z:M=z['meta'];F=z['features']
 with np.load(S/'MODELS110.npz') as z:models={k:z[k] for k in z.files}
 old=read(B/'mqft_restore102_20261129/MARKOV102.json')['models']
 for g in range(3):
  s=(M[:,1]==g)&(M[:,0]<3);m=M[s];fs=F[s];ss=independently_encoded(fs)
  assert all(np.array_equal(x,y) for x,y in zip(ss,states(fs)))
  r=m[:,2]+np.array([0,48,72])[m[:,0]];w=weight(m);y=ss[0]
  ck(e,'R102_clock',models[f'T{g}_clock'],old[g]['clock']);ck(e,'R102_homogeneous',models[f'H{g}'],old[g]['homogeneous'])
  for t in range(1,15):
   K=models[f'T{g}_lag2'][t];L=np.array(old[g]['lag2'][t-1])
   for i in range(81):
    ck(e,'R102_lag2',K[i,np.arange(9)*9+i//9],L[i%9,i//9])
   for name,d,extra,st in zip(MODELS[2:],DIMS[2:],EX[2:],ss[2:]):
    C=np.zeros((d,d));future=np.zeros((9,extra))
    for i,j,a0 in zip(st[:,t],st[:,t+1],w):
     C[i,j]+=a0;future[j//extra,j%extra]+=a0
    K0=models[f'T{g}_clock'][t];T=np.zeros_like(C)
    for i in range(d):
     aux=(future+8/extra)/(future.sum(1,keepdims=True)+8)
     b=(K0[i//extra,:,None]*aux).ravel();T[i]=(C[i]+8*b)/(C[i].sum()+8)
    ck(e,'independent_augmented_fit',T,models[f'T{g}_{name}'][t])
 # same-clock paired budget sensitivity, independent repetitions not prefixes.
 budget=[];FRESH={}
 for b in [64,128]:
  with np.load(S/f'FRESH110_B{b}.npz') as z:FRESH[b]={k:z[k] for k in z.files}
 for g in range(3):
  arr=[]
  for b in [64,128]:
   q=FRESH[b];ix=q['meta'][:,1]==g;m=q['meta'][ix];fs=q['features'][ix];ss=independently_encoded(fs);Y=ss[0];ret=[]
   for h in [1,2,4]:
    z=[]
    for t in range(1,8-h):
     a=[]
     for name,d,ex,st in zip(MODELS,DIMS,EX,ss):
      v=np.eye(d)[st[:,t]]
      for j in range(t,t+h):v=v@models[f'T{g}_{name}'][j]
      p0=v.reshape(len(v),9,ex).sum(2);a.append(-np.log(p0[np.arange(len(v)),Y[:,t+h]]))
     z.append(np.stack(a,1))
    v=np.stack(z,1).mean(1);ret.append(np.stack([v[m[:,2]==k].mean(0) for k in range(24)]))
   arr.append(ret)
  for j,h in enumerate([1,2,4]):
   a,b=arr[0][j],arr[1][j];budget.append(dict(family=g,h=8*h,common_starts=7-h,score64_ci=ci(a).tolist(),score128_ci=ci(b).tolist(),difference_128_minus_64_ci=ci(b-a).tolist(),PV_gain_difference_ci=ci((b[:,0]-b[:,4])-(a[:,0]-a[:,4])).tolist()))
 dump(S/'BUDGET110.json',dict(groups=budget,scope='Identical absolute start clocks and target horizons, independent B64/B128 seeds on same geometry; no equal-budget-prefix substitution.'))
 result=read(S/'CLOSURE110.json');e.update(result['checks']);gs=[r for r in result['groups'] if r['cohort']==5]
 for r in result['groups']:
  z=np.array(r['one_wave']['decomposition_mean']);assert z[4,1]<=min(z[2,1],z[3,1])+1e-12 and min(z[2,1],z[3,1])<=z[0,1]+1e-12
 # Exact hidden-mark obstruction with identical count law: disjoint mark support, not an actual native exact-p witness.
 w=[Fr(1,2),Fr(1,2)];p=[Fr(1,5),Fr(4,5)];b=[sum(wi*Fr(comb(4,k))*pi**k*(1-pi)**(4-k) for wi,pi in zip(w,p)) for k in range(5)]
 mu=sum(k*v for k,v in enumerate(b));var=sum((k-mu)**2*v for k,v in enumerate(b));assert var==Fr(52,25)
 ctl=dict(mixture_weights=list(map(str,w)),p=list(map(str,p)),count_law=list(map(str,b)),mean=str(mu),variance=str(var),single_binomial_variance='1',same_p_hidden_mark_joint_TV='1',same_p_hidden_mark_count_TV='0',scope='Exact two hidden states with identical sector p=1/2 and deterministic +1 vs -1 next-wave mark; mathematical control, not claimed engine exact-p collision.')
 dump(S/'CONTROLS110.json',ctl)
 summary=dict(counts=dict(old_paths=7488,dev_paths=4032,fresh_paths=1152,compat_replays=12,fresh_backups=110592,compat_backups=1536,raw_receipts=8652,seed_streams=768,independent_uniforms=73728,fresh_endpoint_cases=sum(x['rows'] for r in gs for x in r['endpoints']),all_endpoint_cases=sum(x['rows'] for r in result['groups'] for x in r['endpoints']),fresh_wave_cases=sum(r['one_wave']['rows'] for r in gs),all_wave_cases=sum(r['one_wave']['rows'] for r in result['groups'])),fresh_comparisons={},fresh_summary=[])
 for key in ['PV_vs_clock_ci','PV_vs_lag2_ci','PV_vs_P_ci','PV_vs_V_ci','PV_direct_vs_rollout_ci','direct_PV_vs_clock_ci']:
  z=np.array([x[key] for r in gs for x in r['endpoints']]);summary['fresh_comparisons'][key]=dict(n=len(z),NLL_point_positive=int((z[:,0,0]>1e-12).sum()),NLL_positive_CI=int((z[:,1,0]>1e-12).sum()),NLL_negative_CI=int((z[:,2,0]<-1e-12).sum()),Brier_point_positive=int((z[:,0,1]>1e-12).sum()),Brier_positive_CI=int((z[:,1,1]>1e-12).sum()))
 for r in gs:
  v=r['one_wave'];summary['fresh_summary'].append(dict(family=r['family'],budget=r['budget'],joint_NLL=np.array(v['joint_ci'])[0,:,0].tolist(),mark_NLL=np.array(v['mark_ci'])[0,:,0].tolist(),expected_KL=v['expected_KL_ci'][0],decomp=v['decomposition_mean'],collision=v['collision'],endpoints=[dict(h=x['h'],rollout_NLL=np.array(x['rollout_ci'])[0,:,0].tolist(),direct_NLL=np.array(x['direct_ci'])[0,:,0].tolist()) for x in r['endpoints']]))
 summary['collision_totals']=[dict(model=name,pairs=sum(r['one_wave']['collision'][j]['pairs'] for r in gs),unequal=sum(r['one_wave']['collision'][j]['unequal'] for r in gs)) for j,name in enumerate(MODELS)]
 dump(S/'SUMMARY110.json',dict(status='PASS_SCOPED',**summary,scope='Prospective finite-horizon prediction, new same-root coarse collision counterexamples, no exact closure or physical timescale.'))
 dump(S/'INDEPENDENT110.json',dict(status='PASS_SCOPED',counts=summary['counts'],checks=e,rng=rg,raw_receipts=raw,source_hashes=src,software=dict(python=sys.version,numpy=np.__version__,platform=platform.platform()),independence='Separate loop transition fits, R102 baseline recheck, fresh legal traces and independent RNG, row-vector rollout, exact rational control, same-agent independent algorithms.',elapsed_s=time.monotonic()-t0))
 print('VERIFY',summary['counts'],e,flush=True);print('MATCHED BUDGET',[(r['family'],r['h'],r['PV_gain_difference_ci']) for r in budget],flush=True)
if __name__=='__main__':main()
