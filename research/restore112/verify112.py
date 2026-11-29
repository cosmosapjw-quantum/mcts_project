from evaluate112 import *
from collections import Counter,defaultdict
import subprocess,gzip,zipfile,bisect
def source_contract(src):
 p=B/'mqft_restore74_20261126';parent=read(p/'PULSE_PATCH74.json')['parent'];patch=read(p/'PULSE_PATCH74.json')['patches']
 repo=B/'mqft_restore39_20261125/repo';files={}
 for f,need in {
  'mqft_train_controlled61.rs':['cfg.tt_enabled=false','let mut prep=vec![]','let p=eng.prepare_iteration_async()','let evals:Vec<_>=prep.iter()','expand_with_result','fault67:Mutex::new(fault)'],
  'mqft_arena68.rs':['cfg.tt_enabled=false','let mut prep=vec![]','let evals:Vec<_>=prep.iter()','expand_with_result','arm!="clean"'],
  'mcts/select.rs':['if cur_node.terminal_value.is_some()','|| !cur_node.is_expanded()','apply_vl(vl_split.vvisit','let next_node = edges[best_idx].child'],
  'mcts/mod.rs':['max_depth: 0','max_tt_size: None','pub fn prepare_iteration_async','PreparedIteration::Pending(AsyncPendingIteration'],
  'mcts/expand.rs':['pub fn expand_with_result','publish_candidates::<G>','let _ = node.candidates.set','None => n_candidates'],
  'mcts/tt.rs':['if !self.enabled','bucket.arena.alloc(MctsNode::new'],
  'mqft_rapfi.rs':['NNUE legal support mismatch','pub fn probabilities']
 }.items():
  a=p/'pulse_src/src'/f;old=subprocess.check_output(['git','-C',str(repo),'show',parent+':backend/src/'+f]);h=sha(a)
  if f in patch:assert hashlib.sha256(old).hexdigest()==patch[f]['original_sha'] and h==patch[f]['modified_sha']
  else:assert h==hashlib.sha256(old).hexdigest()
  ls=a.read_text().splitlines();spans=[]
  for k in need:
   ix=[i+1 for i,x in enumerate(ls) if k in x];assert ix,(f,k);spans.append(dict(token=k,lines=ix,source=[ls[i-1] for i in ix]))
  src[str(a.relative_to(B))]=h;files[f]=dict(sha256=h,build_parent=parent,spans=spans)
 reg=read(B/'mqft_restore86_20261127/REGISTRATION.json');assert sha(p/'mqft_pulse74')==sha(S/'mqft_pulse74')==reg['pulse_binary_sha']
 dump(S/'SOURCE_CONTRACT112.json',dict(status='SOURCE_SCOPED',build_parent=parent,pulse_binary_sha=reg['pulse_binary_sha'],files=files,scope='Exact isolated R74 build source, unchanged or matched patch receipt. Width4 no-TT no-PW no-cap clean path frontier; not generic asynchronous MCTS.'))
def scalar_ids(s,P,src,h,A):
 n,w,s2,d,m=s;out=[];seen=Counter();nl=np.count_nonzero(P)
 for a in A:
  nn=n[a];q=w[a]/nn if nn else 0.;v=s2[a]/nn-q*q if nn else 0.;de=d[a]/nn if nn else 0.
  c=bisect.bisect_right([1,2,4],nn);pr=bisect.bisect_right([.5,2],nl*P[a]);r=min(2,seen[int(a)]);seen[int(a)]+=1
  ix=((((min(h//16,7)*2+int(a in src))*4+c)*3+pr)*3+r)
  j=(ix*4+bisect.bisect_right([-.5,0,.5],q))*3+bisect.bisect_right([.05,.25],v)
  out.append([ix,j,j*3+bisect.bisect_right([1.25,2.25],de)])
 return np.array(out).T
def scalar_state(P,A,Z,D):
 s=[np.zeros(len(P),np.int32)]+[np.zeros(len(P)) for _ in range(3)]+[np.zeros(len(P),int)];scalar_update(s,A,Z,D);return s
def scalar_update(s,A,Z,D):
 for a,z,d in zip(A,Z,D):
  s[0][a]+=1;s[1][a]+=z;s[2][a]+=z*z;s[3][a]+=min(d,4);s[4][a]=max(s[4][a],min(d,4))
def scalar_law(s,P,h):
 n,w=s[:2];leg=np.flatnonzero(P);v=np.zeros(len(P));score=np.array([np.float32(w[a])/np.float32(n[a]) if n[a] else np.float32(0) for a in leg],np.float32)
 score=score+np.float32(1.4)*P[leg].astype(np.float32)*np.sqrt(np.float32(h))/(np.float32(1)+n[leg].astype(np.float32));p=np.exp(BETA*(score.astype(float)-float(score.max())));p/=sum(p);v[leg]=p;return v
def scalar_q(s,P,src,term,h,A,sym,k,models,g,j,idx):
 a=A[k];n=s[0][a];m=s[4][a];t=term[a];q=models[f'{g}_{MODELS[j] if j<3 else "M"}'][idx[j if j<3 else 1,k]].copy()
 if j<3:return q
 allowed=[]
 for y in range(K):
  z,d=decode(y)
  if t!=2:ok=d==1 and z==t
  elif n==0:ok=d==1
  else:ok=2<=d<=min(4,m+1)
  allowed.append(ok)
 q[np.logical_not(allowed)]=0;q/=sum(q)
 prev=[i for i in range(k) if A[i]==a]
 if j>=4 and prev and n==0 and t==2:q[:]=0;q[sym[prev[-1]]]=1
 if j==5 and prev and n>0 and t==2:
  c=int(n>=2)+int(n>=4);ix=((min(h//32,3)*3+c)*4+min(m-1,3))*2+min(len(prev)-1,1);lam=models[f'J{g}'][ix];q*=1-lam;q[sym[prev[-1]]]+=lam
 return q
def verify_scalar(a,models,g,rec,e):
 P=a['prior'];M=a['meta'];out=[]
 for i in range(len(P)):
  p=P[i];term=a['term'][i];src=set(a['sources'][i]);A=a['actions'][i];Z=a['marks'][i];D=a['depth'][i];s=scalar_state(p,A[:16],Z[:16],D[:16]);ll=np.zeros(6)
  for h in [16,20]:
   aa=A[h:h+4];k=encode(Z[h:h+4],D[h:h+4]);v=scalar_law(s,p,h);ix=scalar_ids(s,p,src,h,aa)
   for j in range(6):
    for l in range(4):q=scalar_q(s,p,src,term,h,aa,k,l,models,g,j,ix);ll[j]-=math.log(v[aa[l]])+math.log(q[k[l]])
   z,d=decode(k);scalar_update(s,aa,z,d)
  out.append(ll/8)
 ck(e,'scalar_path',means(np.array(out),M),rec['root_scores'],2e-12)
def verify_roll(a,models,g,e):
 a=subset(a,slice(0,1));P=a['prior'][0];src=set(a['sources'][0]);term=a['term'][0];seed=11299+g;v=simulate(a,models,g,24,16,seed,e);rng=np.random.default_rng(seed);U=rng.random((2,PART,4));V=rng.random(U.shape)
 for j,name in enumerate(MODELS):
  ys=[];xx=[]
  for i in range(PART):
   s=scalar_state(P,a['actions'][0,:16],a['marks'][0,:16],a['depth'][0,:16])
   for l,h in enumerate([16,20]):
    p=scalar_law(s,P,h);c=np.cumsum(p);c[-1]=1;A=np.searchsorted(c,U[l,i],side='right');ix=scalar_ids(s,P,src,h,A);sym=np.zeros(4,int)
    for k in range(4):
     q=scalar_q(s,P,src,term,h,A,sym,k,models,g,j,ix);c=np.cumsum(q);c[-1]=1;sym[k]=np.searchsorted(c,V[l,i,k],side='right')
    z,d=decode(sym);scalar_update(s,A,z,d)
   n,w,s2,d,mx=s;m=w.sum()/24;c=sum(n[k] for k in src)/24;p=sum(scalar_law(s,P,24)[k] for k in src);var=s2.sum()/24-m*m;ys.append(3*bisect.bisect_right([1/16,1/4],c)+bisect.bisect_right([-.2,.2],m));xx.append([c,m,p,var,d.sum()/24])
  prob=(np.bincount(ys,minlength=9)+1/9)/(PART+1);ck(e,'scalar_roll_PMF',prob,v[name][8]['p'][0]);ck(e,'scalar_roll_moments',np.mean(xx,0),v[name][8]['mean'][0],2e-12)
def check_topology(r):
 with gzip.open(B/r['path'],'rt') as f:q=json.load(f)
 events=q['trace']['events'];first={():-1};out={}
 for i,v in enumerate(events):
  p=tuple(v['actions']);wave=i//4
  for j in range(len(p)):
   u=p[:j];assert u in first and first[u]<wave and not out.get(u,False)
  assert p not in first or first[p]==wave or out[p]
  if p in first:assert out[p]==v['terminal']
  else:first[p]=wave;out[p]=v['terminal']
 return len(events)
def strata(g):
 # paired root-block means, no retuning; root type intentionally part of experimental design.
 rows=[]
 for role in ['random','tactical_four']:
  ix=slice(0,8) if role=='random' else slice(8,12)
  for x in g:
   for q in x['forecasts']:
    a=np.array(q['root_scores'])[ix]
    if a.ndim==2:
     delta=a[:,1]-a[:,4];row=dict(kind='path',gain_T_vs_M_ci=ci(delta).tolist(),mean_scores=a.mean(0).tolist())
    else:
     delta=a[:,2,0]-a[:,5,0];row=dict(kind='rollout',gain_T_vs_M_ci=ci(delta).tolist(),mean_scores=a.mean(0)[:,0].tolist())
    rows.append(dict(type=role,family=x['family'],budget=x['budget'],start=q['start'],h=q['h'],**row))
 return rows
def contribution(a,models,g):
 P=a['prior'];sm=sector_mask(P,a['sources']);term=a['term'];s=state6(P);c=Counter();total=Counter();copygain=0.
 for h in range(0,a['actions'].shape[1],4):
  A=a['actions'][:,h:h+4];Z=a['marks'][:,h:h+4];D=a['depth'][:,h:h+4];k=encode(Z,D);q,qs,mass,ok,n,m,t,last,r=prepare(s,P,sm,term,h,A,models,g,3)
  assert np.all(np.take_along_axis(ok,k[...,None],2)[...,0]);gain=-np.log(mass)
  for key,mask in [('terminal',t!=2),('unvisited_nonterminal',(t==2)&(n==0)),('visited_nonterminal',(t==2)&(n>0))]:
   c[key]+=int(mask.sum());total[key]+=float(gain[mask].sum())
  z,d=decode(k);update6(s,A,z,d)
 return dict(counts=dict(c),total_support_gain=dict(total),scope='All fresh wave start0 through full budget, projected actual symbols, separate diagnostic from h0>=16 path comparison.')
def main():
 t=time.monotonic();e={};src={};raw={};tot=Counter();aud={}
 for role in ['old','r110','r111','fresh']:
  a=read(S/f'TOPOLOGY_{role}112.json');assert all(sha(S/k)==h for k,h in a['files'].items());tot.update(a['counts']);aud[role]=a
  for r in a['raw_receipts']:assert r['path'] not in raw;raw[r['path']]=r['sha256']
 assert len(raw)==9984 and tot['events']==1198080 and tot['waves']==299520
 for n,f in [(111,'MODEL_FREEZE111.json'),(111,'MODELS111.npz'),(111,'ORIGINAL_SOURCE111.json'),(111,'CONVERGENCE111.json'),(111,'SUMMARY111.json'),(110,'MODELS110.npz'),(110,'MODEL_FREEZE110.json'),(108,'RELAXATION108.json'),(109,'RELEASE_PACKAGE109.json'),(86,'REGISTRATION.json'),(86,'RNG_AUDIT86.json'),(74,'PULSE_PATCH74.json')]:pin(n,f,src)
 for role in ['old','r110','r111']:
  for r in aud[role]['groups']:
   g,b=r['family'],r['budget'];name=f'DATA111_{dict(old="old",r110="external",r111="fresh")[role]}_{g}_{b}.npz';pin(111,name,src)
 source_contract(src)
 fr=read(S/'MODEL_FREEZE112.json');assert sha(S/'MODELS112.npz')==fr['model_sha'] and sha(S/'support112.py')==fr['fit_code_sha'] and sha(S/'REGISTRATION.json')==fr['registration_sha'] and sha(S/'THEORY_REGISTERED112.md')==fr['contract_sha']
 for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(B/'mqft_restore69_20261126'/f)==sha(R/f)
 original=read(R/'ORIGINAL_SOURCE111.json');archives={'quantum.zip':Path.home()/'quantum.zip','omoknuni_quantum-main.zip':Path.home()/'Dropbox/omoknuni_quantum-main.zip','mcts_study.zip':Path.home()/'Dropbox/personal_projects/mcts_study.zip'}
 assert all(sha(p)==original['archives'][k] for k,p in archives.items())
 with zipfile.ZipFile(archives['omoknuni_quantum-main.zip']) as z:
  for r in original['items']:
   a=z.read(r['member']);assert hashlib.sha256(a).hexdigest()==r['member_sha'];l,u=r['source_lines'];ls=a.decode().splitlines();assert '\n'.join(f'{i+1}: {x}' for i,x in enumerate(ls[l-1:u],l-1))+'\n'==r['exact_source_span']
 with zipfile.ZipFile(archives['mcts_study.zip']) as z:
  for r in original['study']:
   a=z.read(r['member']);assert hashlib.sha256(a).hexdigest()==r['sha256'];ls=a.decode().splitlines();assert all(ls[x['line']-1]==x['text'] for x in r['matching_lines'])
 dump(S/'ORIGINAL_SOURCE112.json',original)
 # Independent fresh chronological topology and RNG checks.
 with cf.ProcessPoolExecutor(max_workers=8) as pool:assert sum(pool.map(check_topology,aud['fresh']['raw_receipts'],chunksize=8))==55296
 models=load(S/'MODELS112.npz');old=load(R/'MODELS111.npz');assert all(np.array_equal(models[k],v) for k,v in old.items())
 reg=read(S/'REGISTRATION.json');geo=set((B/'mqft_restore61_20261126/R60_ORBITS.txt').read_text().splitlines())
 for n in [79,80,81,82,84,86,110,111]:
  p=next(B.glob(f'mqft_restore{n}_20*'))/'REGISTRATION.json';geo.update(x['orbit'] for x in read(p).get('cores',[]) if 'orbit' in x)
 for x in reg['cores']:
  k=orbit(board(x['moves'])).hex();assert k==x['orbit'] and k not in geo;geo.add(k)
 streams={};con=[];ev=read(S/'EVALUATION112.json');pg=[x for x in ev['path_groups'] if x['role']=='fresh'];rg=[x for x in ev['rollout_groups'] if x['role']=='fresh']
 for g in range(3):
  # independently accumulate J counts by row and scalar bin indexing.
  a=load(S/f'TOPOLOGY112_old_{g}_128.npz');a=subset(a,a['meta'][:,0]<3);w=weights(a['meta']);c=np.zeros(DIMJ);z=c.copy()
  for i in range(len(w)):
   for k in np.flatnonzero((a['pre_n'][i]>0)&(a['terminal_action'][i]==2)&(a['repeats'][i]>0)):
    n=a['pre_n'][i,k];m=a['pre_max'][i,k];r=a['repeats'][i,k];ix=((min(k//32,3)*3+int(n>=2)+int(n>=4))*4+min(m-1,3))*2+min(r-1,1);c[ix]+=w[i];z[ix]+=w[i]*a['previous_same_leaf'][i,k]
  glob=(z.sum()+1)/(c.sum()+2);p=[]
  for i in range(DIMJ):
   j=i//8*8;parent=(sum(z[j:j+8])+8*glob)/(sum(c[j:j+8])+8);p.append((z[i]+8*parent)/(c[i]+8))
  ck(e,'scalar_J_fit',p,models[f'J{g}'],1e-11)
  for b in [64,128]:
   a=dataset('fresh',g,b);rr=[r for r in aud['fresh']['raw_receipts'] if (r['family'],r['budget'])==(g,b)]
   for r,u in zip(rr,a['uniforms']):
    sd=r['seed'];u=u.tolist()
    if sd in streams:assert streams[sd]==u
    else:streams[sd]=u
   rec=next(x for x in pg if (x['family'],x['budget'])==(g,b));verify_scalar(a,models,g,next(x for x in rec['forecasts'] if (x['start'],x['h'])==(16,8)),e)
   con.append(dict(family=g,budget=b,**contribution(a,models,g)))
   if b==64:verify_roll(a,models,g,e)
  print('INDEPENDENT',g,flush=True)
 assert len(streams)==384 and sum(map(len,streams.values()))==36864
 dump(S/'RNG_INPUT112.json',[dict(seed=k,u=v) for k,v in sorted(streams.items())])
 p=B/'mqft_restore61_20261126/mqft_trained_rng61';assert sha(p)==read(B/'mqft_restore86_20261127/RNG_AUDIT86.json')['binary_sha'];src[str(p.relative_to(B))]=sha(p)
 ra=json.loads(subprocess.check_output([str(p),str(S/'RNG_INPUT112.json')],text=True));assert ra['streams']==384 and ra['independent_uniforms']==36864 and ra['max_error']<2e-16;dump(S/'RNG_AUDIT112.json',ra)
 e.update(ev['checks'])
 def cmp(groups,key,vec=False):
  z=np.array([q[key] for r in groups for q in r['forecasts']]);z=z[:,:,0] if vec else z
  return dict(n=len(z),positive=int((z[:,0]>1e-12).sum()),positive_CI=int((z[:,1]>1e-12).sum()),negative_CI=int((z[:,2]<-1e-12).sum()),mean=float(z[:,0].mean()))
 comp={'path':{k:cmp(pg,k) for k in ['S_vs_M_ci','T_vs_S_ci','J_vs_T_ci','T_vs_M_ci','T_vs_D_ci']},'rollout':{k:cmp(rg,k,True) for k in ['S_vs_M_ci','T_vs_S_ci','J_vs_T_ci','T_vs_M_ci','T_vs_PV_ci']}}
 fresh=[]
 for r in rg:
  p=next(x for x in pg if (x['family'],x['budget'])==(r['family'],r['budget']));fresh.append(dict(family=r['family'],budget=r['budget'],path_mean_NLL=np.mean([x['NLL_ci'][0] for x in p['forecasts']],0).tolist(),rollout_mean_NLL=np.mean([np.array(x['scores_ci'])[0,:,0] for x in r['forecasts']],0).tolist(),violations=r['violations'],eligible=r['eligible']))
 counts=dict(prior_paths=9408,new_paths=576,new_backups=55296,raw_receipts=len(raw),topology_events=tot['events'],topology_waves=tot['waves'],fresh_path_cases=sum(q['paths'] for r in pg for q in r['forecasts']),all_path_cases=sum(q['paths'] for r in ev['path_groups'] for q in r['forecasts']),fresh_rollout_cases=sum(q['paths'] for r in rg for q in r['forecasts']),all_rollout_cases=sum(q['paths'] for r in ev['rollout_groups'] for q in r['forecasts']),particle_starts=sum(r['particle_starts'] for r in ev['rollout_groups']),particle_waves=sum(r['particle_waves'] for r in ev['rollout_groups']),rng_streams=384,rng_uniforms=36864)
 vi=np.sum([r['violations'] for r in rg],0);el=np.sum([r['eligible'] for r in rg],0);assert np.all(vi[3:,0]==0) and np.all(vi[4:,1]==0)
 st=strata(pg+rg);dump(S/'STRATA112.json',dict(rows=st,scope='Random eight vs tactical four geometry blocks; descriptive pointwise t intervals, no selection or population equivalence.'))
 dump(S/'SUPPORT_GAIN112.json',dict(groups=con,scope='Separate full-history from clock0 support-gain decomposition, not same h0>=16 path likelihood.'))
 controls=dict(q=['1/10','1/5','1/10','3/5'],support_mass='2/5',normalized=['1/4','1/2','1/4'],NLL_gain='log(5/2)',three_identical_symbol_copy_KL='log(8)',scope='Exact Wolfram symbolic example; independent-copy joint law vs diagonal shared symbol distribution, not actual entropy estimate.')
 dump(S/'CONTROLS112.json',controls)
 dump(S/'SUMMARY112.json',dict(status='PASS_SCOPED',counts=counts,topology=dict(tot),fresh_topology=aud['fresh']['counts'],comparisons=comp,fresh=fresh,simulation_violations=vi.tolist(),simulation_eligible=el.tolist(),scope='Source-derived admissible support, exact copy for same unvisited leaf, approximate visited repeat J. No exact downstream state law or physical clock.'))
 dump(S/'INDEPENDENT112.json',dict(status='PASS_SCOPED',counts=counts,checks=e,raw_receipts=raw,source_hashes=src,rng=ra,software=dict(python=sys.version,numpy=np.__version__,platform=platform.platform()),independence='Source build audit, separate chronological prefix check on all576 fresh traces, scalar J fit/path and rollout, independent RNG; same-agent.',seconds=time.monotonic()-t))
 print('VERIFY',counts,e,flush=True);print('TOP',dict(tot),'COMP',comp,flush=True)
if __name__=='__main__':main()
