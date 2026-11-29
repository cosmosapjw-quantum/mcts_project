from rollout111 import *
import zipfile,subprocess,bisect
from collections import Counter
def scalar_update(s,A,Z,D):
 for a,z,d in zip(A,Z,D):
  s[0][a]+=1;s[1][a]+=z;s[2][a]+=z*z;s[3][a]+=min(d,4)
def scalar_state(P,A,Z,D):
 s=[np.zeros(len(P),np.int32)]+[np.zeros(len(P)) for _ in range(3)]
 scalar_update(s,A,Z,D);return s
def scalar_ids(s,P,src,h,A):
 n,w,s2,d=s;out=[];seen=Counter();nl=np.count_nonzero(P)
 for a in A:
  nn=n[a];q=w[a]/nn if nn else 0.;v=s2[a]/nn-q*q if nn else 0.;de=d[a]/nn if nn else 0.
  c=bisect.bisect_right([1,2,4],nn);pr=bisect.bisect_right([.5,2],nl*P[a]);r=min(2,seen[int(a)]);seen[int(a)]+=1
  ix=((((min(h//16,7)*2+int(a in src))*4+c)*3+pr)*3+r)
  j=(ix*4+bisect.bisect_right([-.5,0,.5],q))*3+bisect.bisect_right([.05,.25],v)
  out.append([ix,j,j*3+bisect.bisect_right([1.25,2.25],de)])
 return np.array(out).T
def scalar_law(s,P,h):
 n,w,s2,d=s;leg=np.flatnonzero(P);v=np.zeros(len(P))
 score=np.array([np.float32(w[a])/np.float32(n[a]) if n[a] else np.float32(0) for a in leg],np.float32)
 score=score+np.float32(1.4)*P[leg].astype(np.float32)*np.sqrt(np.float32(h))/(np.float32(1)+n[leg].astype(np.float32))
 z=BETA*score.astype(float);p=np.exp(z-z.max());p/=sum(p);v[leg]=p;return v
def independently_fit(g,a,models,e):
 a=subset(a,a['meta'][:,0]<3);M=a['meta'];r=M[:,2]+np.array([0,48,72])[M[:,0]];ct=Counter(r);w=np.array([1/ct[k] for k in r]);w*=len(w)/w.sum()
 counts=[np.zeros((d,K)) for d in DIM];total=np.zeros(K);first=Counter()
 for i in range(len(M)):
  P=a['prior'][i];src=set(a['sources'][i]);s=scalar_state(P,[],[],[])
  for h in range(0,128,4):
   A=a['actions'][i,h:h+4];Z=a['marks'][i,h:h+4];D=a['depth'][i,h:h+4];idx=scalar_ids(s,P,src,h,A)
   k=4*np.clip(np.rint((Z+1)*10).astype(int),0,20)+np.minimum(D,4)-1
   seen=set()
   for l,ac in enumerate(A):
    if not s[0][ac] and ac not in seen:first['eligible']+=1;first['depth_gt1']+=int(D[l]>1)
    seen.add(ac);total[k[l]]+=w[i]
    for j in range(3):counts[j][idx[j,l],k[l]]+=w[i]
   scalar_update(s,A,Z,D)
 prior=(total+8/K)/(total.sum()+8)
 for j,d in enumerate(DIM):
  back=prior if j==0 else prior[np.arange(d)//(12 if j==1 else 3)]
  prior=(counts[j]+8*back)/(counts[j].sum(1,keepdims=True)+8)
  ck(e,'independent_emission_fit',prior,models[f'{g}_{MODELS[j]}'],1e-11)
 return dict(first)
def scalar_path(a,g,models,e,record):
 # All prospective trajectories at start16/horizon8.
 M=a['meta'];out=[]
 for i in range(len(M)):
  P=a['prior'][i];src=set(a['sources'][i]);A=a['actions'][i];Z=a['marks'][i];D=a['depth'][i];s=scalar_state(P,A[:16],Z[:16],D[:16]);ls=np.zeros(3)
  for h in [16,20]:
   aa=A[h:h+4];zz=Z[h:h+4];dd=D[h:h+4];sym=4*np.clip(np.rint((zz+1)*10).astype(int),0,20)+np.minimum(dd,4)-1
   p=scalar_law(s,P,h);idx=scalar_ids(s,P,src,h,aa)
   for j,name in enumerate(MODELS):ls[j]-=sum(math.log(p[x])+math.log(models[f'{g}_{name}'][idx[j,l],sym[l]]) for l,x in enumerate(aa))
   scalar_update(s,aa,(sym//4-10)/10.,sym%4+1)
  out.append(ls/8)
 ck(e,'independent_projected_path',means(np.array(out),M),record['root_values'],2e-12)
def scalar_roll(a,g,models,e):
 # Same random numbers, independent scalar update and inverse CDF on one trajectory, h=16->24.
 a=subset(a,slice(0,1));P=a['prior'][0];src=set(a['sources'][0]);seed=111999+g;z=one_batch(a,models,g,24,16,seed,e)
 rng=np.random.default_rng(seed);U=rng.random((2,PART,4));V=rng.random(U.shape)
 for j,name in enumerate(MODELS):
  vals=[];ys=[]
  for i in range(PART):
   s=scalar_state(P,a['actions'][0,:16],a['marks'][0,:16],a['depth'][0,:16])
   for k,h in enumerate([16,20]):
    p=scalar_law(s,P,h);c=np.cumsum(p);c[-1]=1.;A=np.searchsorted(c,U[k,i],side='right');idx=scalar_ids(s,P,src,h,A)[j]
    q=models[f'{g}_{name}'][idx];cc=np.cumsum(q,axis=1);cc[:,-1]=1.;sym=np.array([np.searchsorted(c0,u,side='right') for c0,u in zip(cc,V[k,i])])
    scalar_update(s,A,(sym//4-10)/10.,sym%4+1)
   n,w,s2,d=s;m=w.sum()/24;c=sum(n[x] for x in src)/24;pr=sum(scalar_law(s,P,24)[x] for x in src);v=s2.sum()/24-m*m
   vals.append([c,m,pr,v,d.sum()/24]);ys.append(3*bisect.bisect_right([1/16,1/4],c)+bisect.bisect_right([-.2,.2],m))
  pred=(np.bincount(ys,minlength=9)+1/9)/(PART+1);ck(e,'independent_rollout_PMF',pred,z[name][8]['p'][0]);ck(e,'independent_rollout_means',np.mean(vals,0),z[name][8]['mean'][0],2e-12)
def support(a,g,models):
 P=a['prior'];sm=sector_mask(P,a['sources']);s=state(P);n=len(P);N=0;viol=0;loss=np.zeros(3);mass=np.zeros(3);max_mass=np.zeros(3)
 for h in range(0,a['actions'].shape[1],4):
  A=a['actions'][:,h:h+4];Z=a['marks'][:,h:h+4];D=a['depth'][:,h:h+4];i=indices(A);f=s[0][i,A]==0
  for k in range(1,4):f[:,k]&=~np.any(A[:,:k]==A[:,k,None],axis=1)
  N+=int(f.sum());viol+=int((D[f]>1).sum());idx=features(s,P,sm,h,A)
  for j,name in enumerate(MODELS):
   q=models[f'{g}_{name}'][idx[j][f]].reshape(-1,21,4).sum(1)[:,0]
   loss[j]-=np.log(q).sum();mass[j]+=(1-q).sum();max_mass[j]=max(max_mass[j],float((1-q).max()) if len(q) else 0.)
  update(s,A,Z,D)
 return dict(eligible=N,violations=viol,mean_off_support=(mass/N).tolist(),max_off_support=max_mass.tolist(),conditional_support_NLL_gain_if_restricted=(loss/N).tolist())
def comparison(groups,key,vec=False):
 z=np.array([r[key] for x in groups for r in x['forecasts']]);z=z[:,:,0] if vec else z
 return dict(n=len(z),point_positive=int((z[:,0]>1e-12).sum()),positive_CI=int((z[:,1]>1e-12).sum()),negative_CI=int((z[:,2]<-1e-12).sum()),mean=float(z[:,0].mean()))
def main():
 t=time.monotonic();e={};src={};raw={};aud={}
 for role in ['old','external','fresh']:
  q=read(S/f'EXTRACT_{role}111.json');assert all(sha(S/k)==h for k,h in q['files'].items())
  for k,v in q['checks'].items():e[k]=max(e.get(k,0.),v)
  for k,h in q['source_hashes'].items():assert k not in src or src[k]==h;src[k]=h
  for x in q['raw_receipts']:assert x['path'] not in raw;raw[x['path']]=x['sha256']
  aud[role]=q
 assert len(raw)==9408
 fr=read(S/'MODEL_FREEZE111.json');reg=read(S/'REGISTRATION.json');ac=read(S/'ACQUISITION111.json')
 assert fr['model_sha']==sha(S/'MODELS111.npz') and fr['fit_code_sha']==sha(S/'marked111.py') and fr['registration_sha']==sha(S/'REGISTRATION.json') and ac['model_freeze_sha']==sha(S/'MODEL_FREEZE111.json') and fr['old_extract_sha']==sha(S/'EXTRACT_old111.json')
 assert reg['contract_sha']==sha(S/'THEORY_REGISTERED111.md')
 for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(B/'mqft_restore69_20261126'/f)==sha(B/'mqft_restore110_20261129'/f)
 for n,f in [(110,'MODELS110.npz'),(110,'MODEL_FREEZE110.json'),(110,'SUMMARY110.json'),(110,'ORIGINAL_SOURCE110.json'),(110,'CONVERGENCE110.json'),(108,'RELAXATION108.json'),(109,'RELEASE_PACKAGE109.json'),(109,'deliverable/tables/ORIGINAL_SOURCES109.json'),(86,'RNG_AUDIT86.json'),(86,'REGISTRATION.json')]:pin(n,f,src)
 # Verify original archive bytes and exact source spans/sections using the actual R110 source crosswalk.
 original=read(B/'mqft_restore110_20261129'/'ORIGINAL_SOURCE110.json');archives={'quantum.zip':Path.home()/'quantum.zip','omoknuni_quantum-main.zip':Path.home()/'Dropbox/omoknuni_quantum-main.zip','mcts_study.zip':Path.home()/'Dropbox/personal_projects/mcts_study.zip'}
 assert all(sha(p)==original['archives'][k] for k,p in archives.items())
 with zipfile.ZipFile(archives['omoknuni_quantum-main.zip']) as z:
  for r in original['items']:
   a=z.read(r['member']);assert hashlib.sha256(a).hexdigest()==r['member_sha'];l,u=r['source_lines'];ls=a.decode().splitlines();assert '\n'.join(f'{i+1}: {x}' for i,x in enumerate(ls[l-1:u],l-1))+'\n'==r['exact_source_span']
 with zipfile.ZipFile(archives['mcts_study.zip']) as z:
  for r in original['study']:
   a=z.read(r['member']);assert hashlib.sha256(a).hexdigest()==r['sha256'];ls=a.decode().splitlines();assert all(ls[x['line']-1]==x['text'] for x in r['matching_lines'])
 assert len(original['items'])==11 and len(original['study'])==9;dump(S/'ORIGINAL_SOURCE111.json',original)
 # Raw RNG verification with independent Rust stream reproducer and D4 registration audit.
 streams={}
 for g in range(3):
  for b in [64,128]:
   a=load(S/f'DATA111_fresh_{g}_{b}.npz');rows=[x for x in aud['fresh']['raw_receipts'] if x['family']==g and x['budget']==b]
   assert len(rows)==len(a['meta'])==128
   for r,u in zip(rows,a['uniforms']):
    sd=r['seed'];u=u.tolist()
    if sd in streams:assert streams[sd]==u
    else:streams[sd]=u
 assert len(streams)==512 and sum(map(len,streams.values()))==49152
 dump(S/'RNG_INPUT111.json',[dict(seed=k,u=v) for k,v in sorted(streams.items())])
 p=B/'mqft_restore61_20261126/mqft_trained_rng61';assert sha(p)==read(B/'mqft_restore86_20261127/RNG_AUDIT86.json')['binary_sha'];src[str(p.relative_to(B))]=sha(p)
 rg=json.loads(subprocess.check_output([str(p),str(S/'RNG_INPUT111.json')],text=True));assert rg['streams']==512 and rg['independent_uniforms']==49152 and rg['max_error']<2e-16;rg.update(binary_sha=sha(p),input_sha=sha(S/'RNG_INPUT111.json'));dump(S/'RNG_AUDIT111.json',rg)
 old=set((B/'mqft_restore61_20261126/R60_ORBITS.txt').read_text().splitlines())
 for n in [79,80,81,82,84,86,110]:
  p=next(B.glob(f'mqft_restore{n}_20*'))/'REGISTRATION.json';old.update(x['orbit'] for x in read(p).get('cores',[]) if 'orbit' in x)
 for x in reg['cores']:
  k=orbit(board(x['moves'])).hex();assert k==x['orbit'] and k not in old;old.add(k)
 models=load(S/'MODELS111.npz');path=read(S/'PATH111.json');roll=read(S/'ROLLOUT111.json');assert roll['array_sha']==sha(S/'ROLLOUT111.npz');e.update(path['checks']);e.update(roll['checks'])
 support_rows=[];dev=[]
 for g in range(3):
  a=load(S/f'DATA111_old_{g}_128.npz');dev.append(independently_fit(g,a,models,e))
  for role in ['old','external','fresh']:
   for b in ([128] if role=='old' else [64,128]):
    a=load(S/f'DATA111_{role}_{g}_{b}.npz');v=support(a,g,models);support_rows.append(dict(role=role,family=g,budget=b,**v))
    if role=='fresh':
     r=next(x for x in path['groups'] if (x['role'],x['family'],x['budget'])==(role,g,b));scalar_path(a,g,models,e,next(x for x in r['forecasts'] if x['start']==16 and x['h']==8));scalar_roll(a,g,models,e)
  print('INDEPENDENT family',g,dev[-1],flush=True)
 dump(S/'SUPPORT111.json',dict(groups=support_rows,development_independent=dev,scope='Post-freeze diagnostic: first unvisited action with no earlier same-action draw in wave; observed depth support and model mass outside it. No model refit or constrained rollout in R111.'))
 with np.load(S/'ROLLOUT111.npz') as z:
  for r in roll['groups']:
   role=r['role'];g=r['family'];b=r['budget'];a=load(S/f'DATA111_{role}_{g}_{b}.npz')
   if role=='external':a=subset(a,a['meta'][:,4]<2)
   M=a['meta']
   for q in r['forecasts']:
    k=f'{role}_{g}_{b}_{q["start"]}_{q["h"]}';p=z[k];y=z[k+'_Y'];m=z[k+'_mean'];x=z[k+'_X'];ll=np.stack([scores(p[:,j],y) for j in range(5)],1);ck(e,'independent_endpoint_scores',means(ll,M),q['root_scores']);ck(e,'independent_continuous_MSE',ci(means((m-x[:,None])**2,M)),q['squared_error_ci'])
 pg=[x for x in path['groups'] if x['role']=='fresh'];rg0=[x for x in roll['groups'] if x['role']=='fresh']
 # selector-only finite conditional projection bound and exact analytic control.
 controls=dict(beta='10/3',grid_step='1/10',per_selection_uniform_real_KL_upper='1/72',four_selection_wave_upper='1/18',Wolfram_two_state_KL=math.log((1+3*math.exp(1/3))/4)-.25,scope='Real-arithmetic bound for same root/action history; actual float32 residual checked. Not mark component or autonomous path bound.')
 dump(S/'CONTROLS111.json',controls)
 counts=dict(prior_paths=8640,dev_paths=4032,new_paths=768,new_backups=73728,raw_receipts=len(raw),rng_streams=512,rng_uniforms=49152,path_cases=sum(q['paths'] for r in path['groups'] for q in r['forecasts']),fresh_path_cases=sum(q['paths'] for r in pg for q in r['forecasts']),rollout_cases=roll['endpoint_cases'],fresh_rollout_cases=sum(q['paths'] for r in rg0 for q in r['forecasts']),particles=64,particle_starts=roll['particle_starts'],particle_waves=roll['simulated_particle_waves'],first_wave_cases=roll['first_wave_cases'])
 summary=dict(status='PASS_SCOPED',counts=counts,path_comparisons={k:comparison(pg,k) for k in ['M_vs_C_ci','D_vs_M_ci','D_vs_C_ci']},rollout_comparisons={k:comparison(rg0,k,True) for k in ['D_vs_C_ci','D_vs_M_ci','D_vs_PV_ci','M_vs_PV_ci']},fresh=[])
 for r in rg0:
  p=next(x for x in pg if x['family']==r['family'] and x['budget']==r['budget']);v=np.array([q['scores_ci'][0] for q in r['forecasts']]);m=np.array([q['total_path_per_event_ci'][0] for q in p['forecasts']]);q=np.array([q['selector_KL_per_event_ci'][0] for q in p['forecasts']]);err=p['errors'];a=np.array([q['half_bank_score_ci'][0] for q in r['forecasts']])
  summary['fresh'].append(dict(family=r['family'],budget=r['budget'],mean_rollout_NLL=v.mean(0)[:,0].tolist(),mean_path_NLL=m.mean(0).tolist(),mean_selector_KL=float(q.mean()),max_selector_KL=max(x['max_selector_KL'] for x in err),max_score_error=max(x['max_score_error'] for x in err),half_bank_mean_abs_NLL_difference=np.abs(a[:,:,0,0]-a[:,:,1,0]).mean(0).tolist(),first_wave=r['first_wave']))
 summary['fresh_support']=[x for x in support_rows if x['role']=='fresh'];summary['scope']='Continuous selector preserved initially; quantized marked path law and free rollout differ. No exact downstream closure or physical timescale.'
 dump(S/'SUMMARY111.json',summary)
 dump(S/'INDEPENDENT111.json',dict(status='PASS_SCOPED',counts=counts,checks=e,raw_receipts=raw,source_hashes=src,rng=rg,software=dict(python=sys.version,numpy=np.__version__,platform=platform.platform()),independence='Independent scalar feature fit over 516096 dev events, scalar projected likelihood, scalar particle rollout, independent endpoint score reaggregation and RNG; same agent.',seconds=time.monotonic()-t))
 print('VERIFIED',counts,e,flush=True);print('SUMMARY',summary['path_comparisons'],summary['rollout_comparisons'],summary['fresh_support'],flush=True)
if __name__=='__main__':main()
