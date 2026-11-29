from common116 import *
import sys,gzip,subprocess
from mqft.campaign import verify_state,validate_receipt,load_plan
from mqft.path_law import replay
from mqft.rapfi import verify
L=int(sys.argv[1]);N=L*L;O=B/'mqft_restore49_20261126';P=B/'mqft_restore39_20261125/repo';R=read(S/f'REGISTRATION_L{L}.json');REG=read(S/'REGISTRATION.json')
assert sha(O/'runtime_verified'/f'mqft-L{L}')==R['backend_sha'] and verify(P/'.external/rapfi')==R['model']
assert sha(S/'THEORY_REGISTERED116.md')==R['contract_sha']==REG['contract_sha'] and sha(S/f'REGISTRATION_L{L}.json')==REG['size_registrations'][str(L)]
assert sha(O/'family'/f'L{L}'/'SOURCE_MANIFEST.json')==R['source_manifest_sha']
helper=B/'mqft_restore46_20261126/runtime/mqft-rng-replay';assert sha(helper)==read(B/'mqft_restore46_20261126/PHYSICS_RESULTS.json')['rng_replay_sha256']
rp=subprocess.Popen([str(helper)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
xx=np.arange(N)%L;yy=np.arange(N)//L
F=np.stack([np.cos(np.pi*k*(a+.5)/L) for k in (1,2) for a in (xx,yy)],1)
E=np.array([(y*L+x,y*L+x+1) for y in range(L) for x in range(L-1)]+[(y*L+x,(y+1)*L+x) for y in range(L-1) for x in range(L)],int)
eps=np.array([.1,.25,.5,1.]);ERR={};rows=[];M=[];X=[];A=[];receipt=[];draws=samples=0;U={}
def err(k,a,b,tol=1e-8):ck(ERR,k,a,b,tol)
def occ(n,k):
 q=math.exp(k*math.log1p(-1/n));r=math.exp(k*math.log1p(-2/n));return [1-q,max(0.,(q*(1-q)+(n-1)*(r-q*q))/n)]
def one(j,tr,rc,p):
 global draws,samples
 sp=tr['spec'];rep=tr['replicas'][0];B0=sp['budget'];beta=sp['root_law']['beta_p'][0];h=sp['root_law']['logit_h'];a0=sp['source_action'];n=R['nlegal'];c=sp['c_puct'];assert len(rep['events'])==B0 and sp==dict(j['spec'],c_puct=float(np.float32(j['spec']['c_puct'])))
 verify_state(tr['root'],j['opening'])
 v=replay(rep,sp);err('score',v['root_score_max_error'],0,2e-5)
 es=sorted(rep['events'],key=lambda e:e['root_selection']['clock']);assert [e['root_selection']['law']['t'] for e in es]==list(range(B0))
 msg=dict(spec_seed=sp['seed'],replica_seed=rep['seed'],root_uniforms=[e['root_selection']['law']['u'] for e in es],evaluations=rep['evaluations'])
 rp.stdin.write(json.dumps(msg,separators=(',',':'))+'\n');rp.stdin.flush();q=json.loads(rp.stdout.readline());err('rng',q['max_root_u_error'],0);err('sample_log',q['max_sample_log_error'],0);draws+=q['root_draws'];samples+=q['sample_draws']
 u=np.array(msg['root_uniforms']);sid=sp['seed']
 if sid in U:assert np.array_equal(U[sid],u)
 else:U[sid]=u
 a=np.array([e['actions'][0] for e in es]);z=np.array([e['root_value'] for e in es]);d=np.array([len(e['actions']) for e in es])
 assert all(e['root_value']==(-1)**len(e['actions'])*e['leaf_value'] for e in es)
 board0=np.array(tr['root']['board']);leg=np.flatnonzero(board0==0);assert len(leg)==n and a0 in leg
 pr=np.zeros(N);pr[[e['action'] for e in rep['cuts'][0]['edges']]]=[e['prior'] for e in rep['cuts'][0]['edges']]
 assert abs(pr.sum()-1)<2e-6 and np.all(pr[leg]>0)
 pp=np.zeros((B0,N));bonus=np.zeros((B0,N));nn=np.zeros(N,int);ww=np.zeros(N);ss=np.zeros(N);phase=collections.defaultdict(list)
 # Selection chronology grouped by native phase. All paths prepared before wave commit.
 for t,e in enumerate(es):phase[e['phase']].append(t)
 expected=[1,1,2]+[4]*((B0-4)//4);assert [len(x) for x in phase.values()]==expected
 contact=contactmean=collision=collisionmean=0.;pairs=0
 for ix in phase.values():
  t=ix[0];assert ix==list(range(t,t+len(ix))) and nn.sum()==t
  Q=np.divide(ww.astype(np.float32),np.maximum(nn,1).astype(np.float32));b=c*math.sqrt(t)*pr/(1+nn);s=Q+np.float32(c)*pr.astype(np.float32)*np.sqrt(np.float32(t))/(1+nn).astype(np.float32)
  for i in ix:
   e=es[i];law=e['root_selection']['law'];ac=np.array(law['actions']);p0=np.array(law['p']);s0=np.array(law['scores']);assert set(ac)==set(leg) and all(law['active']) and ac[law['picked']]==a[i] and law['source']==a0 and law['logit_h']==h and law['beta_p']==beta
   err('independent_wave_score',s[ac],s0,2e-5);err('probability',soft(beta*s0+h*(ac==a0)),p0);pp[i,ac]=p0;bonus[i]=b
  err('phase_frozen',pp[ix],np.broadcast_to(pp[t],(len(ix),N)))
  k=len(ix);m=k*(k-1)//2;ct=2*float(pp[t,E[:,0]]@pp[t,E[:,1]]);pairs+=m;contactmean+=m*ct;collisionmean+=m*float(pp[t]@pp[t])
  for i in ix:
   for j0 in ix:
    if j0<i:
     contact+=int(abs(xx[a[i]]-xx[a[j0]])+abs(yy[a[i]]-yy[a[j0]])==1)
     collision+=int(a[i]==a[j0])
  for i in ix:nn[a[i]]+=1;ww[a[i]]+=z[i];ss[a[i]]+=z[i]**2
 for cut in rep['cuts']:
  t=cut['local_k'];ee=sorted(es,key=lambda e:e['complete_seq'])[:t];nn0=np.bincount([e['actions'][0] for e in ee],minlength=N);ww0=np.bincount([e['actions'][0] for e in ee],weights=[e['root_value'] for e in ee],minlength=N);ss0=np.bincount([e['actions'][0] for e in ee],weights=[e['root_value']**2 for e in ee],minlength=N)
  for ed in cut['edges']:
   ac=ed['action'];assert ed['n']==nn0[ac] and ed['pending']==0;err('cut_w',ed['w'],ww0[ac]);err('cut_s2',ed['s2'],ss0[ac])
 high=[]
 for ep in eps:
  mask=bonus>=ep;hi=mask[np.arange(B0),a];cnt=int(hi.sum());pred=float((pp*mask).sum());bound=4*c*math.sqrt(B0)*pr.sum()/ep;assert cnt<=bound+1e-6
  # Per-action deterministic stronger bound, integer thresholds with width overshoot.
  rr=c*math.sqrt(B0)*pr/ep;exact_bound=int(np.sum(np.where(rr>=1,np.floor(rr)+3,0)));assert cnt<=exact_bound
  qmax=min(1.,math.exp(beta*(2+ep+2e-6)+abs(h))/n);assert np.max(np.where(mask,0.,pp))<=qmax+1e-10
  high.append(dict(epsilon=float(ep),actual_high=cnt,predictable_high=pred,bound=float(bound),integer_bound=exact_bound,regular_pmax_bound=qmax,regular_max_count=int(np.bincount(a[~hi],minlength=N).max()),mass_residual=cnt-pred))
 p0=pp[:,a0];I=(a==a0).astype(float);S0=float(np.sum(I-p0));J=float(np.sum(p0*(1-p0)))
 err('path_score',S0,v['score_p']);err('path_bracket',J,v['conditional_fisher_p'])
 # Actual finite log likelihood ratio for same-history source controls; compare independent direct normalization.
 lr=[]
 for target in [-.5,0.,.5]:
  dh=target-h;logR=float(np.sum(dh*I-np.log1p(np.expm1(dh)*p0)))
  # KL(P_h || P_target) conditional sum; note finite empirical path integral not true population KL.
  drift=float(np.sum(np.log1p(np.expm1(dh)*p0)-dh*p0));assert drift>=-1e-10
  assert drift<=float(np.sum(p0))*(math.expm1(dh)-dh)+1e-9
  p2=pp*np.exp(dh*(np.arange(N)==a0));p2/=p2.sum(1)[:,None];err('source_lr',logR,float(np.log(p2[np.arange(B0),a]/pp[np.arange(B0),a]).sum()),2e-8)
  lr.append(dict(target=target,logR=logR,conditional_KL_sum=drift,conditional_KL_bound=float(np.sum(p0))*(math.expm1(dh)-dh)))
 x=nn/B0;y=pp.mean(0);obs=[float(nn[a0]),float(np.mean(F[a,0])),float(np.mean(F[a,1])),float(np.mean(z)),float(np.mean(d)),float((nn>0).sum()/n),float(x.max()),float(H(x)/math.log(n)),float(n*(x@x)),float(contact/B0)]
 # Frozen-history source derivative of mean selection of source vs adaptive derivative of N_source.
 f0=np.array([np.mean(F[:,k]) for k in range(4)])
 meanF=pp@F;varF=pp@(F*F)-meanF*meanF
 delta=pp.max(1);span=np.array([np.ptp(e['root_selection']['law']['scores']) for e in es]);cap=2+c*np.sqrt(B0)*pr.max();assert np.max(span)<=cap+2e-6
 bound=np.minimum(1.,np.exp(beta*span+abs(h))/n);assert np.all(delta<=bound+1e-10)
 if beta==0:
  err('uniform_beta0',pp[:,leg],1/n);err('uniform_bracket',J,B0/n*(1-1/n))
 bi=[0.,10/3,math.log(n)].index(beta);core=int(j['position_id'][1:3]);m=[L,core,j['replicate'],B0,bi,h]
 M.append(m);X.append(x);A.append(y)
 rows.append(dict(L=L,n=n,core=core,rep=j['replicate'],budget=B0,beta_index=bi,beta=beta,h=h,source_action=a0,seed=sid,prior_max=float(pr.max()),mean_pmax=float(delta.mean()),max_pmax=float(delta.max()),mean_n_pmax=float(n*delta.mean()),mean_score_span=float(span.mean()),max_score_span=float(span.max()),contact=int(contact),contact_predictable=float(contactmean),collision=int(collision),collision_predictable=float(collisionmean),within_wave_pairs=pairs,high=high,score=S0,bracket=J,score2_minus_bracket=S0*S0-J,lr=lr,obs=obs,conditional_trace=float(np.mean(1-(pp*pp).sum(1))),conditional_mode_var=varF.mean(0).tolist(),source_expected=float(p0.sum()),source_count=int(nn[a0]),null_occ=occ(n,B0),null_collision=1+(n-1)/B0,null_trace=1-1/n,raw_path=str(p.relative_to(B))))
 receipt.append(dict(L=L,core=core,rep=j['replicate'],budget=B0,beta_index=bi,h=h,id=j['id'],path=str(p.relative_to(B)),sha256=rc['sha256'],bytes=rc['bytes'],seed=sid))
try:
 for name in ['base','source']:
  plan=load_plan(S/'plans'/f'L{L}_{name}.json');assert sha(S/'plans'/f'L{L}_{name}.json')==R['plans'][name]['sha256']
  jobs={j['id']:j for j in plan['jobs']};dd=S/'data'/f'L{L}'/name;report=read(dd/'report.json')
  assert not report['failures'] and report['unattempted']==0 and set(jobs)=={x['job_id'] for x in report['completed']}
  for rc in report['completed']:
   j=jobs[rc['job_id']];p=dd/rc['file'];assert read(dd/(j['id']+'.receipt.json'))==rc;validate_receipt(rc,p,j,plan['plan_hash'],R['backend_sha'])
   with gzip.open(p,'rt') as f:hd,row,end=map(json.loads,f)
   assert hd['job']==j and hd['backend_sha']==R['backend_sha'] and hd['evaluator_runtime']==R['model'] and end['backups']==j['spec']['budget'] and end['status']=='root_complete'
   one(j,row['trace'],rc,p)
   if len(rows)%32==0:print('AUDIT',L,len(rows),flush=True)
 rp.stdin.close();assert rp.wait(timeout=15)==0
finally:
 if rp.poll() is None:rp.kill();rp.wait()
assert len(rows)==160 and draws==sum(r['budget'] for r in rows) and len(U)==32
np.savez_compressed(S/f'OBS_L{L}_116.npz',meta=np.array(M),X=np.array(X),A=np.array(A),modes=F)
dump(S/f'AUDIT_L{L}_116.json',dict(status='PASS_SCOPED',L=L,paths=len(rows),backups=draws,candidate_samples=samples,independent_streams=len(U),array_sha=sha(S/f'OBS_L{L}_116.npz'),rows=rows,raw_receipts=receipt,checks=ERR,scope='Actual native paths, same budget-independent streams across beta/source; independent root chronology, Rust RNG, wave and cut, source likelihood and high-bonus theorem diagnostics.'))
print('AUDIT COMPLETE',L,len(rows),draws,samples,ERR,flush=True)
