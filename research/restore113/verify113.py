from wave113 import *
import zipfile,subprocess
from fractions import Fraction
def scalar_replay(r,P,e):
 j,tr=raw(r);m=tuple(j['moves']);L=15 if r['family']==2 else 9
 # independent scalar dictionary state, no use of Node/descend/prepare from production.
 nodes={():P[m]['order']};N=Counter();W0=defaultdict(float);S2=defaultdict(float);total=0
 for h in range(0,len(tr['events']),4):
  es=tr['events'][h:h+4];pending=Counter();paths=[]
  for ev in es:
   path=(ev['actions'][0],)
   while path in nodes:
    scores=[]
    aa=nodes[path];n=sum(N[path+(a,)]+pending[path+(a,)] for a in aa);sq=F(np.sqrt(F(n)))
    for a in aa:
     u=path+(a,);l=pending[u];nn=N[u]+l;v=F(F(W0[u])-F(l))/F(nn) if nn else F(0)
     p=F(P[m+path]['p'][a]);s=F(v+F(F(F(1.4)*p)*sq)/F(F(1)+F(nn)));scores.append(float(s))
    ix=max(range(len(scores)),key=lambda i:(scores[i],-i));path=path+(aa[ix],);pending[path]+=1
   assert path==tuple(ev['actions'])
   z=value(P,m,path,L);assert z==ev['root_value'];paths.append((path,z));total+=1
  for path,z in paths:
   if terminal(m+path,L) is None and path not in nodes:nodes[path]=P[m+path]['order']
   for k in range(1,len(path)+1):
    u=path[:k];v=z*(-1)**(k-1);N[u]+=1;W0[u]+=v;S2[u]+=v*v
  if h+4 in [v['k'] for v in tr['cuts']]:
   c=next(v for v in tr['cuts'] if v['k']==h+4)
   for a in nodes[()]:
    ck(e,'scalar_cut_n',N[(a,)],c['n'][a]);ck(e,'scalar_cut_w',W0[(a,)],c['w'][a]);ck(e,'scalar_cut_s2',S2[(a,)],c['s2'][a])
 return total
def changed_probability(p,z):
 # coefficient of product truncated at first changed response rank minus one.
 q=np.zeros(5);q[0]=1
 for a,row in zip(p,z):
  k=next((i+1 for i,v in enumerate(row) if v!=row[0]),5)
  poly=np.array([a**j/factorial(j) if j<k else 0. for j in range(5)])
  q=np.convolve(q,poly)[:5]
 return min(1.,max(0.,1-24*q[4]))
def main():
 start=time.monotonic();e={};src=REG['source_hashes'].copy();R=B/'mqft_restore112_20261129';old=read(R/'ORIGINAL_SOURCE112.json')
 for n,f in [(112,'SOURCE_CONTRACT112.json'),(112,'ORIGINAL_SOURCE112.json'),(112,'CONVERGENCE112.json'),(112,'SUMMARY112.json'),(109,'RELEASE_PACKAGE109.json'),(86,'REGISTRATION.json'),(74,'PULSE_PATCH74.json')]:pin(n,f,src)
 # R112 source build contract and extra source files needed by the exact local replay.
 b74=B/'mqft_restore74_20261126';contract=read(R/'SOURCE_CONTRACT112.json');repo=B/'mqft_restore39_20261125/repo';parent=contract['build_parent'];patch=read(b74/'PULSE_PATCH74.json')['patches']
 for f in set(contract['files'])|{'mqft_train.rs','mcts/parallel.rs','mcts/backup.rs','mcts/node.rs','game.rs','games/gomoku.rs','games/gomoku15.rs'}:
  p=b74/'pulse_src/src'/f;blob=subprocess.check_output(['git','-C',str(repo),'show',parent+':backend/src/'+f]);h=sha(p)
  if f in patch:assert h==patch[f]['modified_sha'] and hashlib.sha256(blob).hexdigest()==patch[f]['original_sha']
  else:assert h==hashlib.sha256(blob).hexdigest()
  src[str(p.relative_to(B))]=h
 for x in REG['weights'].values():assert sha(B/x['path'])==x['sha256'];src[x['path']]=x['sha256']
 assert sha(S/'mqft_pulse74')==REG['pulse_binary_sha']
 for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(B/'mqft_restore69_20261126'/f)==sha(R/f)
 archives={'quantum.zip':Path.home()/'quantum.zip','omoknuni_quantum-main.zip':Path.home()/'Dropbox/omoknuni_quantum-main.zip','mcts_study.zip':Path.home()/'Dropbox/personal_projects/mcts_study.zip'}
 assert all(sha(p)==old['archives'][k] for k,p in archives.items())
 with zipfile.ZipFile(archives['omoknuni_quantum-main.zip']) as z:
  for r in old['items']:
   a=z.read(r['member']);assert hashlib.sha256(a).hexdigest()==r['member_sha'];l,u=r['source_lines'];ls=a.decode().splitlines();assert '\n'.join(f'{i+1}: {x}' for i,x in enumerate(ls[l-1:u],l-1))+'\n'==r['exact_source_span']
 with zipfile.ZipFile(archives['mcts_study.zip']) as z:
  for r in old['study']:
   a=z.read(r['member']);assert hashlib.sha256(a).hexdigest()==r['sha256'];ls=a.decode().splitlines();assert all(ls[x['line']-1]==x['text'] for x in r['matching_lines'])
 assert len(old['items'])==11 and len(old['study'])==9;dump(S/'ORIGINAL_SOURCE113.json',old)
 a=read(S/'REPLAY113.json');w=read(S/'WAVE113.json');lo=read(S/'LOCAL_STATE113.json');po=read(S/'POLICY113.json')
 assert a['passed']==a['rows']==1344 and not a['failures'] and a['counts']['events']==145920 and a['counts']['waves']==36480 and a['snapshots']==48
 assert sha(S/'WAVE113.npz')==w['array_sha'] and po['registration_sha']==sha(S/'REGISTRATION.json')
 e.update(a['checks']);e.update(w['checks'])
 rawmap={r['path']:r['sha256'] for r in REG['rows']};assert len(rawmap)==1344
 # independently verify actual root/depth/mark streams at all 48 law states; exact common-action coupling bound
 states=[];sc=0
 for g in range(3):
  P=loadpol(g);rs=[r for r in REG['rows'] if r['role']=='fresh' and r['family']==g and r['budget']==128 and r['rep']==0];assert len(rs)==12
  for r in rs:sc+=scalar_replay(r,P,e)
  if g<2:
   with gzip.open(S/f'COUNTERFACTUAL113_{g}.json.gz','rt') as f:C={tuple(k):v for k,v in json.load(f)}
   assert not set(C)&set(P);P.update(C)
   for r in [x for x in w['states'] if x['family']==g]:
    row=next(x for x in REG['rows'] if x['path']==r['raw_path']);j,tr=raw(row);m=tuple(j['moves']);resp={x['action']:x for x in r['branch_response_records']};cnt=Counter()
    for ev in tr['events'][r['clock']:r['clock']+4]:
     ac=ev['actions'][0];rank=cnt[ac];cnt[ac]+=1;v=resp[ac];assert v['paths'][rank]==ev['actions'] and v['marks'][rank]==ev['root_value']
    p=np.array([x['p'] for x in r['branch_response_records']]);z=np.array([x['marks'] for x in r['branch_response_records']]);b=changed_probability(p,projected(z));bb=changed_probability(p,z)
    assert r['projected_joint_TV']<=b+1e-12 and b<=bb+1e-12 and bb<=r['varying_repeat_union_bound']+1e-12
    states.append(dict(family=g,core=r['core'],clock=r['clock'],TV=r['projected_joint_TV'],quantized_coupling_bound=b,continuous_changed_event=bb,union_bound=r['varying_repeat_union_bound'],exact_mean=r['continuous']['mean'],iid_mean=r['iid_first']['mean'],exact_var=r['continuous']['var'],iid_var=r['iid_first']['var'],count_mark_cov=r['continuous']['count_mark_cov'],iid_count_mark_cov=r['iid_first']['count_mark_cov'],average_pair_cov=r['continuous']['average_pair_cov']))
  print('SCALAR family',g,flush=True)
 assert sc==4608 and len(states)==48
 dump(S/'COUPLING113.json',dict(states=states,scope='Post-replay derived extension; same multinomial root draws coupling exact projected mark vs first response. P(any branch reaches first differing mark occurrence) computed by truncated coefficient; TV <= this <= union bound. No model tuning.'))
 # Independent Fraction control with same rational example as Wolfram.
 p=Fraction(1,3);a0=[0,1,0,1,0];b0=[0,Fraction(1,2),1,Fraction(1,2),0];ps=[Fraction(comb(4,k))*p**k*(1-p)**(4-k) for k in range(5)];rr=[a0[k]+b0[4-k] for k in range(5)];mu=sum(x*y for x,y in zip(ps,rr));va=sum(x*(y-mu)**2 for x,y in zip(ps,rr));cv=sum(x*k*y for k,(x,y) in enumerate(zip(ps,rr)))-4*p*mu
 assert (mu,va,cv)==(Fraction(28,27),Fraction(242,729),Fraction(20,81))
 dump(S/'CONTROLS113.json',dict(probabilities=list(map(str,ps)),marks=list(map(str,rr)),mean=str(mu),var=str(va),count_mark_cov=str(cv),Wolfram='same exact fractions and coefficient norm 1'))
 rows=[]
 for g in range(3):
  for r in read(S/f'REPLAY113_{g}.json')['rows']:rows.append(r)
 totals=[]
 for g in range(3):
  c=Counter()
  for r in rows:
   if r['family']==g:c.update(r['counts'])
  totals.append(dict(family=g,**dict(c)))
 stats=[]
 for g in range(2):
  for h in [16,64]:
   z=[x for x in states if (x['family'],x['clock'])==(g,h)]
   stats.append(dict(family=g,clock=h,states=len(z),mean_TV=float(np.mean([x['TV'] for x in z])),max_TV=max(x['TV'] for x in z),mean_bound=float(np.mean([x['quantized_coupling_bound'] for x in z])),mean_exact_var=float(np.mean([x['exact_var'] for x in z])),mean_iid_var=float(np.mean([x['iid_var'] for x in z])),mean_average_pair_cov=float(np.mean([x['average_pair_cov'] for x in z])),mean_exact_mark=float(np.mean([x['exact_mean'] for x in z])),mean_iid_mark=float(np.mean([x['iid_mean'] for x in z]))))
 counts=dict(replayed_paths=1344,replayed_events=145920,waves=36480,permutation_checks=72960,scalar_replay_events=sc,policies=sum(x['unique_ordered_boards'] for x in po['counts']),counterfactual_boards=sum(x['new_ordered_leaf_boards'] for x in w['new_evaluator_boards']),wave_states=48,direct_multisets=sum(x['multisets'] for x in w['independent_multiset_controls']),new_native_paths=0)
 summary=dict(status='PASS_SCOPED',counts=counts,replay_by_family=totals,wave_stats=stats,max_TV=max(states,key=lambda x:x['TV']),max_abs_mark_mean_difference=max(states,key=lambda x:abs(x['exact_mean']-x['iid_mean'])),local_state=lo['rows'],scope='Exact conditional replay and local history representation, exact one-wave 9x9 law; not autonomous reduced closure or physical time. No new native data.')
 dump(S/'SUMMARY113.json',summary);dump(S/'INDEPENDENT113.json',dict(status='PASS_SCOPED',counts=counts,checks=e,raw_receipts=rawmap,source_hashes=src,software=dict(python=sys.version,numpy=np.__version__,platform=platform.platform(),rustc=REG['rustc']),independence='Independent scalar replay on 36 R112 B128 traces; all 48 observed response checks; pair multinomial and direct multiset enumeration, exact Fraction/Wolfram; same agent.',seconds=time.monotonic()-start))
 print('VERIFY',counts,e,flush=True);print('GROUPS',stats,flush=True);print('MAX',summary['max_TV'],flush=True)
if __name__=='__main__':main()
