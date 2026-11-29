from common108 import *
import sys,re,subprocess
from itertools import product
R=B/'mqft_restore60_20261126';C=B/'MQFT_EXECUTION_CLEANUP_20261129'
sys.path.insert(0,str(C))
from archive_access import current_snapshot,archive_catalog,entry_zip,open_slice,digest_stream
G=np.arange(81).reshape(9,9);PER=np.array([np.rot90(g,k).ravel() for g in (G,np.fliplr(G)) for k in range(4)])
def orbit(x):return min(x.reshape(2,81)[:,p].tobytes() for p in PER)
def boardwin(b,a):
 y,x=divmod(a,9);s=b[a]
 for dy,dx in [(1,0),(0,1),(1,1),(1,-1)]:
  n=1
  for sign in [-1,1]:
   i,j=y+sign*dy,x+sign*dx
   while 0<=i<9 and 0<=j<9 and b[9*i+j]==s:n+=1;i+=sign*dy;j+=sign*dx
  if n>=5:return True
 return False
def one(a):
 tag,j,v=a;p=R/'data'/tag/(j['id']+'.json')
 assert p.stat().st_size==v['bytes'] and sha(p)==v['sha256'];q=read(p);assert q['job']==j and q['schema']=='mqft.train9.v1' and q['terminal'] and q['moves'][:4]==j['opening'] and len(q['rows'])+4==len(q['moves'])
 b=np.zeros(81,np.int8);W=0;X=[];P=[];Z=[];nf=0;H0=[];errors={};root=[]
 for t,a0 in enumerate(q['moves']):
  assert 0<=a0<81 and b[a0]==0 and W==0
  s=1 if t%2==0 else -1;player=1 if s==1 else 2
  if t>=4:
   r=q['rows'][t-4];assert r['ply']==t and r['side']==s and r['model']==(int(s==-1)^int(j['swap'])) and r['action']==a0 and np.array_equal(r['board'],b)
   ns=np.array(r['counts']);prior=np.array(r['prior']);assert ns.sum()==j['budget'] and not ns[b>0].any() and not prior[b>0].any() and abs(prior.sum()-1)<2e-6
   ev=r['events'];assert len(ev)==j['budget'];aa=np.array([e['actions'][0] for e in ev]);z=np.array([e['root_value'] for e in ev])
   assert (b[aa]==0).all() and all(e['complete_seq']==i and e['root_value']==(-1)**len(e['actions'])*e['leaf_value'] for i,e in enumerate(ev))
   ck(errors,'root_counts',np.bincount(aa,minlength=81),ns);ck(errors,'root_sum',np.bincount(aa,weights=z,minlength=81),r['w'],1e-8);ck(errors,'root_second_sum',np.bincount(aa,weights=z*z,minlength=81),r['s2'],1e-8)
   rec=r['evaluations'];nf+=len(rec);assert rec[0]['side']==s and rec[0]['state_hash']==r['state_hash']
   assert r['sampled']==(j['training'] and t-4<12) and ns[a0]>0
   if not r['sampled']:assert a0==ns.argmax()
   pi=ns.astype(np.float32)/j['budget'];X.append(np.stack([b==player,b==3-player]).reshape(2,9,9).astype(np.float32));P.append(pi);Z.append(q['winner']*s);H0.append(float(H(pi)));root.append(r['state_hash'])
  b[a0]=player
  if boardwin(b,a0):W=s
 assert W==q['winner'] and (W!=0 or len(q['moves'])==81);assert (len(X),len(X)*j['budget'],nf)==(v['searched'],v['backups'],v['evaluator_calls']) and root==v['roots']
 ck(errors,'game_entropy',np.mean(H0),v['entropy'],2e-6);assert q['elapsed_sec']==v['elapsed_sec'] and W==v['winner']
 return dict(tag=tag,id=j['id'],opening=j['opening'],seed=j['seed'],swap=j['swap'],budget=j['budget'],winner=W,score=float(W==(-1 if j['swap'] else 1)) if W else .5,plies=len(q['moves']),searched=len(X),backups=len(X)*j['budget'],evaluator_calls=nf,entropy=float(np.mean(H0)),elapsed_sec=q['elapsed_sec'],bytes=v['bytes'],path=str(p.relative_to(B)),sha256=v['sha256']),np.stack(X),np.stack(P),np.array(Z,np.float32),errors
def wall(tag):
 p=R/'logs'/f'{tag}-time.log';s=p.read_text();a=re.search(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): ([0-9:.]+)',s).group(1)
 assert 'Exit status: 0' in s
 return sum(float(x)*60**k for k,x in enumerate(reversed(a.split(':'))))
def main():
 t=time.monotonic();src={};err={};raw={}
 m=read(R/'RUN_MANIFEST60.json'); reg=read(R/'REGISTRATION.json');scale=read(R/'SCALE_REGISTRATION.json')
 root=current_snapshot();cat=archive_catalog(root,read(B/'mqft_restore107_20261129'/'BACKUP_RECEIPT.json')['manifest_sha256']);outer,oh=cat['MQFT_RESTORE62_COMPLETE_20261126.zip'];assert sha(outer)==oh
 chain=['prior_archive/MQFT_RESTORE61_COMPLETE_20261126.zip','prior_archive/MQFT_RESTORE60_COMPLETE_20261126.zip'];o,n=entry_zip(outer,chain)
 with open_slice(outer,o,n) as z:
  backup=read(R/'BACKUP_RECEIPT.json');assert n==backup['bytes_each']
  with open_slice(outer,*entry_zip(outer,chain[:1])) as z1:
   with z1.open(chain[-1]) as f:assert digest_stream(f)==(backup['sha256'],n)
  am=__import__('json').loads(z.read('MANIFEST.json'))['entries']
  def localpin(p):
   k=str(p.relative_to(B));h=sha(p);assert k in am and am[k]['sha256']==h and am[k]['bytes']==p.stat().st_size,(k,'archive identity')
   src[k]=h;return p
  for f,h in m['files'].items():assert sha(localpin(R/f))==h
  localpin(R/'RUN_MANIFEST60.json')
  for f,h in m['plan_hashes'].items():assert sha(localpin(R/'plans'/f))==h
  for i in range(4):
   for ext,key in [('pt','checkpoint_sha'),('bin','weights_sha')]:assert sha(localpin(R/'checkpoints'/f'g{i}.{ext}'))==m['checkpoint_lineage'][i][key]
   localpin(R/f'INFERENCE{i}.json')
  for i in [1,2,3]:
   for f in [f'TRAINING{i}.json',f'TRAIN_DATA{i}.npz']:localpin(R/f)
  tags=list(reg['plans'])+list(scale['plans']);tags=[s.removesuffix('.json') for s in tags];assert len(tags)==13
  args=[]
  for tag in tags:
   jobs=read(R/'plans'/f'{tag}.json');v=read(localpin(R/f'{tag.upper()}_VERIFIED.json'));localpin(R/'logs'/f'{tag}-time.log')
   assert len(jobs)==v['n']==len(v['games']) and v['plan_sha']==sha(R/'plans'/f'{tag}.json')
   for j,a in zip(jobs,v['games']):
    k=str((R/'data'/tag/(j['id']+'.json')).relative_to(B));assert a['id']==j['id'] and am[k]['sha256']==a['sha256'] and am[k]['bytes']==a['bytes'];args.append((tag,j,a));raw[k]=a['sha256']
   if not tag.startswith('self'):localpin(R/(f'{tag.upper()}.json' if tag.startswith('arena') else f'{tag.upper()}_ARENA.json'))
 assert len(args)==len(raw)==1592
 # pinned historical checkpoint root; the R23 checkpoint is byte-identical to archived g0.
 corr=read(R/'REGISTRATION_CORRECTION.json');p=B/corr['actual'];assert sha(p)==reg['initial_checkpoint_sha']==sha(R/'checkpoints/g0.pt');src[str(p.relative_to(B))]=sha(p)
 r23=p.parent/'board_2301_60.pt';assert sha(r23)==m['checkpoint_lineage'][0]['parent_sha'];src[str(r23.relative_to(B))]=sha(r23)
 p23=p.parent.parent/'registration.json';assert sha(p23)==reg['initial_training_registration_sha'];src[str(p23.relative_to(B))]=sha(p23)
 for k in ('REGISTRATION_CORRECTION.json','OPTIMIZER_REPLAY60.json'):assert sha(R/k)==m['files'][k]
 gs={k:[] for k in tags};tr={}
 with cf.ProcessPoolExecutor(max_workers=8) as pool:
  for r,X,P,Z,e in pool.map(one,args,chunksize=3):
   gs[r['tag']].append(r)
   if r['tag'].startswith('self'):tr[r['id']]=(X,P,Z)
   for k,v in e.items():err[k]=max(err.get(k,0.),v)
 assert set(raw)=={r['path'] for v in gs.values() for r in v}
 total={k:sum(r[k] for rs in gs.values() for r in rs) for k in ['backups','searched','evaluator_calls','bytes']};total['games']=sum(map(len,gs.values()));assert total==m['total']
 allorbs=set();trainorbs=[]
 for i in [1,2,3]:
  rs=[r for r in gs[f'self{i}'] if '_train_' in r['id']];v=[orbit(x) for r in rs for x in tr[r['id']][0]];trainorbs.append(set(v));allorbs.update(v)
 data=[];cuts=[];losses=[]
 for i in [1,2,3]:
  rs=gs[f'self{i}'];q=read(R/f'TRAINING{i}.json');arrays={}
  for ty,pre in [('train',''),('val','val_')]:
   rows=[r for r in rs if '_'+ty+'_' in r['id']];x=[];p=[];z=[];g=[];excluded=0
   for k,r in enumerate(rows):
    for a,b0,c in zip(*tr[r['id']]):
     if ty=='val' and orbit(a) in trainorbs[i-1]:excluded+=1;continue
     x.append(a);p.append(b0);z.append(c);g.append(k)
   arrays.update({pre+'x':np.stack(x),pre+'pi':np.stack(p),pre+'z':np.array(z),pre+'game':np.array(g)})
   if ty=='val':assert excluded==q['val_excluded']
  with np.load(R/f'TRAIN_DATA{i}.npz') as z:
   for k,a in arrays.items():assert np.array_equal(a,z[k]),(i,k)
  safe=np.array([orbit(x) not in allorbs for x in arrays['val_x']]);assert len(safe)==q['val_positions']
  data.append(dict(generation=i,train_positions=len(arrays['x']),val_positions=len(safe),union_heldout=int(safe.sum()),union_heldout_games=len(set(arrays['val_game'][safe])),prior_training_overlap_unknown='R23',train_orbits=len(trainorbs[i-1]),val_excluded=q['val_excluded']))
  for c in q['cuts']:cuts.append(dict(generation=i,dataset=f'self{i}',step=c['step'],iteration=[0,300,600][i-1]+c['step'],train=c['train'],validation=c['validation']))
  for l in q['losses']:
   ck(err,'logged_total_loss',l['total_loss'],l['policy_loss']+l['value_loss'],1e-6);losses.append(dict(generation=i,iteration=[0,300,600][i-1]+l['step'],**l))
  np.savez_compressed(S/f'VAL{i}_108.npz',x=arrays['val_x'],pi=arrays['val_pi'],z=arrays['val_z'],game=arrays['val_game'],safe=safe)
 assert len(losses)==1400 and len(cuts)==15 and [r['iteration'] for r in losses]==list(range(1,1401))
 arena=[];stats=[];series=collections.defaultdict(list)
 for tag in tags:
  rs=gs[tag];sec=wall(tag);row=dict(tag=tag,games=len(rs),wall_seconds=sec,mean_game_elapsed=float(np.mean([r['elapsed_sec'] for r in rs])),games_per_second=len(rs)/sec,mean_plies=float(np.mean([r['plies'] for r in rs])),mean_visit_entropy=float(np.mean([r['entropy'] for r in rs])),backups=sum(r['backups'] for r in rs),evaluator_calls=sum(r['evaluator_calls'] for r in rs))
  stats.append(row)
  if tag.startswith('self'):continue
  a=read(R/(f'{tag.upper()}.json' if tag.startswith('arena') else f'{tag.upper()}_ARENA.json'));pair=[]
  for j in range(0,len(rs),2):
   x,y=rs[j:j+2];assert x['opening']==y['opening'] and x['seed']==y['seed'] and not x['swap'] and y['swap']
   pair.append((x['score']+y['score'])/2)
  ck(err,'arena_pair_score',pair,a['pair_scores']);ck(err,'arena_score',np.mean(pair),a['score']);assert a['W']==sum(r['score']==1 for r in rs)
  arena.append(dict(tag=tag,budget=rs[0]['budget'],W=a['W'],D=a['D'],L=a['L'],n=len(rs),score=a['score'],pair_scores=pair,bootstrap_95=a['paired_bootstrap_95'],cost=row))
 for l in losses:
  for k in ['policy_loss','value_loss','total_loss','learning_rate']:series[k].append([l['iteration'],l[k]])
 for c in cuts:
  for k in ('train','validation'):
   for j,v in c[k].items():series[f'custom_{k}_{j}'].append([c['iteration'],v])
 for i,r in enumerate(data,1):
  tag=f'a{i}{i-1}b128';a=next(a for a in arena if a['tag']==tag);x=next(a for a in stats if a['tag']==f'self{i}');t0=[300,600,1400][i-1]
  for k,v in [('win_rate',a['score']),('policy_entropy',x['mean_visit_entropy']),('avg_game_length',x['mean_plies']),('games_per_second',x['games_per_second']),('custom_train_positions',r['train_positions']),('custom_validation_positions',r['val_positions'])]:series[k].append([t0,v])
 old=read(R/'TRAINING_METRICS_ORIGINAL_FORMAT60.json');assert set(series)==set(old)
 for k,v in series.items():ck(err,'original_export',v,old[k],2e-6)
 dump(S/'TRAINING_METRICS_ORIGINAL_FORMAT108.json',dict(series))
 dump(S/'TRAINING108.json',dict(status='PASS_SCOPED',total=total,raw_receipts=raw,source_hashes=src,checks=err,archive=dict(outer=outer.name,sha256=oh,chain=chain,R60_sha=backup['sha256']),lineage=m['checkpoint_lineage'],data=data,losses=losses,cuts=cuts,arena=arena,stats=stats,unavailable=['elo_rating','elo_change','gpu_memory_mb','per_update_timestamp','physical_thermodynamic_targets','original_19_plane_ResNet'],elapsed_s=time.monotonic()-t,scope='Actual preserved R60 run; no new optimizer steps, search or games. Cumulative steps labels repeat at dataset boundaries.'))
 print('AUDIT DONE',total,data,err,flush=True)
if __name__=='__main__':main()
