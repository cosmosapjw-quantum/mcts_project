import sys,json,hashlib,gzip,time,subprocess,copy,collections
from pathlib import Path
import numpy as np
S=Path(__file__).resolve().parent; B=S.parent; Q=B/'mqft_restore113_20261129'; sys.path.insert(0,str(Q))
import replay113 as R
import policies113 as P
reg=json.load(open(S/'REGISTRATION.json'))
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')
def infer(keys,g,cache):
 keys=sorted(set(keys)-cache.keys());count=len(keys)
 for j in range(0,len(keys),2048):
  batch=keys[j:j+2048];temp=S/f'infer_{g}_{j}.json';dump(temp,[list(x) for x in batch])
  w=R.REG['weights'][str(3*g)]
  result=json.loads(subprocess.check_output([str(Q/'mqft_pulse74'),'infer',str(B/w['path']),str(temp)],text=True))
  assert len(result)==len(batch);rows=[]
  for k,r in zip(batch,result):
   assert tuple(r['moves'])==k and r['side']==(-1)**len(k)
   pp=np.array(r['p'],np.float32);legal=set(range(81))-set(k);assert set(np.flatnonzero(pp>0))==legal
   rows.append([(a,float(pp[a])) for a in sorted(legal)])
   cache[k]=dict(v=float(np.float32(r['v'])),p=pp.tolist())
  orders=P.sortpol(rows,g)
  for k,o in zip(batch,orders):cache[k]['order']=o
  temp.unlink()
 return count
def mark(cache,m,path):
 return R.value(cache,m,tuple(path),9)
def newkeys(m,paths,cache):
 return {m+tuple(p) for p in paths if R.terminal(m+tuple(p),9) is None and m+tuple(p) not in cache}
def response_paths(T,a):
 ps=[p for p,_ in R.prepare(T,[int(a)]*4)]
 # R.prepare returns (path,details); release exactly those reservations.
 for p in ps:R.release(T,p)
 return ps
def commit_local(T,paths,cache,m):
 for p in paths:
  v=mark(cache,m,p)
  if R.terminal(m+p,9) is None and p not in T:T[p]=R.Node(cache[m+p])
  for j in range(1,len(p)):
   node=T[p[:j]];node.commit(node.ix[p[j]],v*(-1)**j)
def get_raw(r):
 p=B/r['path'];assert sha(p)==r['sha256']
 x=json.load(gzip.open(p,'rt'));assert x['input']['seed']==r['seed'];return x
def main():
 st=time.monotonic();assert sha(S/'THEORY_REGISTERED119.md')==reg['contract_sha']
 for f,h in reg['source_hashes'].items():assert sha(B/f)==h,f
 clocks={16,20,24,28,32,64,68,72,76,80}
 states=[];counters=[];checks=collections.defaultdict(float);newtotal=0;events=0
 for g in range(2):
  cache=P.loadpol(g)
  with gzip.open(Q/f'COUNTERFACTUAL113_{g}.json.gz','rt') as f:
   for k,v in json.load(f):cache[tuple(k)]=v
  initial=set(cache);requests=set();pending=[];counter=[]
  for r in [x for x in reg['raw_receipts'] if x['family']==g]:
   x=get_raw(r);j=x['input'];tr=x['trace'];m=tuple(j['moves']);T={():R.Node(cache[m])};rt=T[()]
   a=rt.a.copy();n=len(a);lastmark=np.zeros(n);lastcount=np.zeros(n,int);lasttime=np.full(n,-4,int);hcount=np.zeros(n,int)
   sid=f"g{g}_c{r['core']:02d}_r{r['rep']}"
   for t in range(0,84,4):
    es=tr['events'][t:t+4];score,p=R.law(rt);l=es[0]['root_selection']['law'];assert rt.a.tolist()==l['actions']
    d=float(np.max(abs(score-np.array(l['scores']))));e=float(np.max(abs(p-np.array(l['p']))))
    checks['score']=max(checks['score'],d);checks['prob']=max(checks['prob'],e);assert d<3e-6 and e<2e-12
    acts=[int(rt.a[np.searchsorted(np.cumsum(p),ev['root_selection']['law']['u'],side='right')]) for ev in es]
    assert acts==[ev['actions'][0] for ev in es]
    k=np.bincount([rt.ix[a0] for a0 in acts],minlength=n)
    if t in clocks:
     ps=[response_paths(T,a0) for a0 in a]
     requests|=newkeys(m,[p0 for row in ps for p0 in row],cache)
     z=dict(id=sid,split=r['split'],family=g,core=r['core'],rep=r['rep'],seed=r['seed'],clock=t,opening=list(m),a=a.tolist(),p=p.tolist(),N=rt.n.tolist(),W=rt.w.tolist(),prior=rt.p.tolist(),lastmark=lastmark.tolist(),lastcount=lastcount.tolist(),age=(t-lasttime).tolist(),hcount=hcount.tolist(),counts=k.tolist(),paths=ps)
     pending.append(z)
     if r['split']=='test' and t in (16,64):
      # Copy only the corresponding root branch; this omits the root intentionally.
      branches={int(a0):{p0:copy.deepcopy(node) for p0,node in T.items() if p0 and p0[0]==a0} for a0 in a}
      counter.append((z,branches))
    pp=[p0 for p0,_ in R.prepare(T,acts)];assert [list(p0) for p0 in pp]==[ev['actions'] for ev in es]
    for p0 in pp:rt.reserve(rt.ix[p0[0]])
    for p0,ev in zip(pp,es):
     v=mark(cache,m,p0);assert v==ev['root_value'];i=rt.ix[p0[0]];lastmark[i]=v
     if R.terminal(m+p0,9) is None and p0 not in T:T[p0]=R.Node(cache[m+p0])
     for k0 in range(len(p0)):
      node=T[p0[:k0]];node.commit(node.ix[p0[k0]],v*(-1)**k0)
    for i in np.flatnonzero(k):
     lastcount[i]=k[i];lasttime[i]=t;hcount[i]+=1
    assert all(not node.vl.any() for node in T.values())
    cuts=[x for x in tr['cuts'] if x['k']==t+4]
    for cut in cuts:
     for field,v in [('n',rt.n),('w',rt.w),('s2',rt.s2),('prior',rt.p)]:
      dd=float(np.max(abs(v-np.array(cut[field])[rt.a])));checks['cut_'+field]=max(checks['cut_'+field],dd);assert dd==0
    events+=4
  ct=infer(requests,g,cache);newtotal+=ct;print('BASE',g,len(pending),ct,flush=True)
  for z in pending:
   m=tuple(z['opening']);z['marks']=[[mark(cache,m,tuple(p)) for p in row] for row in z['paths']]
   z['depths']=[[len(p) for p in row] for row in z['paths']]
  # k=1..4 counterfactual first wave locally; batch all new second responses.
  requests=set();cfout=[]
  for z,branches in counter:
   m=tuple(z['opening']);zout=[]
   for i,a in enumerate(z['a']):
    variants=[z['paths'][i]]
    for k in range(1,5):
     T=copy.deepcopy(branches[a]);ps=[p0 for p0,_ in R.prepare(T,[a]*k)]
     assert ps==z['paths'][i][:k]
     commit_local(T,ps,cache,m)
     assert all(not node.vl.any() for node in T.values())
     rps=response_paths(T,a);requests|=newkeys(m,rps,cache);variants.append(rps)
    zout.append(variants)
   cfout.append(dict(id=z['id'],clock=z['clock'],family=g,paths=zout))
  ct=infer(requests,g,cache);newtotal+=ct;print('COUNTERFACTUAL',g,len(cfout),ct,flush=True)
  mapz={(z['id'],z['clock']):z for z in pending}
  for z in cfout:
   base=mapz[z['id'],z['clock']];m=tuple(base['opening']);z['marks']=[[[mark(cache,m,tuple(p)) for p in row] for row in kk] for kk in z['paths']]
   nxt=mapz[z['id'],z['clock']+4];k=base['counts']
   for i,kk in enumerate(k):
    assert z['paths'][i][kk]==nxt['paths'][i]
    assert z['marks'][i][kk]==nxt['marks'][i]
  # Store only newly computed evaluator records, not duplicate prior cache.
  with gzip.open(S/f'NEW_EVAL119_{g}.json.gz','wt',compresslevel=3) as f:json.dump([[list(k),cache[k]] for k in sorted(set(cache)-initial)],f,separators=(',',':'))
  assert len(set(cache)-initial)==sum(1 for _ in set(cache)-initial)
  states+=pending;counters+=cfout
  print('FAMILY',g,len(pending),len(cfout),'elapsed',time.monotonic()-st,flush=True)
 # Exact response locality and actual successor count/mark.
 sm={(z['id'],z['clock']):z for z in states};pairs=untouched=touched=changes=0;maxrank=0.;fullcf=0
 for z in states:
  y=sm.get((z['id'],z['clock']+4))
  if not y:continue
  pairs+=1;n=np.array(z['N']);k=np.array(z['counts']);m=np.array(z['marks']);w=np.array(z['W']);assert np.array_equal(n+k,y['N'])
  w1=w.copy()
  for i,kk in enumerate(k):
   for j in range(kk):w1[i]+=m[i,j]
   if kk==0:
    untouched+=1;assert z['paths'][i]==y['paths'][i] and z['marks'][i]==y['marks'][i]
   else:
    touched+=1;changes+=int(z['marks'][i]!=y['marks'][i]);maxrank=max(maxrank,float(np.max(abs(m[i]-np.array(y['marks'][i])))))
  assert np.array_equal(w1,np.array(y['W']))
 for z in counters:fullcf+=len(z['paths'])*5
 assert len(states)==480 and len(counters)==32 and pairs==384
 for n,x in [('STATES119.json.gz',states),('COUNTERFACTUAL119.json.gz',counters)]:
  with gzip.open(S/n,'wt',compresslevel=3) as f:json.dump(x,f,separators=(',',':'),allow_nan=False)
 dump(S/'ACQUISITION119.json',dict(status='PASS_SCOPED',histories=48,states=len(states),consecutive_pairs=pairs,native_events_replayed=events,untouched_branch_transitions=untouched,touched_branch_transitions=touched,touched_mark_changes=changes,max_rank_change=maxrank,counterfactual_states=len(counters),branch_count_cases=fullcf,new_evaluator_boards=newtotal,new_native_searches=0,checks=dict(checks),state_sha=sha(S/'STATES119.json.gz'),counter_sha=sha(S/'COUNTERFACTUAL119.json.gz'),seconds=time.monotonic()-st))
 print('ACQUIRED',read_result:=json.load(open(S/'ACQUISITION119.json')),flush=True)
if __name__=='__main__':main()
