from pathlib import Path
import sys,copy,collections,json,gzip,hashlib,time,subprocess,csv,math
import numpy as np
S=Path(__file__).resolve().parent;B=S.parent;Q=B/'mqft_restore113_20261129'
sys.path.insert(0,str(Q))
import replay113 as R
import policies113 as P
reg=json.load(open(S/'REGISTRATION.json'));F=np.float32;beta=10/3
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for v in iter(lambda:f.read(4<<20),b''):h.update(v)
 return h.hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')
def infer(keys,g,cache):
 keys=sorted(set(keys)-cache.keys());n=len(keys)
 for j in range(0,n,2048):
  batch=keys[j:j+2048];temp=S/f'infer_{g}_{j}.json';dump(temp,[list(x) for x in batch]);w=R.REG['weights'][str(3*g)]
  result=json.loads(subprocess.check_output([str(Q/'mqft_pulse74'),'infer',str(B/w['path']),str(temp)],text=True))
  assert len(result)==len(batch);rows=[]
  for k,r in zip(batch,result):
   assert tuple(r['moves'])==k and r['side']==(-1)**len(k);pp=np.array(r['p'],np.float32);legal=set(range(81))-set(k)
   assert set(np.flatnonzero(pp>0))==legal
   rows.append([(a,float(pp[a])) for a in sorted(legal)]);cache[k]=dict(v=float(F(r['v'])),p=pp.tolist())
  for k,o in zip(batch,P.sortpol(rows,g)):cache[k]['order']=o
  temp.unlink()
 return n
def mark(cache,m,path):return R.value(cache,m,tuple(path),9)
def keys(m,ps):return {m+tuple(p) for p in ps if R.terminal(m+tuple(p),9) is None}
def ranks(T,a):
 ps=[p for p,_ in R.prepare(T,[int(a)]*4)]
 for p in ps:R.release(T,p)
 return ps
def commit(T,ps,cache,m):
 for p in ps:
  v=mark(cache,m,p)
  if R.terminal(m+p,9) is None and p not in T:T[p]=R.Node(cache[m+p])
  for j in range(1,len(p)):
   node=T[p[:j]];node.commit(node.ix[p[j]],v*(-1)**j)
 assert all(not v.vl.any() for v in T.values())
def prob(n,w,pr,t):
 n=np.asarray(n,F);w=np.asarray(w,F);pr=np.asarray(pr,F);q=np.divide(w,n,out=np.zeros_like(w),where=n>0)
 z=beta*(q+F(1.4)*pr*np.sqrt(F(t))/(F(1)+n)).astype(float);z=np.exp(z-z.max());return z/z.sum()
def tv(x,y):return float(.5*np.abs(x-y).sum())
def sample(p,u):return np.searchsorted(np.cumsum(p),u,side='right').clip(0,len(p)-1)
def matchprob(p,q):
 a=np.r_[0.,np.cumsum(p)];b=np.r_[0.,np.cumsum(q)];a[-1]=b[-1]=1.
 return float(np.maximum(0.,np.minimum(a[1:],b[1:])-np.maximum(a[:-1],b[:-1])).sum())
def groups(a,b):
 return np.unique(np.stack([(a//9)//b,(a%9)//b],1),axis=0,return_inverse=True)[1]
def proj(p,g):return np.bincount(g,weights=p,minlength=g.max()+1)
def initial(r,cache,checks):
 x=json.load(gzip.open(B/r['path'],'rt'));assert sha(B/r['path'])==r['sha256'];assert x['input']['seed']==r['seed']
 m=tuple(x['input']['moves']);T={():R.Node(cache[m])};rt=T[()];sn=[]
 for t in range(0,128,4):
  es=x['trace']['events'][t:t+4];z,p=R.law(rt);l=es[0]['root_selection']['law'];assert rt.a.tolist()==l['actions']
  d=float(np.max(abs(z-np.array(l['scores']))));e=float(np.max(abs(p-np.array(l['p']))));assert d<3e-6 and e<2e-12
  checks['native_score']=max(checks['native_score'],d);checks['native_probability']=max(checks['native_probability'],e)
  if t in (16,64):
   tree={k:copy.deepcopy(v) for k,v in T.items() if k};ps=[ranks(tree,a) for a in rt.a]
   sn.append(dict(id=f"g{r['family']}_c{r['core']}_r{r['rep']}_t{t}",family=r['family'],core=r['core'],t=t,m=m,a=rt.a.copy(),n=rt.n.copy(),w=rt.w.copy(),pr=rt.p.copy(),p=p,tree=tree,paths=ps))
  acts=[int(rt.a[sample(p,np.array([ev['root_selection']['law']['u']]))[0]]) for ev in es]
  assert acts==[ev['actions'][0] for ev in es]
  ps=[v for v,_ in R.prepare(T,acts)];assert [list(v) for v in ps]==[ev['actions'] for ev in es]
  for v in ps:rt.reserve(rt.ix[v[0]])
  for v,ev in zip(ps,es):
   val=mark(cache,m,v);assert val==ev['root_value']
   if R.terminal(m+v,9) is None and v not in T:T[v]=R.Node(cache[m+v])
   for j in range(len(v)):
    nd=T[v[:j]];nd.commit(nd.ix[v[j]],val*(-1)**j)
  for cut in [c for c in x['trace']['cuts'] if c['k']==t+4]:
   for k,v in [('n',rt.n),('w',rt.w),('s2',rt.s2),('prior',rt.p)]:
    d=float(np.max(abs(v-np.array(cut[k])[rt.a])));assert d==0;checks['cut_'+k]=max(checks['cut_'+k],d)
  assert all(not v.vl.any() for v in T.values())
 return sn
def init_model(z,name,marks):
 d=dict(n=z['n'].copy(),w=z['w'].copy(),r=marks.copy(),touch=np.zeros(len(marks),int),mark_sum=0.,mark_abs_error=0.,path_requests=0,rank_requests=0,refresh=0,first=-1,hazard_sum=0.)
 if name in ('exact','hybrid2'):d['T']=copy.deepcopy(z['tree'])
 return d
def csvwrite(name,rows):
 with open(S/name,'w',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');wr.writeheader();wr.writerows(rows)
def main():
 t0=time.monotonic();assert sha(S/'THEORY_REGISTERED120.md')==reg['contract_sha']
 for k,h in reg['source_hashes'].items():assert sha(B/k)==h,k
 rng=np.random.default_rng(reg['seed']);names=['exact','freeze','shift','hybrid2'];rows=[];checkpoint=[];checks=collections.defaultdict(float);receipts=[];nnew=0;wave_records=0;rank_refreshes=0;req=collections.Counter();phase_counts=[]
 for g in (0,1):
  cache=P.loadpol(g)
  with gzip.open(Q/f'COUNTERFACTUAL113_{g}.json.gz','rt') as f:
   for k,v in json.load(f):cache[tuple(k)]=v
  # R119 new frozen evaluator cache not used; independently regenerate any missing board.
  base=set(cache);zs=[]
  for r in reg['raw_receipts']:
   if r['family']==g:zs+=initial(r,cache,checks)
  todo=set()
  for z in zs:todo|=keys(z['m'],[v for rr in z['paths'] for v in rr])
  initialnew=infer(todo,g,cache);nnew+=initialnew
  particles=[]
  for z in zs:
   r=np.array([[mark(cache,z['m'],v) for v in rr] for rr in z['paths']]);z['r']=r
   z['g2']=groups(z['a'],2);z['g4']=groups(z['a'],4)
   for i in range(reg['particles']):
    particles.append(dict(z=z,i=i,models={name:init_model(z,name,r) for name in names},u=rng.random((reg['waves'],4))))
  def capture(h):
   todo=set();pending=[]
   for part in particles:
    if part['i']!=0:continue
    z=part['z'];ex=part['models']['exact'];ps=[ranks(ex['T'],a) for a in z['a']]
    todo|=keys(z['m'],[v for rr in ps for v in rr]);pending.append((part,ps))
   n=infer(todo,g,cache)
   for part,ps in pending:
    z=part['z'];ex=part['models']['exact'];rr=np.array([[mark(cache,z['m'],v) for v in r] for r in ps]);p=prob(ex['n'],ex['w'],z['pr'],z['t']+4*h)
    states={}
    for name,d in part['models'].items():
     r=rr if name=='exact' else d['r'];pp=prob(d['n'],d['w'],z['pr'],z['t']+4*h)
     states[name]=dict(p=pp.tolist(),n=d['n'].tolist(),w=d['w'].tolist(),r=r.tolist())
    checkpoint.append(dict(id=z['id'],family=g,core=z['core'],clock=z['t'],horizon=h,a=z['a'].tolist(),prior=z['pr'].tolist(),p0=z['p'].tolist(),models=states))
   return n
  nnew+=capture(0)
  for h in range(reg['waves']):
   todo=set();pending=[]
   for part in particles:
    z=part['z'];t=z['t']+4*h;u=part['u'][h];models=part['models'];p0=prob(models['exact']['n'],models['exact']['w'],z['pr'],t);a0=sample(p0,u)
    for name,d in models.items():
     p=prob(d['n'],d['w'],z['pr'],t);acts=sample(p,u);k=np.bincount(acts,minlength=len(p));touched=np.flatnonzero(k)
     if name!='exact' and d['first']<0:
      c=matchprob(p0,p);haz=max(0.,min(1.,1-c**4));d['hazard_sum']+=haz
      if not np.array_equal(acts,a0):d['first']=h+1
     selected=[];rf={}
     if name in ('exact','hybrid2'):
      if name=='hybrid2':
       for i in touched:
        if d['touch'][i]%2==1:
         rr=ranks(d['T'],int(z['a'][i]));rf[int(i)]=rr;todo|=keys(z['m'],rr);d['rank_requests']+=len(rr);d['refresh']+=1
      selected=[v for v,_ in R.prepare(d['T'],[int(z['a'][i]) for i in acts])]
      assert [p[0] for p in selected]==[int(z['a'][i]) for i in acts]
      todo|=keys(z['m'],selected);d['path_requests']+=len(selected)
     pending.append((part,name,k,acts,selected,rf))
   misses=infer(todo,g,cache);nnew+=misses
   for part,name,k,acts,selected,rf in pending:
    z=part['z'];d=part['models'][name];touched=np.flatnonzero(k);r=d['r'];ms=[]
    if name in ('exact','hybrid2'):
     true=np.array([mark(cache,z['m'],v) for v in selected])
     if name=='hybrid2':
      for i,rr in rf.items():
       r[i]=[mark(cache,z['m'],v) for v in rr]
       assert [v for v in selected if v[0]==z['a'][i]]==rr[:k[i]]
     commit(d['T'],selected,cache,z['m'])
    cnt=np.zeros(len(k),int)
    for j,i in enumerate(acts):
     v=true[j] if name=='exact' else r[i,cnt[i]]
     if name=='hybrid2':d['mark_abs_error']+=abs(v-true[j])
     d['w'][i]+=v;d['n'][i]+=1;d['mark_sum']+=v;cnt[i]+=1
    assert np.array_equal(cnt,k)
    if name in ('shift','hybrid2'):
     for i in touched:r[i]=r[i,np.minimum(np.arange(4)+k[i],3)]
    d['touch'][touched]+=1
    assert d['n'].sum()==z['t']+4*(h+1)
   # actual recursively generated distributions, not exact intermediate state injection
   for part in particles:
    z=part['z'];t=z['t']+4*(h+1);models=part['models'];ex=models['exact'];p0=prob(ex['n'],ex['w'],z['pr'],t)
    for name,d in models.items():
     p=prob(d['n'],d['w'],z['pr'],t);v=tv(p0,p);v2=tv(proj(p0,z['g2']),proj(p,z['g2']));v4=tv(proj(p0,z['g4']),proj(p,z['g4']))
     assert v2<=v+1e-12 and v4<=v+1e-12
     rows.append(dict(id=z['id'],family=g,core=z['core'],clock=z['t'],particle=part['i'],horizon=h+1,model=name,tv=v,block2_tv=v2,block4_tv=v4,visit_tv=tv(ex['n']/t,d['n']/t),mark_mean_gap=abs(ex['mark_sum']-d['mark_sum'])/(4*(h+1)),first_divergence=d['first'],hazard_sum=d['hazard_sum'],p=p.tolist(),n=d['n'].tolist(),w=d['w'].tolist(),path_requests=d['path_requests'],rank_requests=d['rank_requests'],refresh=d['refresh'],mark_abs_error=d['mark_abs_error']))
   if h+1 in (4,8,16):nnew+=capture(h+1)
   print('WAVE',g,h+1,'particles',len(particles),'new_eval',misses,'elapsed',round(time.monotonic()-t0,2),flush=True)
  with gzip.open(S/f'NEW_EVAL120_{g}.json.gz','wt',compresslevel=3) as f:json.dump([[list(k),cache[k]] for k in sorted(set(cache)-base)],f,separators=(',',':'))
  assert len(set(cache)-base)>=initialnew
  phase_counts.append(dict(family=g,initial_states=len(zs),particles=len(particles),new_evaluator_boards=len(set(cache)-base)))
  del particles,zs,cache
 assert len(rows)==16*32*16*4 and len(checkpoint)==64
 assert nnew==sum(r['new_evaluator_boards'] for r in phase_counts)
 with gzip.open(S/'TRAJECTORIES120.json.gz','wt',compresslevel=3) as f:json.dump(rows,f,separators=(',',':'))
 with gzip.open(S/'CHECKPOINTS120.json.gz','wt',compresslevel=3) as f:json.dump(checkpoint,f,separators=(',',':'))
 # per-state empirical mixture vs paired errors, divergence hazard compensation
 out=[]
 for id0 in sorted({x['id'] for x in rows}):
  base=[x for x in rows if x['id']==id0]
  for h in range(1,17):
   ex=[x for x in base if x['horizon']==h and x['model']=='exact'];assert len(ex)==32
   ep=np.mean([x['p'] for x in ex],axis=0)
   for name in names:
    rr=[x for x in base if x['horizon']==h and x['model']==name];assert len(rr)==32
    m=float(np.mean([x['tv'] for x in rr]));mx=max(x['tv'] for x in rr);marg=tv(ep,np.mean([x['p'] for x in rr],axis=0));assert marg<=m+1e-12
    out.append(dict(id=id0,family=rr[0]['family'],core=rr[0]['core'],clock=rr[0]['clock'],horizon=h,model=name,mean_tv=m,max_tv=mx,marginal_tv=marg,block2_tv=float(np.mean([x['block2_tv'] for x in rr])),block4_tv=float(np.mean([x['block4_tv'] for x in rr])),visit_tv=float(np.mean([x['visit_tv'] for x in rr])),mark_mean_gap=float(np.mean([x['mark_mean_gap'] for x in rr])),first_divergence_fraction=float(np.mean([x['first_divergence']>=0 for x in rr])),mean_hazard_sum=float(np.mean([x['hazard_sum'] for x in rr])),path_requests=sum(x['path_requests'] for x in rr),rank_requests=sum(x['rank_requests'] for x in rr),refresh=sum(x['refresh'] for x in rr),mark_abs_error=sum(x['mark_abs_error'] for x in rr)))
 csvwrite('STATE_RESULTS120.csv',out)
 groupsout=[]
 for g in (0,1):
  for t in (16,64):
   for h in (4,8,16):
    for name in names:
     rr=[x for x in out if (x['family'],x['clock'],x['horizon'],x['model'])==(g,t,h,name)];assert len(rr)==4
     fields=['mean_tv','marginal_tv','block2_tv','block4_tv','visit_tv','mark_mean_gap','first_divergence_fraction','mean_hazard_sum']
     groupsout.append(dict(family=g,clock=t,horizon=h,model=name,**{k:float(np.mean([x[k] for x in rr])) for k in fields},max_tv=max(x['max_tv'] for x in rr),gate=np.mean([x['mean_tv'] for x in rr])<=.01 and max(x['max_tv'] for x in rr)<=.05))
 overall=[]
 for h in (4,8,16):
  for name in names:
   rr=[x for x in out if x['horizon']==h and x['model']==name]
   overall.append(dict(horizon=h,model=name,mean_tv=float(np.mean([x['mean_tv'] for x in rr])),max_tv=max(x['max_tv'] for x in rr),marginal_tv=float(np.mean([x['marginal_tv'] for x in rr])),divergence=float(np.mean([x['first_divergence_fraction'] for x in rr])),mean_hazard=float(np.mean([x['mean_hazard_sum'] for x in rr])),block2_tv=float(np.mean([x['block2_tv'] for x in rr])),block4_tv=float(np.mean([x['block4_tv'] for x in rr])),gate=all(x['gate'] for x in groupsout if x['horizon']==h and x['model']==name),path_requests=sum(x['path_requests'] for x in rr),rank_requests=sum(x['rank_requests'] for x in rr),refresh=sum(x['refresh'] for x in rr)))
 dump(S/'SUMMARY120.json',dict(status='PASS_BOUNDED',historical_traces=8,initial_states=16,particles=512,model_paths=2048,waves_per_path=16,reference_waves=8192,model_wave_rows=len(rows),native_events_replayed=1024,new_native_searches=0,new_evaluator_boards=nnew,checkpoints=len(checkpoint),groups=groupsout,overall=overall,checks=dict(checks),family_counts=phase_counts,trajectory_sha=sha(S/'TRAJECTORIES120.json.gz'),checkpoint_sha=sha(S/'CHECKPOINTS120.json.gz'),seconds=time.monotonic()-t0))
 print('RESULT',json.dumps(overall,default=lambda x:x.item()),flush=True)
if __name__=='__main__':main()
