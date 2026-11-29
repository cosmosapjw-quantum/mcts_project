from common113 import *
import gzip,subprocess,struct
REG=read(S/'REGISTRATION.json')
def raw(r):
 p=B/r['path'];assert sha(p)==r['sha256'] and p.stat().st_size==r['bytes']
 with gzip.open(p,'rt') as f:q=json.load(f)
 j=q['input'];assert j['core']==r['core'] and j['seed']==r['seed'] and j['rep']==r['rep']
 return j,q['trace']
def f32(x):return float(np.float32(x))
def fbits(x):return struct.pack('>f',x).hex()
def sortpol(rows,g):
 inp=''.join(' '.join(str(a)+':'+fbits(p) for a,p in z)+'\n' for z in rows)
 exe='sort113_15' if g==2 else 'sort113'
 out=subprocess.check_output([str(S/exe)],input=inp,text=True).splitlines()
 assert len(out)==len(rows)
 return [list(map(int,x.split())) for x in out]
def rap_policy(scores):
 m=max(s for a,s in scores);z=[math.exp((s-m)/32.) for a,s in scores];t=sum(z);n=len(z)
 return [(int(a),f32((1-1e-6)*v/t+1e-6/n)) for (a,s),v in zip(scores,z)]
def infer9(keys,g,stem):
 if not keys:return {}
 w=REG['weights'][str(0 if g==0 else 3)];assert sha(B/w['path'])==w['sha256']
 out={};chunk=2048
 for j in range(0,len(keys),chunk):
  batch=keys[j:j+chunk];p=S/f'{stem}_{g}_{j//chunk}.json';dump(p,[list(k) for k in batch])
  result=json.loads(subprocess.check_output([str(S/'mqft_pulse74'),'infer',str(B/w['path']),str(p)],text=True))
  assert len(result)==len(batch)
  vals=[]
  for k,r in zip(batch,result):
   assert tuple(r['moves'])==k and r['side']==(-1)**len(k)
   pp=np.array(r['p'],np.float32);legal=set(range(81))-set(k);assert set(np.flatnonzero(pp>0))==legal
   pol=[(int(a),float(pp[a])) for a in sorted(legal)];vals.append(pol)
   out[k]=dict(v=f32(r['v']),p=pp.tolist())
  oo=sortpol(vals,g)
  for k,a in zip(batch,oo):out[k]['order']=a
  print('INFER',g,j+len(batch),len(keys),flush=True)
  # request arrays are reproducible from raw keys or counterfactual index; preserve in compressed cache instead.
  p.unlink()
 return out
def collect(r):
 j,t=raw(r);m=tuple(j['moves']);g=r['family'];q={}
 def add(k,v):
  if k in q:
   assert q[k]==v,(r['path'],k,'same-state evaluation mismatch')
  q[k]=v
 def pack(e):
  if g==2:
   assert e['clean']==e['delivered'] and not any(e['mask'])
   v=f32(e['side']*(e['wdl'][0]-e['wdl'][1])/sum(e['wdl']));assert v==f32(e['delivered'])
   return (v,tuple(map(tuple,e['scores'])))
  return (f32(e['value']),None)
 add(m,pack(t['evaluations'][0]))
 for e in t['events']:
  if not e['terminal']:
   k=m+tuple(e['actions']);v=t['evaluations'][e['eval_id']];assert v['state_hash']==e['leaf_hash']
   add(k,pack(v))
 return g,q
def main():
 t=time.monotonic();assert sha(S/'mqft_pulse74')==REG['pulse_binary_sha'] and sha(S/'sort113')==REG['sort_sha'] and sha(S/'sort113_15')==REG['sort15_sha']
 Q=[{} for _ in range(3)]
 with cf.ProcessPoolExecutor(max_workers=8) as pool:
  for g,q in pool.map(collect,REG['rows'],chunksize=8):
   for k,v in q.items():
    if k in Q[g]:assert Q[g][k]==v,(g,k,'cross history evaluation mismatch')
    Q[g][k]=v
 out=[];counts=[]
 for g,q in enumerate(Q):
  keys=sorted(q)
  if g!=2:
   m=infer9(keys,g,'fixtures')
   max_v=max(abs(m[k]['v']-q[k][0]) for k in keys);assert max_v==0,(g,max_v)
  else:
   rows=[rap_policy(q[k][1]) for k in keys];orders=sortpol(rows,g);m={}
   for k,p,order in zip(keys,rows,orders):
    a=np.zeros(225,np.float32)
    for i,x in p:a[i]=x
    assert set(np.flatnonzero(a>0))==set(range(225))-set(k)
    m[k]=dict(v=q[k][0],p=a.tolist(),order=order)
   max_v=0.
  p=S/f'POLICY113_{g}.json.gz'
  with gzip.open(p,'wt',compresslevel=3) as f:json.dump([[list(k),v] for k,v in m.items()],f,separators=(',',':'),allow_nan=False)
  counts.append(dict(family=g,unique_ordered_boards=len(keys),max_value_error=max_v,sha256=sha(p),bytes=p.stat().st_size))
 dump(S/'POLICY113.json',dict(status='PASS_SCOPED',counts=counts,registration_sha=sha(S/'REGISTRATION.json'),scope='Exact raw evaluator on observed 9x9 boards; 15x15 recorded complete score vectors and WDL, not fresh external inference.',seconds=time.monotonic()-t))
 print('POLICIES',counts,flush=True)
def loadpol(g):
 with gzip.open(S/f'POLICY113_{g}.json.gz','rt') as f:return {tuple(k):v for k,v in json.load(f)}
if __name__=='__main__':main()
