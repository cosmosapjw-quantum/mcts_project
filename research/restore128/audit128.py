from common128 import *
from fractions import Fraction as Q
from itertools import product
from collections import defaultdict,Counter
def main():
 st=time.monotonic();err=defaultdict(float);cnt=Counter()
 def ck(k,a,b,tol=1e-10):
  e=float(np.max(abs(np.asarray(a,float)-np.asarray(b,float)),initial=0));err[k]=max(err[k],e);assert e<=tol,(k,e,tol)
 # exact 2-draw word law and two-factor attribution independently of softmax code.
 p=[Q(1,5),Q(3,10),Q(1,2)];q=[Q(1,2),Q(3,10),Q(1,5)];r=[Q(2),Q(3),Q(4)];s=[Q(3),Q(1),Q(2)]
 def fun(x,y):
  v=[Q(0)]*3;G=[Q(0)]*3;K=Q(0)
  for a,b in product(range(3),repeat=2):
   w=x.copy();w[a]*=y[a];prob=w[b]/sum(w)/3;v[b]+=prob
   for j in set([a,b]):G[j]+=prob
   K+=len(set([a,b]))*prob;cnt['exact_words']+=1
  assert sum(v)==1 and sum(G)==K
  return v+G+[K]
 a,b,c,d=[fun(x,y) for x,y in [(p,r),(q,r),(p,s),(q,s)]]
 assert a[:3]==[Q(323,1800),Q(373,1200),Q(367,720)] and d[:3]==[Q(5,9),Q(7,30),Q(19,90)]
 pi=[(b0-a0+d0-c0)/2 for a0,b0,c0,d0 in zip(a,b,c,d)];nu=[(c0-a0+d0-b0)/2 for a0,b0,c0,d0 in zip(a,b,c,d)]
 assert [x+y for x,y in zip(pi,nu)]==[x-y for x,y in zip(d,a)]
 assert pi[:3]==[Q(1741,6300),Q(3,5600),-Q(2791,10080)] and nu[:3]==[Q(419,4200),-Q(437,5600),-Q(73,3360)]
 # Independent draw pairs remove sampling bias in mean-field square.
 x=[Q(-1),Q(1)];y=[Q(0),Q(1)]
 ds=[v-u for u,v in product(x,y)]
 mean=sum(ds)/len(ds);cross=sum(u*v for u,v in product(ds,ds))/len(ds)**2
 assert cross==mean*mean==Q(1,4);cnt['split_product_words']=len(ds)**2
 ac=read(S/'ACQUISITION128.json');pr=read(S/'PREDICTION128.json');ev=read(S/'EVALUATION128.json');fr=read(S/'FIELD_RECEIPT128.json')
 assert all(sha(S/k)==h for k,h in {**pr['files'],**ev['files']}.items())
 F=np.load(S/'FIELD128.npz');pred=np.load(S/'PREDICT128.npz');x=F['marks'];p=F['prior']
 def board(m):
  a=np.zeros(169,int)
  for i,b in enumerate(m):
   assert a[b]==0;a[b]=1+i%2
   # independent run test via line segments ending at last move.
   y,z=divmod(b,13)
   for dy,dx in [(0,1),(1,0),(1,1),(1,-1)]:
    count=1
    for sg in [-1,1]:
     yy=y+sg*dy;xx=z+sg*dx
     while 0<=yy<13 and 0<=xx<13 and a[13*yy+xx]==a[b]:count+=1;yy+=sg*dy;xx+=sg*dx
    assert count<5
  return a
 for c0 in R['cores']:
  g=c0['g'];bb=board(c0['arms'][0])
  for arm in range(1,4):
   a=board(c0['arms'][arm])
   if arm==3:a=a[np.array([rot(i) for i in range(169)])];assert np.array_equal(a,bb)
   else:
    assert np.array_equal(a>0,bb>0) and np.bincount(a).tolist()==np.bincount(bb).tolist()
    assert set(np.flatnonzero(a!=bb))=={c0['anchor'],c0['near' if arm==1 else 'remote']}
   cnt['geometry_controls']+=1
  assert np.array_equal(board(c0['reorder']),bb)
 # full field readback independent from estimator, exact mean sign via math.fsum.
 for rr in fr['rows']:
  assert sha(S/rr['path'])==rr['sha256']
  with gzip.open(S/rr['path'],'rt') as f:
   for line in f:
    z=json.loads(line);j=z['job'];g,arm,act,k=[j[v] for v in ['g','arm','a','rep']];idx=np.flatnonzero(aligned(g,arm)==act)[0]
    if z['trace'] is None:m=float(0 if z['child']['winner'] is None else z['child']['winner'])
    else:
     e=next(e for e in z['trace']['replicas'][0]['evaluations'] if e['id']==0);m=-float(np.float32(math.fsum(v['value'] for v in e['samples'])/4))
    ck('field_readback',m,x[g,arm,idx,k],0);cnt['field_values']+=1
 # Independent scalar native-precision selector for all 32 arms, 2 betas, all actions, 2 marks.
 # Background all sites except chosen: native FP32 prior bonus, visited site bonus halved.
 def scalar(pr,marks,beta):
  n=len(pr);out=np.empty((n,n));base=np.float32(1.4)*pr.astype(np.float32)
  for a in range(n):
   v=np.zeros(n)
   for z in marks[a]:
    b=base.copy();b[a]=np.float32(z)+np.float32(base[a]/np.float32(2))
    ex=np.exp(beta*(b.astype(float)-float(b.max())));v+=ex/ex.sum()
   out[a]=v/len(marks[a])
  return out
 for g in range(8):
  for arm in range(4):
   for bi,beta in enumerate([10/3,math.log(159)]):
    c=scalar(p[g,arm],x[g,arm],beta);ck('scalar_selector',c,pred['P1'][g,arm,bi])
    ck('scalar_zero',scalar(p[g,arm],np.zeros((159,1)),beta),pred['Pzero'][g,arm,bi])
    u=c.mean(0);G=1/159+u-c.diagonal()/159;ck('marginal',np.r_[u,G,G.sum()],pred['obs'][g,arm,bi]);cnt['conditional_rows']+=159
    if arm:
     y=pred['attrib'][g,arm-1,bi];ck('hybrid_telescope',y[0]+y[1],pred['obs'][g,arm,bi]-pred['obs'][g,0,bi])
 # Independent full raw first two draws and endpoint sites for 32 selected paths.
 with (S/'NATIVE_ROWS128.csv').open() as f:rows=list(csv.DictReader(f))
 arr=np.load(S/'NATIVE_ARRAYS128.npz')
 for i,rc in enumerate(ac['native_receipts']):
  j=rc['job'];assert sha(S/rc['path'])==rc['sha256']
  row=rows[i];assert all(int(row[k])==j[k] for k in ['g','arm','beta_index','rep'])
  if j['g'] not in [0,7] or j['rep'] not in [0,1]:continue
  g,arm=j['g'],j['arm'];a=aligned(g,arm);loc={v:k for k,v in enumerate(a)};z=ungz(S/rc['path']);es=sorted(z['trace']['replicas'][0]['events'],key=lambda e:e['root_selection']['law']['t'])
  first=loc[es[0]['actions'][0]];second=loc[es[1]['actions'][0]];law=es[1]['root_selection']['law'];q0=np.zeros(159)
  for b,v in zip(law['actions'],law['p']):q0[loc[b]]=v
  ck('actual_second_law',q0,arr['p_actual'][i]);assert first==int(row['first']) and second==int(row['second'])
  ck('field_logloss',-math.log(pred['P1'][g,arm,j['beta_index']-1,first,second]),float(row['field_logloss']))
  Y=np.zeros(159);Y[[loc[e['actions'][0]] for e in es]]=1;ck('endpoint_site',Y,arr['Y'][i],0)
  ck('endpoint_readback',Y,1-(1-1/159)**80+arr['D'][i]+arr['M'][i],1e-9);cnt['raw_paths']+=1
 assert cnt['field_values']==10176 and cnt['conditional_rows']==10176 and cnt['raw_paths']==32
 out=dict(status='PASS_SCOPED_SAME_AGENT_AUDIT',counts=dict(cnt),checks=dict(err),exact_toy=dict(V00=[str(z) for z in a[:3]] if False else ['323/1800','373/1200','367/720'],V11=['5/9','7/30','19/90']),inputs={k:sha(S/k) for k in ['REGISTRATION.json','PREDICTION128.json','ACQUISITION128.json','EVALUATION128.json','FIELD128.npz','PREDICT128.npz','NATIVE_ARRAYS128.npz']},seconds=time.monotonic()-st,scope='Exact rational toy, split-product, independent geometry legality, all field readbacks and scalar selector, native raw subset; same agent.')
 dump(S/'AUDIT128.json',out);print('AUDIT',out,flush=True)
if __name__=='__main__':main()
