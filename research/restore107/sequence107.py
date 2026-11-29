from common107 import *
import gzip
from collections import Counter
from itertools import product
R81=B/'mqft_restore81_20261127';R68=B/'mqft_restore68_20261126'
ARMS=['plus81','minus81','eraseplus81','eraseminus81','swap81','base81'];FAMS=['g0','g3','Rapfi']
HS=[32,64,96,128]
FIELDS=['depth3_fraction','unique_count','entropy','peak','n_dominant','legacy_robust_concentration','JS_previous','TV_previous','prior_dominant_mass','repeat_overlap']
def dist(a):
 c=Counter(a);return {k:v/len(a) for k,v in c.items()}
def compare(p,q):
 k=sorted(set(p)|set(q));x=np.array([p.get(v,0.) for v in k]);y=np.array([q.get(v,0.) for v in k]);m=(x+y)/2
 return float(H(m)-(H(x)+H(y))/2),float(.5*abs(x-y).sum())
def stats(seq):
 h=[dist(x) for x in seq];out=[];tops=[]
 for i,p in enumerate(h):
  q=h[i-1] if i else p;js,tv=compare(p,q);top=[k for k,v in p.items() if v>=.1];score=0.
  for k in top:
   hist=[v[k] for v in h[:i] if k in v]
   # Same legacy formula, explicit earlier snapshots (not original tree snapshot).
   if hist:score+=p[k]*len(hist)/i/(1+np.std(hist))
  m=sum(p.get(k,0.) for k in tops[-1]) if i else 0.;ov=sum(v for k,v in p.items() if k in q) if i else 0.
  out.append([sum(v for k,v in p.items() if k%226!=0),len(p),float(H(list(p.values()))),max(p.values()),len(top),float(score),js,tv,m,ov]);tops.append(top)
 return out
def one(r):
 f=B/r['path'];assert sha(f)==r['sha256'] and f.stat().st_size==r['bytes']
 with gzip.open(f,'rt') as z:d=json.load(z)
 j=d['input'];tr=d['trace'];g={0:0,3:1,None:2}[j.get('generation')];c=j['core'];rep=j['rep'];arm=ARMS.index(j['arm']);n=225 if g==2 else 81
 assert g==r['family'] and c==r['core'] and rep==r['rep'] and arm==r['arm']
 a=[];depth=[];marks=[]
 for t,e in enumerate(tr['events']):
  l=e['root_selection']['law'];path=e['actions'];assert len(path)>=1 and len(set(path))==len(path) and not set(path)&set(j['moves']) and all(0<=x<n for x in path)
  assert e['complete_seq']==l['t']==t and l['actions'][l['picked']]==path[0] and e['root_value']==(-1)**len(path)*e['leaf_value']
  v=[x+1 for x in path[:3]]+[0]*max(0,3-len(path));code=v[0]*226**2+v[1]*226+v[2];a.append(code);depth.append(len(path));marks.append(e['root_value'])
 assert len(a)==128
 return [g,c,rep,arm],a,depth,marks,stats([a[:h] for h in HS]),stats([a[h-32:h] for h in HS])
def winner(board,a,s,L=15):
 y,x=divmod(a,L)
 for dy,dx in [(0,1),(1,0),(1,1),(1,-1)]:
  v=1
  for sign in [-1,1]:
   i,j=y+sign*dy,x+sign*dx
   while 0<=i<L and 0<=j<L and board[i*L+j]==s:v+=1;i+=sign*dy;j+=sign*dx
  if v>=5:return s
 return 0
def game(r):
 f=R68/'data'/(r['id']+'.json.gz');assert f.stat().st_size==r['bytes'] and sha(f)==r['sha256']
 with gzip.open(f,'rt') as z:d=json.load(z)
 assert d['job']==r['job'] and d['status']==r['status'] and d['winner']==r['winner'];j=d['job'];a=d['moves'];assert a[:len(j['opening'])]==j['opening'];assert len(a)==r['plies'];assert len(set(a))==len(a)
 b=np.zeros(225,int);w=0
 for i,m in enumerate(a):
  assert 0<=m<225 and b[m]==0 and w==0
  s=1 if i%2==0 else -1;b[m]=s;w=winner(b,m,s)
 if r['status']=='complete':assert w==d['winner'] or (len(a)==225 and w==0)
 else:assert w==0 and d['winner'] is None
 nn=sum(x['engine']!='rapfi' for x in d['rows']);ne=sum(x['engine']=='rapfi' for x in d['rows']);assert nn==len(r['native']) and ne==r['external']
 for x,y in zip(d['rows'],a[len(j['opening']):]):assert x['action']==y
 assert nn+ne==len(a)-len(j['opening'])
 return dict(id=r['id'],match=j['match'],core=j['core'],color=j['color'],status=r['status'],winner=r['winner'],score=None if r['status']!='complete' else (1. if r['winner']==j['color'] else .5 if r['winner']==0 else 0.),native=nn,external=ne,plies=len(a),path=str(f.relative_to(B)),sha256=r['sha256'])
def main():
 t=time.monotonic();src={};err={};a=read(pin(81,'AUDIT81.json',src));p=pin(81,'PATHS81.npz',src);assert sha(p)==a['array_sha'];raw={r['path']:r['sha256'] for r in a['raw_receipts']};assert len(raw)==3456
 with cf.ProcessPoolExecutor(max_workers=8) as pool:rs=list(pool.map(one,a['raw_receipts'],chunksize=8))
 M=np.array([x[0] for x in rs]);A=np.array([x[1] for x in rs]);D=np.array([x[2] for x in rs]);Z=np.array([x[3] for x in rs]);C=np.array([x[4] for x in rs]);W=np.array([x[5] for x in rs]);assert A.shape==(3456,128) and np.array_equal(D>=3,A%226!=0)
 with np.load(p) as z:
  ix={tuple(m):i for i,m in enumerate(z['meta'])};i=[ix[tuple(m)] for m in M];assert np.array_equal(A//226**2-1,z['actions'][i]);ck(err,'R81_mark',Z,z['marks'][i])
 groups=[];held=[]
 for g,ar in product(range(3),range(6)):
  root=[];ho=[]
  for c in range(24):
   ii=(M[:,0]==g)&(M[:,1]==c)&(M[:,3]==ar);ix=np.flatnonzero(ii);ix=ix[np.argsort(M[ix,2])];assert len(ix)==8 and np.array_equal(M[ix,2],np.arange(8))
   root.append(np.stack([C[ix].mean(0),W[ix].mean(0)]))
   train=dist(A[ix[:4],:32].ravel().tolist());top=min(train,key=lambda k:(-train[k],k));r=[]
   for k in ix[4:]:
    p0=dist(A[k,:32]);q=dist(A[k,96:]);j1,t1=compare(p0,q);j2,t2=compare(train,q)
    top0=min(p0,key=lambda k:(-p0[k],k))
    r.append([train[top],q.get(top,0.),p0[top0],q.get(top0,0.),j1,t1,j2,t2,sum(v for k,v in q.items() if k in train),sum(v for k,v in q.items() if k in p0),float(top%226!=0),float(top0%226!=0)])
   ho.append(np.mean(r,0));held.append(dict(family=g,arm=ar,core=c,selected_code=int(top),train_peak=train[top],test_rows=np.asarray(r).tolist()))
  groups.append(dict(family=g,arm=ar,ci=ci(root).tolist(),heldout_ci=ci(ho).tolist()))
 g0=read(pin(68,'AUDIT68.json',src));c0=read(pin(68,'CAMPAIGN68.json',src));assert len(g0['rows'])==len(c0)==80
 for n,f in [(68,'PHYSICS_RESULTS.json'),(68,'DIAGNOSTICS68.json'),(103,'SUMMARY103.json'),(104,'SUMMARY104.json'),(106,'SUMMARY106.json'),(88,'BARRIER88.json'),(101,'SUMMARY101.json'),(96,'SUMMARY96.json')]:pin(n,f,src)
 with cf.ProcessPoolExecutor(max_workers=8) as pool:games=list(pool.map(game,g0['rows'],chunksize=2))
 assert len(games)==80 and sum(x['status']=='complete' for x in games)==78 and sum(x['native'] for x in games)==853 and sum(x['external'] for x in games)==471
 gm={x['id']:x for x in c0};assert all(gm[x['id']]['sha256']==x['sha256'] and gm[x['id']]['status']==x['status'] for x in games)
 raw.update({x['path']:x['sha256'] for x in games});gg=[]
 for ma in sorted(set(x['match'] for x in games)):
  r=[x for x in games if x['match']==ma];assert len(r)==16
  sc=[x['score'] for x in r if x['score'] is not None];gg.append(dict(match=ma,W=sc.count(1.),D=sc.count(.5),L=sc.count(0.),failed=16-len(sc),registered_score_bounds=[sum(sc)/16,(sum(sc)+16-len(sc))/16]))
 np.savez_compressed(S/'SEQUENCE107.npz',meta=M,code=A,depth=D,mark=Z,cumulative=C,disjoint=W)
 dump(S/'SEQUENCE107.json',dict(status='PASS_SCOPED',paths=len(M),draws=A.size,groups=groups,heldout=held,fields=FIELDS,heldout_fields=['train_peak','train_top_test_mass','same_path_early_peak','same_path_top_test_mass','same_JS','same_TV','independent_JS','independent_TV','independent_support_mass','same_support_mass','train_top_depth3','same_top_depth3'],depth_counts=[int((D==1).sum()),int((D==2).sum()),int((D>=3).sum())],games=games,game_groups=gg,raw_receipts=raw,source_hashes=src,checks=err,array_sha=sha(S/'SEQUENCE107.npz'),elapsed_s=time.monotonic()-t,scope='Native action path prefixes, not root temporal ngrams or quantum envariance. R68 complete game archived comparison, no new acquisition.'))
 print('SEQUENCE DONE',len(M),'depth',[(D==1).sum(),(D==2).sum(),(D>=3).sum()],gg,err,flush=True)
if __name__=='__main__':main()
