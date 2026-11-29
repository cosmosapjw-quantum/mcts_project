from common111 import *
from rawaudit111 import one
def main(role):
 t=time.monotonic();src={};R=B/'mqft_restore110_20261129';O=B/'mqft_restore86_20261127'
 if role=='old':
  rows=read(pin(86,'AUDIT86.json',src))['raw_receipts'];z=read(pin(90,'PATH90.json',src));assert len(rows)==7488 and {r['path']:r['sha256'] for r in rows}=={r['path']:r['sha256'] for r in z['raw_receipts']}
  pin(110,'HISTORY110_B128.npz',src);pin(110,'HISTORY110_AUDIT.json',src);pin(90,'PATH90.npz',src);pin(86,'WAVES86.npz',src)
 elif role=='external':
  rows=read(pin(110,'FRESH110_AUDIT.json',src))['raw_receipts'];assert len(rows)==1152
  for b in [64,128]:pin(110,f'FRESH110_B{b}.npz',src)
 else:
  rows=read(S/'FRESH_RECEIPTS111.json');assert role=='fresh' and len(rows)==768
  for tag,v in read(S/'REGISTRATION.json')['plans'].items():
   p=S/'plans'/f'{tag}.json';assert sha(p)==v['sha256'];js=read(p);rr=[r for r in rows if r['path'].split('/')[-2]==tag];assert len(js)==len(rr)==128
   import gzip
   for j,r in zip(js,rr):
    with gzip.open(B/r['path'],'rt') as f:q=json.load(f)
    assert q['input']==j
 out=[];err={}
 with cf.ProcessPoolExecutor(max_workers=8) as pool:
  for i,x in enumerate(pool.map(one,rows,chunksize=8)):
   out.append(x)
   for k,v in x[6].items():err[k]=max(err.get(k,0.),v)
   if (i+1)%768==0:print(role,i+1,flush=True)
 files={};groups=[]
 for g in range(3):
  for b in sorted({len(x[4]) for x in out}):
   xx=[x for x in out if x[0]['family']==g and len(x[4])==b]
   M=np.array([[x[0][k] for k in ['group','family','core','stage','rep']] for x in xx]);F,W,P,A,Z,Pr,So,De,U,Ps=map(np.stack,zip(*(x[1:6]+x[7:] for x in xx)))
   assert len(M)==len(set(map(tuple,M))) and np.all(De>=1) and np.all(abs(Z)<=1)
   if role!='fresh':
    p=R/(f'HISTORY110_B{b}.npz' if role=='old' else f'FRESH110_B{b}.npz')
    with np.load(p) as q:
     ix=q['meta'][:,1]==g;assert np.array_equal(M,q['meta'][ix]) and np.array_equal(A,q['actions'][ix]) and np.array_equal(Z,q['marks'][ix]) and np.array_equal(F,q['features'][ix]) and np.array_equal(P,q['prob'][ix])
   p=S/f'DATA111_{role}_{g}_{b}.npz'
   np.savez_compressed(p,meta=M,features=F,waves=W,sector_p=P,actions=A,marks=Z,prior=Pr,sources=So,depth=De,uniforms=U,picked_p=Ps)
   files[p.name]=sha(p);groups.append(dict(family=g,budget=b,paths=len(M),events=len(M)*b,max_depth=int(De.max())))
 dump(S/f'EXTRACT_{role}111.json',dict(status='PASS',groups=groups,raw_receipts=rows,source_hashes=src,files=files,checks=err,seconds=time.monotonic()-t));print('EXTRACT',role,groups,err,flush=True)
if __name__=='__main__':main(sys.argv[1])
