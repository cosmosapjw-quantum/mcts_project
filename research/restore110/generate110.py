from common110 import *
from arena68 import Native,verify,P
import gzip,subprocess,os,time,shutil
R=read(S/'REGISTRATION.json')
def save(j,tr):
 p=S/'data'/j['tag']/(j['id']+'.json.gz');assert not p.exists()
 q=p.with_suffix('.part')
 with gzip.open(q,'wt',compresslevel=1) as f:__import__('json').dump(dict(input=j,trace=tr),f,separators=(',',':'),allow_nan=False)
 q.replace(p)
 return dict(group=5 if not j['tag'].startswith('compat') else 6,family=j['family'],core=j['core'],stage=110,rep=j['rep'],seed=j['seed'],budget=j['budget'],path=str(p.relative_to(B)),sha256=sha(p),bytes=p.stat().st_size)
def rapbatch(js):
 out=[];n=Native(S/'logs'/(js[0]['id']+'.stderr.log'))
 try:
  for j in js:
   tr=n.query(j['moves'],j['seed'],'clean',j['budget'])
   out.append(save(j,tr))
 finally:n.close()
 return out
def acquire(tag,jobs):
 t=time.monotonic();dest=S/'data'/tag;dest.mkdir()
 g=jobs[0]['family'];assert all(j['family']==g and j['tag']==tag for j in jobs)
 if g==2:
  out=[]
  with cf.ProcessPoolExecutor(max_workers=8) as pool:
   for q in pool.map(rapbatch,[jobs[i:i+8] for i in range(0,len(jobs),8)]):out.extend(q)
 else:
  gen=jobs[0]['generation'];p=S/'plans'/(tag+'_control.json')
  jj=[dict(id=j['id'],moves=j['moves'],source=j['sources'][0],seed=j['seed'],budget=j['budget'],width=4,beta=10/3,h=0.,d4=False,generation=gen,core=j['core'],orientation=0,rep=j['rep'],cohort='r110_clean') for j in jobs]
  dump(p,jj);tmp=S/'data'/(tag+'_tmp');assert not tmp.exists()
  cmd=[str(S/'mqft_pulse74'),'control',str(B/R['weights'][str(gen)]['path']),str(p),str(tmp),'8']
  with (S/'logs'/(tag+'.log')).open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
  out=[]
  for j,j0 in zip(jobs,jj):
   a=tmp/(j['id']+'.json');tr=read(a);assert tr['job']==j0;out.append(save(j,tr));a.unlink()
  tmp.rmdir()
 assert len(out)==len(jobs);print('ACQUIRED',tag,len(out),sum(r['budget'] for r in out),time.monotonic()-t,flush=True)
 return out
def main():
 freeze=read(S/'MODEL_FREEZE110.json');assert sha(S/'MODELS110.npz')==freeze['model_sha'] and sha(S/'REGISTRATION.json')==freeze['registration_sha']
 assert sha(S/'mqft_pulse74')==R['pulse_binary_sha'] and sha(S/'THEORY_REGISTERED110.md')==R['contract_sha'] and verify(P/'.external/rapfi')==R['external']
 assert all(sha(B/v['path'])==v['sha256'] for v in R['weights'].values())
 assert not any((S/'data').iterdir());t=time.monotonic();out=[];compat=read(S/'plans/compat.json');assert sha(S/'plans/compat.json')==R['compat_sha']
 for tag in sorted({j['tag'] for j in compat}):out+=acquire(tag,[j for j in compat if j['tag']==tag])
 dump(S/'COMPAT_RECEIPTS110.json',out);out=[]
 for tag,v in R['plans'].items():
  p=S/'plans'/f'{tag}.json';assert sha(p)==v['sha256'];jobs=read(p);assert len(jobs)==192==v['n']
  out+=acquire(tag,jobs);dump(S/'FRESH_RECEIPTS110.json',out)
 assert len(out)==1152 and sum(r['budget'] for r in out)==110592
 dump(S/'ACQUISITION110.json',dict(status='COMPLETE',fresh_paths=len(out),fresh_backups=sum(r['budget'] for r in out),fresh_bytes=sum(r['bytes'] for r in out),compat_replays=12,model_freeze_sha=sha(S/'MODEL_FREEZE110.json'),seconds=time.monotonic()-t))
 print('COMPLETE',read(S/'ACQUISITION110.json'),flush=True)
if __name__=='__main__':main()
