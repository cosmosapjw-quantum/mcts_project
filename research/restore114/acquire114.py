from common114 import *
import subprocess,gzip
R=read(S/'REGISTRATION.json');js=read(S/'plans/jobs.json')
assert sha(S/'plans/jobs.json')==R['jobs_sha'] and sha(S/'THEORY_REGISTERED114.md')==R['contract_sha'] and sha(S/'mqft_pulse74')==R['pulse_binary_sha']
out=[];t=time.monotonic()
for g in range(2):
 w=R['weights'][str([0,3][g])];assert sha(B/w['path'])==w['sha256']
 a=[j for j in js if j['family']==g];jj=[dict(id=j['id'],moves=j['moves'],source=j['sources'][0],seed=j['seed'],budget=128,width=4,beta=10/3,h=0.,d4=False,generation=j['generation'],core=j['core'],orientation=0,rep=j['rep'],cohort='r114_counterexample') for j in a]
 p=S/f'plans/g{g}.json';dump(p,jj);tmp=S/f'data/g{g}_tmp';dest=S/f'data/g{g}';dest.mkdir()
 with (S/f'logs/g{g}.log').open('w') as f:subprocess.run([str(S/'mqft_pulse74'),'control',str(B/w['path']),str(p),str(tmp),'8'],stdout=f,stderr=subprocess.STDOUT,check=True)
 for j,j0 in zip(a,jj):
  x=tmp/(j['id']+'.json');tr=read(x);assert tr['job']==j0
  p=dest/(j['id']+'.json.gz')
  with gzip.open(p,'wt',compresslevel=1) as f:json.dump(dict(input=j,trace=tr),f,separators=(',',':'),allow_nan=False)
  x.unlink()
  out.append(dict(family=g,core=j['core'],rep=j['rep'],seed=j['seed'],budget=128,path=str(p.relative_to(B)),sha256=sha(p),bytes=p.stat().st_size))
 tmp.rmdir()
assert len(out)==32
dump(S/'ACQUISITION114.json',dict(status='COMPLETE',fresh_paths=len(out),fresh_backups=4096,raw_receipts=out,seconds=time.monotonic()-t))
print('ACQUIRED',len(out),4096,flush=True)
