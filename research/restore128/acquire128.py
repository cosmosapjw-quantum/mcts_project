from common128 import *
import concurrent.futures as cf
sys.path.insert(0,str(O/'family/L13/python'))
from mqft.client import Backend
from mqft.rapfi import verify
exe=O/'runtime_verified/mqft-L13';ext=P/'.external/rapfi'
def field(g):
 st=time.monotonic();c=R['cores'][g];out=[];ro=[];jobs=[x for x in R['query_jobs'] if x['g']==g];calls=terminal=0
 with Backend(exe,180,ext,1,diagnostic_path=S/f'field_g{g}.log') as be:
  assert be.sha==R['backend_sha'] and be.rapfi_identity==R['model']
  for z in [x for x in R['root_jobs'] if x['g']==g]:
   arm=z['arm'];moves=c['reorder'] if arm==4 else c['arms'][arm]
   root=be.state(moves);assert not root['terminal'] and root['side']==1 and len(root['legal'])==159
   tr=be.search(moves,spec(z['seed'],1,0.,1));assert tr['root']['state_hash']==root['state_hash']
   path=S/'data'/f'root_g{g}_a{arm}.json.gz';gz(path,dict(job=z,moves=moves,root=root,trace=tr));ro.append(dict(path=str(path.relative_to(S)),sha256=sha(path),bytes=path.stat().st_size,job=z))
  path=S/'data'/f'field_g{g}.jsonl.gz';tmp=path.with_suffix('.part');states={}
  with gzip.open(tmp,'wt',compresslevel=3) as f:
   for j in jobs:
    arm=j['arm'];a=j['a'];key=(arm,a);moves=c['arms'][arm]
    if key not in states:states[key]=be.state(moves+[a])
    child=states[key];assert child['side']==-1
    if child['terminal']:mark=float(0 if child['winner'] is None else child['winner']);tr=None;terminal+=1
    else:
     tr=be.search(moves+[a],spec(j['seed'],1,0.,1));assert tr['root']['state_hash']==child['state_hash']
     ev=next(x for x in tr['replicas'][0]['evaluations'] if x['id']==0);assert len(ev['samples'])==4 and ev['side']==-1
     mark=-ev['value'];calls+=1
    assert -1<=mark<=1
    f.write(json.dumps(dict(job=j,child=child,mark=mark,trace=tr),separators=(',',':'),allow_nan=False)+'\n')
 tmp.replace(path);assert len(jobs)==1272 and calls+terminal==len(jobs) and len(ro)==5
 print('FIELD',g,calls,terminal,time.monotonic()-st,flush=True)
 return dict(g=g,path=str(path.relative_to(S)),sha256=sha(path),bytes=path.stat().st_size,queries=len(jobs),wrappers=calls,terminal=terminal,roots=ro,seconds=time.monotonic()-st)
def native(g):
 c=R['cores'][g];out=[]
 with Backend(exe,180,ext,4,diagnostic_path=S/f'native_g{g}.log') as be:
  assert be.sha==R['backend_sha'] and be.rapfi_identity==R['model']
  for j in R['native_jobs']:
   if j['g']!=g:continue
   a=j['arm'];m=c['arms'][a];tr=be.search(m,spec(j['seed'],80,j['beta'],4));assert not tr['root']['terminal'] and len(tr['replicas'][0]['events'])==80
   path=S/'data'/f"native_g{g}_a{a}_b{j['beta_index']}_r{j['rep']}.json.gz";gz(path,dict(job=j,moves=m,trace=tr));out.append(dict(job=j,path=str(path.relative_to(S)),sha256=sha(path),bytes=path.stat().st_size,backups=80))
 print('NATIVE',g,len(out),flush=True);return out
def main():
 import argparse
 a=argparse.ArgumentParser();a.add_argument('stage',choices=['field','native']);mode=a.parse_args().stage
 assert sha(exe)==R['backend_sha'] and verify(ext)==R['model'] and all(sha(B/k)==h for k,h in R['source_hashes'].items())
 st=time.monotonic()
 if mode=='field':
  assert not (S/'FIELD_RECEIPT128.json').exists() and not list((S/'data').glob('native*'))
  with cf.ProcessPoolExecutor(max_workers=8) as pool:rr=list(pool.map(field,range(8)))
  assert sum(x['queries'] for x in rr)==10176
  dump(S/'FIELD_RECEIPT128.json',dict(status='FIELD_FROZEN_BEFORE_NATIVE',rows=rr,queries=10176,child_wrappers=sum(x['wrappers'] for x in rr),terminal_queries=sum(x['terminal'] for x in rr),root_wrappers=40,registration_sha=sha(S/'REGISTRATION.json'),seconds=time.monotonic()-st))
 else:
  f=read(S/'FIELD_RECEIPT128.json');pred=read(S/'PREDICTION128.json');assert pred['field_receipt_sha']==sha(S/'FIELD_RECEIPT128.json') and all(sha(S/k)==h for k,h in pred['files'].items())
  assert not list((S/'data').glob('native*'))
  with cf.ProcessPoolExecutor(max_workers=8) as pool:rr=[z for x in pool.map(native,range(8)) for z in x]
  assert len(rr)==256 and all(sha(S/k)==h for k,h in pred['files'].items())
  dump(S/'ACQUISITION128.json',dict(status='PASS_SCOPED',field_receipt_sha=pred['field_receipt_sha'],prediction_receipt_sha=sha(S/'PREDICTION128.json'),native_receipts=rr,native_histories=256,native_backups=20480,seconds=time.monotonic()-st))
 print('COMPLETE',mode,time.monotonic()-st,flush=True)
if __name__=='__main__':main()
