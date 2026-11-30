from pathlib import Path
import json,hashlib,time,sys,gzip,concurrent.futures as cf
import numpy as np
S=Path(__file__).resolve().parent;B=S.parent;O=B/'mqft_restore49_20261126';P=B/'mqft_restore39_20261125/repo'
sys.path.insert(0,str(O/'family/L13/python'))
from mqft.client import Backend
from mqft.rapfi import verify
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for x in iter(lambda:f.read(8<<20),b''):h.update(x)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n')
R=read(S/'REGISTRATION.json');assert sha(S/'THEORY_REGISTERED124.md')==R['contract_sha']
exe=O/'runtime_verified/mqft-L13';ext=P/'.external/rapfi'
def spec(seed,B,beta,w):
 return dict(mode='wave',workers=w,budget=B,cuts=[1] if B==1 else [1,2,4,8,16,32,64,80],seed=seed,c_puct=1.4,evaluator='rapfi_nnue_lookahead_v1',rollout_depth=1,samples_per_eval=4,prior='local',record_rollouts=True,root_law=dict(kind='iid',beta_p=[beta],beta_q=[beta],proposal='p',logit_h=0.))
def gz(p,d):
 tmp=p.with_suffix(p.suffix+'.part')
 with gzip.open(tmp,'wt',compresslevel=3) as f:json.dump(d,f,separators=(',',':'),allow_nan=False)
 tmp.replace(p)
def field(g):
 start=time.monotonic();z=R['positions'][g];moves=z['moves'];jobs=[x for x in R['query_jobs'] if x['g']==g]
 vals=[];terminal=0;calls=0
 path=S/'data'/f'field_g{g}.jsonl.gz';tmp=path.with_suffix('.part')
 with Backend(exe,180,ext,1,diagnostic_path=S/f'field_g{g}.log') as be,gzip.open(tmp,'wt',compresslevel=3) as f:
  assert be.sha==R['backend_sha'] and be.rapfi_identity==R['model']
  root=be.state(moves);assert not root['terminal'] and root['side']==1 and len(root['legal'])==159
  states={}
  for j in jobs:
   a=j['a']
   if a not in states:states[a]=be.state(moves+[a])
   child=states[a];assert child['side']==-1
   if child['terminal']:
    mark=float(0 if child['winner'] is None else child['winner']*root['side']);tr=None;terminal+=1
   else:
    tr=be.search(moves+[a],spec(j['seed'],1,0.,1));assert tr['root']['state_hash']==child['state_hash']
    ev=next(e for e in tr['replicas'][0]['evaluations'] if e['id']==0);assert len(ev['samples'])==4 and ev['side']==-1
    mark=-ev['value'];assert -1<=mark<=1;calls+=1
   rec=dict(job=j,child=child,mark=mark,trace=tr)
   f.write(json.dumps(rec,separators=(',',':'),allow_nan=False)+'\n');vals.append(mark)
   if len(vals)%100==0:print('FIELD',g,len(vals),time.monotonic()-start,flush=True)
 tmp.replace(path)
 assert len(vals)==636
 return dict(g=g,path=str(path.relative_to(S)),sha256=sha(path),bytes=path.stat().st_size,queries=len(vals),wrapper_searches=calls,terminal_queries=terminal,seconds=time.monotonic()-start,root=root)
def native(g):
 z=R['positions'][g];moves=z['moves'];out=[]
 with Backend(exe,180,ext,4,diagnostic_path=S/f'native_g{g}.log') as be:
  assert be.sha==R['backend_sha'] and be.rapfi_identity==R['model']
  for j in R['native_jobs']:
   if j['g']!=g:continue
   tr=be.search(moves,spec(j['seed'],80,j['beta'],4));assert not tr['root']['terminal'] and len(tr['replicas'][0]['events'])==80
   path=S/'data'/f"native_g{g}_b{j['beta_index']}_r{j['rep']}.json.gz";gz(path,dict(job=j,moves=moves,trace=tr))
   out.append(dict(job=j,path=str(path.relative_to(S)),sha256=sha(path),bytes=path.stat().st_size,backups=80))
   print('NATIVE',g,j['beta_index'],j['rep'],flush=True)
 return out
def main():
 assert sha(exe)==R['backend_sha'] and verify(ext)==R['model']
 assert all(sha(B/k)==h for k,h in R['source_hashes'].items())
 st=time.monotonic()
 # All field queries are completed and frozen before any prospective native path is generated.
 assert not (S/'FIELD_RECEIPT124.json').exists() and not list((S/'data').glob('native*'))
 with cf.ProcessPoolExecutor(max_workers=4) as p:field_rows=list(p.map(field,range(4)))
 assert sum(x['queries'] for x in field_rows)==2544
 dump(S/'FIELD_RECEIPT124.json',dict(status='FIELD_FROZEN_BEFORE_NATIVE',rows=field_rows,queries=2544,wrapper_searches=sum(x['wrapper_searches'] for x in field_rows),terminal_queries=sum(x['terminal_queries'] for x in field_rows),registration_sha=sha(S/'REGISTRATION.json'),seconds=time.monotonic()-st))
 fh=sha(S/'FIELD_RECEIPT124.json')
 assert all(sha(S/r['path'])==r['sha256'] for r in field_rows)
 with cf.ProcessPoolExecutor(max_workers=4) as p:rows=[r for a in p.map(native,range(4)) for r in a]
 assert len(rows)==16 and sha(S/'FIELD_RECEIPT124.json')==fh and all(sha(S/r['path'])==r['sha256'] for r in field_rows)
 dump(S/'ACQUISITION124.json',dict(status='PASS_SCOPED',field_receipt_sha=fh,native_receipts=rows,native_histories=16,native_backups=1280,field_wrappers=sum(x['wrapper_searches'] for x in field_rows),field_wrapper_backups=sum(x['wrapper_searches'] for x in field_rows),seconds=time.monotonic()-st))
 print('ACQUISITION COMPLETE',len(rows),time.monotonic()-st,flush=True)
if __name__=='__main__':main()
