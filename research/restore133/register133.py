from pathlib import Path
import json,hashlib,shutil,zipfile,subprocess
import numpy as np
S=Path(__file__).resolve().parent;B=S.parent;O=B/'mqft_restore132_20261130';A=B/'mqft_restore69_20261126';P=B/'mqft_restore39_20261125/repo'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
read=lambda p:json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')
git=lambda *a:subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
parent='5368bad09d712aa05615103c217e6199298860cb'
assert git('rev-parse','HEAD')==parent==git('ls-remote','origin','refs/heads/main').split()[0] and not git('status','--porcelain')
auth=read(O/'REGISTRATION.json')['authority_hashes']
for f,h in auth.items():assert sha(A/f)==sha(O/f)==h;shutil.copy2(A/f,S/f)
orig=read(O/'ORIGINAL_SOURCE132.json');acc={z['id']:z for z in read(next(B.glob('mqft_restore79_20*'))/'ITEM_ACCEPTANCE79.json')['items']}
for x in orig['archives'].values():assert sha(x['path'])==x['sha256']
cross=[]
for x in orig['items']:
 with zipfile.ZipFile(orig['archives'][x['archive']]['path']) as z:b=z.read(x['member'])
 assert hashlib.sha256(b).hexdigest()==x['member_sha']
 if x['id'] in ['Q43']:
  a=acc[x['id']]['original_source'];l,h=x['source_lines'];assert (l,h)==(a['start'],a['end'])
  s='\n'.join(b.decode().splitlines()[l-1:h]);hs=hashlib.sha256(s.encode()).hexdigest();assert hs==a['span_sha']
  f=S/'source_spans'/f"{x['id']}.txt";f.write_text(s)
  cross.append(dict(id=x['id'],member=x['member'],lines=[l,h],span_sha=hs,file=str(f.relative_to(S)),original_acceptance=acc[x['id']]['final_acceptance'],original_disposition=acc[x['id']]['claim_disposition']))
with zipfile.ZipFile(orig['archives']['mcts_study.zip']['path']) as z:
 for x in orig['study']:assert hashlib.sha256(z.read(x['member'])).hexdigest()==x['sha256']
 guide=dict(scope='All nine original study member hashes verified; thermal source audit R122 separately pinned.')
shutil.copy2(O/'ORIGINAL_SOURCE132.json',S/'ORIGINAL_SOURCE133.json');shutil.copy2(O/'HARNESS_CORRECTION.md',S/'HARNESS_CORRECTION.md')
dump(S/'SOURCE_CROSSWALK133.json',dict(items=cross,guide=guide))
src={};receipts=[]
def pin(n,*fs):
 d=next(B.glob(f'mqft_restore{n}_20*'));m=d/f'RUN_MANIFEST{n}.json';mh=sha(m);src[str(m.relative_to(B))]=mh;mm=read(m)
 for f in fs:
  p=d/f;h=sha(p);assert mm['files'][f]==h,(f,h,mm['files'].get(f))
  src[str(p.relative_to(B))]=h;receipts.append(dict(path=str(p.relative_to(B)),sha256=h,manifest=str(m.relative_to(B)),manifest_sha=mh))
pin(79,'ITEM_ACCEPTANCE79.json')
pin(81,'SUMMARY81.json','THEORY.md','REGISTRATION.json','instrument81.py','AUDIT81.json')
pin(101,'QUANTUM101.json','THEORY.md','SUMMARY101.json')
pin(103,'MEASURE103.json','THEORY.md')
pin(107,'RECORD107.json','THEORY.md')
pin(108,'SUMMARY108.json','THEORY.md')
pin(117,'REGISTRATION.json','RECORD117.npz','PHASE117.json','PHASE_CONTROLS117.json','CALIBRATION117.json','RAMSEY_SHOTS117.json','SUMMARY117.json','INDEPENDENT117.json','THEORY.md','phase117.py','instrument81.py','calibrate117.py','L44_ACCEPTANCE117.json')
pin(122,'THERMAL_SOURCE_AUDIT122.json','THEORY.md')
pin(132,'HARNESS_CORRECTION.md','THEORY.md','SUMMARY132.json','DAG.json','CONVERGENCE132.json','PROGRESS132.json','SCIENCE_OBLIGATIONS132.json','QUALITY_MATRIX132.csv','PLOT_INVENTORY132.csv','ORIGINAL_OUTPUT_PROGRESS132.csv','NEXT_DYNAMICS.md','ITEM_REPORTS132.json')
src[str((O/'CLOSEOUT132.json').relative_to(B))]=sha(O/'CLOSEOUT132.json')
raw=read(B/'mqft_restore117_20261129/REGISTRATION.json')['phase_rows']
assert len(raw)==144
for z in raw:assert sha(B/z['path'])==z['sha256'] and (B/z['path']).stat().st_size==z['bytes']
reg=dict(stage=133,authority='RESTORE69+HARNESS_CORRECTION',parent=parent,parent_dag_sha=sha(O/'DAG.json'),authority_hashes=auth,source_hashes=src,input_receipts=receipts,raw_receipts=raw,contract_sha=sha(S/'THEORY_REGISTERED133.md'),harness_sha=sha(S/'HARNESS_CORRECTION.md'),original_source_sha=sha(S/'ORIGINAL_SOURCE133.json'),crosswalk_sha=sha(S/'SOURCE_CROSSWALK133.json'),target=['Q43'],sigma_d=[.25,1.,4.],d_mean=.85,phase_grid=33,uniform_points=17,lambda_inv_action=[1.,2.,4.,8.,16.,64.],new_shot_seed=13369,shot_blocks=4,shots_per_block=1024,truth_kappa=1.37,native_subagent='NOT_RUN',new_native_histories=0)
dump(S/'REGISTRATION.json',reg)
v=(O/'verify_prior132.py').read_text().replace('MQFT_RESTORE131_COMPLETE_20261130','MQFT_RESTORE132_COMPLETE_20261130').replace('13e7e722bbf721b5ef828fc92cb5e8dcdd2f6fa1bccfb6553f1241f2302f2581','cfddb07b900566d8cea1a6145fe7083e8e78c5e2bfbc6d8931d58d9ae459ce6e').replace('PRIOR_SNAPSHOT_VERIFY132','PRIOR_SNAPSHOT_VERIFY133')
(S/'verify_prior133.py').write_text(v)
print('REGISTERED',len(receipts),len(src),len(raw),reg['contract_sha'],flush=True)
