from pathlib import Path
import json,hashlib,shutil,zipfile,subprocess
import numpy as np
S=Path(__file__).resolve().parent;B=S.parent;O=B/'mqft_restore131_20261130';A=B/'mqft_restore69_20261126';P=B/'mqft_restore39_20261125/repo'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
read=lambda p:json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')
git=lambda *a:subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
parent='68ea1afdb04536dd0fa8b55969a31b51d0096292'
assert git('rev-parse','HEAD')==parent==git('ls-remote','origin','refs/heads/main').split()[0] and not git('status','--porcelain')
auth=read(O/'REGISTRATION.json')['authority_hashes']
for f,h in auth.items():assert sha(A/f)==sha(O/f)==h;shutil.copy2(A/f,S/f)
orig=read(O/'ORIGINAL_SOURCE131.json');acc={z['id']:z for z in read(next(B.glob('mqft_restore79_20*'))/'ITEM_ACCEPTANCE79.json')['items']}
for x in orig['archives'].values():assert sha(x['path'])==x['sha256']
cross=[]
for x in orig['items']:
 with zipfile.ZipFile(orig['archives'][x['archive']]['path']) as z:b=z.read(x['member'])
 assert hashlib.sha256(b).hexdigest()==x['member_sha']
 if x['id'] in ['Q06','Q19','Q20']:
  a=acc[x['id']]['original_source'];l,h=x['source_lines'];assert (l,h)==(a['start'],a['end'])
  s='\n'.join(b.decode().splitlines()[l-1:h]);hs=hashlib.sha256(s.encode()).hexdigest();assert hs==a['span_sha']
  f=S/'source_spans'/f"{x['id']}.txt";f.write_text(s)
  cross.append(dict(id=x['id'],member=x['member'],lines=[l,h],span_sha=hs,file=str(f.relative_to(S)),original_acceptance=acc[x['id']]['final_acceptance'],original_disposition=acc[x['id']]['claim_disposition']))
with zipfile.ZipFile(orig['archives']['mcts_study.zip']['path']) as z:
 for x in orig['study']:assert hashlib.sha256(z.read(x['member'])).hexdigest()==x['sha256']
 guide=dict(scope='All nine original study member hashes verified; thermal source audit R122 separately pinned.')
shutil.copy2(O/'ORIGINAL_SOURCE131.json',S/'ORIGINAL_SOURCE132.json');shutil.copy2(O/'HARNESS_CORRECTION.md',S/'HARNESS_CORRECTION.md')
dump(S/'SOURCE_CROSSWALK132.json',dict(items=cross,guide=guide))
src={};receipts=[]
def pin(n,*fs):
 d=next(B.glob(f'mqft_restore{n}_20*'));m=d/f'RUN_MANIFEST{n}.json';mh=sha(m);src[str(m.relative_to(B))]=mh;mm=read(m)
 for f in fs:
  p=d/f;h=sha(p);assert mm['files'][f]==h,(f,h,mm['files'].get(f))
  src[str(p.relative_to(B))]=h;receipts.append(dict(path=str(p.relative_to(B)),sha256=h,manifest=str(m.relative_to(B)),manifest_sha=mh))
pin(79,'ITEM_ACCEPTANCE79.json')
pin(85,'BRANCH_ENERGY85.json','THEORY.md')
pin(93,'RESPONSE93.json','THEORY.md')
pin(100,'THERMAL100.json','THERMAL_SAMPLES100.npz','NATIVE100.json','NATIVE100.npz','SUMMARY100.json','THEORY.md','INDEPENDENT100.json')
pin(104,'SUMMARY104.json','THERMO104.json','THEORY.md')
pin(117,'SUMMARY117.json','THEORY.md')
pin(121,'REGISTRATION.json','CALIBRATION121.json','NATIVE121.json','SUMMARY121.json','AUDIT121.json','PATHS121.npz','THEORY.md')
pin(122,'THERMAL_SOURCE_AUDIT122.json','THERMAL_SOURCE_AUDIT122.md','THEORY.md')
pin(131,'HARNESS_CORRECTION.md','THEORY.md','SUMMARY131.json','DAG.json','CONVERGENCE131.json','PROGRESS131.json','SCIENCE_OBLIGATIONS131.json','QUALITY_MATRIX131.csv','PLOT_INVENTORY131.csv','ORIGINAL_OUTPUT_PROGRESS131.csv','NEXT_DYNAMICS.md','ITEM_REPORTS131.json')
src[str((O/'CLOSEOUT131.json').relative_to(B))]=sha(O/'CLOSEOUT131.json')
raw=read(B/'mqft_restore121_20261130/REGISTRATION.json')['raw_receipts']
assert len(raw)==24
for z in raw:assert sha(B/z['path'])==z['sha256']
reg=dict(stage=132,authority='RESTORE69+HARNESS_CORRECTION',parent=parent,parent_dag_sha=sha(O/'DAG.json'),authority_hashes=auth,source_hashes=src,input_receipts=receipts,raw_receipts=raw,contract_sha=sha(S/'THEORY_REGISTERED132.md'),harness_sha=sha(S/'HARNESS_CORRECTION.md'),original_source_sha=sha(S/'ORIGINAL_SOURCE132.json'),crosswalk_sha=sha(S/'SOURCE_CROSSWALK132.json'),target=['Q06','Q19','Q20'],energy_star=2,baths=[.5,5/3,2.5],refresh=[.25,.75,1.],M=[1,4,16,64],work_refresh=.5,blocks=8,cycle_samples_per_block=2048,work_samples_per_block=1024,fdt_samples_per_block=2048,seed_cycles=13269,seed_work=13270,seed_fdt=13271,native_subagent='NOT_RUN',new_native_histories=0)
dump(S/'REGISTRATION.json',reg)
v=(O/'verify_prior131.py').read_text().replace('MQFT_RESTORE130_COMPLETE_20261130','MQFT_RESTORE131_COMPLETE_20261130').replace('32481e4c013501db24ade928bb39ef02966afff2af4d955c9fc40d9592fe0c67','13e7e722bbf721b5ef828fc92cb5e8dcdd2f6fa1bccfb6553f1241f2302f2581').replace('PRIOR_SNAPSHOT_VERIFY131','PRIOR_SNAPSHOT_VERIFY132')
(S/'verify_prior132.py').write_text(v)
print('REGISTERED',len(receipts),len(src),len(raw),reg['contract_sha'],flush=True)
