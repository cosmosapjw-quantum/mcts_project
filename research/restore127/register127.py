from pathlib import Path
import hashlib,json,shutil,zipfile,subprocess
S=Path(__file__).resolve().parent;B=S.parent;O=B/'mqft_restore126_20261130';P=B/'mqft_restore39_20261125/repo';A=B/'mqft_restore69_20261126';Q=B/'mqft_restore74_20261126'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for c in iter(lambda:f.read(8<<20),b''):h.update(c)
 return h.hexdigest()
read=lambda p:json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
git=lambda *a:subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
parent='09d242d2ad87c093b9cf4e794af50b300176590f';assert git('rev-parse','HEAD')==parent==git('ls-remote','origin','refs/heads/main').split()[0] and not git('status','--porcelain')
auth=read(O/'REGISTRATION.json')['authority_hashes']
for f,h in auth.items():assert sha(A/f)==sha(O/f)==h;shutil.copy2(A/f,S/f)
orig=read(O/'ORIGINAL_SOURCE126.json')
for x in orig['archives'].values():assert sha(x['path'])==x['sha256']
for x in orig['items']:
 with zipfile.ZipFile(orig['archives'][x['archive']]['path']) as z:assert hashlib.sha256(z.read(x['member'])).hexdigest()==x['member_sha']
with zipfile.ZipFile(orig['archives']['mcts_study.zip']['path']) as z:
 for x in orig['study']:assert hashlib.sha256(z.read(x['member'])).hexdigest()==x['sha256']
shutil.copy2(O/'ORIGINAL_SOURCE126.json',S/'ORIGINAL_SOURCE127.json')
source={}
def add(p):source[str(p.relative_to(B))]=sha(p)
for f in ['DAG.json','REGISTRATION.json','CLOSEOUT126.json','NEXT_DYNAMICS.md','CONVERGENCE126.json','PROGRESS126.json','SCIENCE_OBLIGATIONS126.json','PLOT_INVENTORY126.csv','SPATIAL_PATHS126.npz','PATH_META126.json','SPATIAL126.json','SPATIAL_COV126.csv','THEORY.md','spatial126.py']:add(O/f)
for f in ['THEORY.md','REGISTRATION.json','RUN_MANIFEST74.json','AUDIT74.json','RESPONSE74.json','audit_native74.py','audit_rapfi74.py','response74.py','PULSE_PATCH74.json']:add(Q/f)
for name in ['mqft_restore76_20261127','mqft_restore87_20261128','mqft_restore113_20261129','mqft_restore116_20261129','mqft_restore122_20261130']:add(B/name/'THEORY.md')
add(B/'mqft_restore79_20261127/ITEM_ACCEPTANCE79.json')
for f in ['NATIVE_PATHS122.csv','NATIVE_WAVES122.csv','REGISTRATION.json']:add(B/'mqft_restore122_20261130'/f)
rr=read(Q/'RUN_MANIFEST74.json')['raw_receipts'];by={x['path']:x for x in rr};assert len(by)==2304
r74=read(Q/'REGISTRATION.json');rows=[]
for g,tag in enumerate(['schedule0','schedule3','rapfi']):
 p=Q/'plans'/f'{tag}.json';assert sha(p)==r74['plans'][tag]['sha256'];add(p)
 for j in read(p):
  f=Q/'data'/tag/(j['id']+'.json.gz');rc=by[str(f.relative_to(B))]
  assert rc['seed']==j['seed'] and sha(f)==rc['sha256'] and f.stat().st_size==rc['bytes']
  rows.append(dict(path=rc['path'],sha256=rc['sha256'],bytes=rc['bytes'],family=g,tag=tag,job=j))
assert len(rows)==2304
reg=dict(stage=127,authority='RESTORE69',parent=parent,parent_dag_sha=sha(O/'DAG.json'),authority_hashes=auth,source_hashes=source,contract_sha=sha(S/'THEORY_REGISTERED127.md'),original_source_sha=sha(S/'ORIGINAL_SOURCE127.json'),raw_receipts=rows,clocks=[36,40,48,64,96,128],modes=['total','x1','y1','x2','y2','source','r1_2','r3_4','r5plus'],pulse_h=.35,null_n=415,null_B=412,cohorts_per_batch=8192,null_seeds=[12769,12770],categorical_seed=12771,categorical_paths=4096,native_subagent='NOT_RUN',new_native_histories=0)
dump(S/'REGISTRATION.json',reg)
v=(O/'verify_prior126.py').read_text().replace("MQFT_RESTORE125_COMPLETE_20261130","MQFT_RESTORE126_COMPLETE_20261130").replace("66af1ced5480eea141ca99b301dcb85c8cdbf365667503d819437dfeed003e9e","6087b4be6de842797377944c657cd6e7c6ebfbc0f137cf7f5bdc20a2dae874f1").replace("PRIOR_SNAPSHOT_VERIFY126","PRIOR_SNAPSHOT_VERIFY127")
(S/'verify_prior127.py').write_text(v)
print('REGISTERED',len(rows),reg['contract_sha'],len(source),flush=True)
