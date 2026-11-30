from pathlib import Path
import json,hashlib,shutil,zipfile,subprocess
import numpy as np
S=Path(__file__).resolve().parent;B=S.parent;O=B/'mqft_restore129_20261130';A=B/'mqft_restore69_20261126';P=B/'mqft_restore39_20261125/repo'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
read=lambda p:json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
git=lambda *a:subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
parent='1a5ded15625e375c00d1acf02f6938c99bb9adf3'
assert git('rev-parse','HEAD')==parent==git('ls-remote','origin','refs/heads/main').split()[0] and not git('status','--porcelain')
auth=read(O/'REGISTRATION.json')['authority_hashes']
for f,h in auth.items():assert sha(A/f)==sha(O/f)==h;shutil.copy2(A/f,S/f)
orig=read(O/'ORIGINAL_SOURCE129.json')
for x in orig['archives'].values():assert sha(x['path'])==x['sha256']
for x in orig['items']:
 with zipfile.ZipFile(orig['archives'][x['archive']]['path']) as z:assert hashlib.sha256(z.read(x['member'])).hexdigest()==x['member_sha']
with zipfile.ZipFile(orig['archives']['mcts_study.zip']['path']) as z:
 for x in orig['study']:assert hashlib.sha256(z.read(x['member'])).hexdigest()==x['sha256']
shutil.copy2(O/'ORIGINAL_SOURCE129.json',S/'ORIGINAL_SOURCE130.json')
src={};receipts=[]
def pin(n,fs):
 d=next(B.glob(f'mqft_restore{n}_20*'));m=d/f'RUN_MANIFEST{n}.json';mh=sha(m);src[str(m.relative_to(B))]=mh;mm=read(m)
 for f in fs:
  p=d/f;h=sha(p);assert mm['files'][f]==h,(f,h,mm['files'].get(f))
  src[str(p.relative_to(B))]=h;receipts.append(dict(path=str(p.relative_to(B)),sha256=h,manifest=str(m.relative_to(B)),manifest_sha=mh))
pin(79,['ITEM_ACCEPTANCE79.json','THEORY.md'])
pin(106,['ITEM_RECONSTRUCTION106.json'])
pin(114,['ITEM_RECONSTRUCTION114.json'])
pin(115,['SCALING115.json','SUMMARY115.json','COMMON_GRID115.json','MC_STATS115.json','MC_BLOCKS115.npz','MC_PLAN115.json','COMMON_GRID_BLOCKS115.npz','COMMON_GRID_PLAN115.json','NATIVE_FIELD115.json','cluster115.cpp','Q02_ACCEPTANCE115.json','Q30_ACCEPTANCE115.json','INDEPENDENT115.json','THEORY.md'])
pin(117,['L44_ACCEPTANCE117.json','THEORY.md'])
pin(129,['SOURCE_CROSSWALK129.json','PANEL_DATA129.json','RECONSTRUCTION129.json','ITEM_REPORTS129.json','AUDIT129.json','DAG.json','CONVERGENCE129.json','PROGRESS129.json','SCIENCE_OBLIGATIONS129.json','QUALITY_MATRIX129.csv','PLOT_INVENTORY129.csv','ORIGINAL_OUTPUT_PROGRESS129.csv','NEXT_DYNAMICS.md','THEORY.md','publish129.py']+[f'reports/{i}.md' for i in ['L07','L17','L28','Q14','Q15','Q31']])
src[str((O/'CLOSEOUT129.json').relative_to(B))]=sha(O/'CLOSEOUT129.json')
cw=read(O/'SOURCE_CROSSWALK129.json');a={z['id']:z for z in read(next(B.glob('mqft_restore79_20*'))/'ITEM_ACCEPTANCE79.json')['items']}
for r in cw['items']:assert sha(O/r['file'])==r['span_sha']==a[r['id']]['original_source']['span_sha'];src[str((O/r['file']).relative_to(B))]=r['span_sha']
kc=float(np.arcsinh(1)/2);rng=np.random.default_rng(13069)
jobs=[]
for L,K in [(L,kc) for L in [8,12,16,24,32,48,64]]+[(L,K) for L in [16,32] for K in [.35,.5]]:
 for c in range(6):jobs.append(dict(id=len(jobs),L=L,K=K,chain=c,seed=int(rng.integers(0,2**63)),burn=1024,samples=8192))
prior=read(next(B.glob('mqft_restore115_20*'))/'MC_PLAN115.json');cg=read(next(B.glob('mqft_restore115_20*'))/'COMMON_GRID_PLAN115.json')
assert len({z['seed'] for z in jobs})==66 and not {z['seed'] for z in jobs}&{z['seed'] for z in prior['chains']+cg['chains']}
reg=dict(stage=130,authority='RESTORE69+HARNESS_CORRECTION',parent=parent,parent_dag_sha=sha(O/'DAG.json'),authority_hashes=auth,source_hashes=src,input_receipts=receipts,contract_sha=sha(S/'THEORY_REGISTERED130.md'),harness_sha=sha(S/'HARNESS_CORRECTION.md'),original_source_sha=sha(S/'ORIGINAL_SOURCE130.json'),critical=[r['id'] for r in cw['items']],KC=kc,transfer_widths=[4,6,8,10,12,14],transfer_K=[.35,kc,.5],dynamic_jobs=jobs,windows=[32,64],native_subagent='NOT_RUN',new_native_histories=0)
dump(S/'REGISTRATION.json',reg)
v=(O/'verify_prior129.py').read_text().replace('MQFT_RESTORE128_COMPLETE_20261130','MQFT_RESTORE129_COMPLETE_20261130').replace('4ad1e5f1ed00086efc3239c3b10cf8ca92bcc3f5cea55b2896605f5bf4684a9c','1bb2c177c960118f24e980c0ff31b8293e9793eb2edb257a75a404f583336867').replace('PRIOR_SNAPSHOT_VERIFY129','PRIOR_SNAPSHOT_VERIFY130')
(S/'verify_prior130.py').write_text(v)
print('REGISTERED',len(receipts),len(src),len(jobs),reg['contract_sha'],flush=True)
