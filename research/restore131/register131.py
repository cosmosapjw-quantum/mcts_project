from pathlib import Path
import json,hashlib,shutil,zipfile,subprocess
import numpy as np
S=Path(__file__).resolve().parent;B=S.parent;O=B/'mqft_restore130_20261130';A=B/'mqft_restore69_20261126';P=B/'mqft_restore39_20261125/repo'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
read=lambda p:json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')
git=lambda *a:subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
parent='cebf06eb808570c62058c8e37d2fb57c37dd3025'
assert git('rev-parse','HEAD')==parent==git('ls-remote','origin','refs/heads/main').split()[0] and not git('status','--porcelain')
auth=read(O/'REGISTRATION.json')['authority_hashes']
for f,h in auth.items():assert sha(A/f)==sha(O/f)==h;shutil.copy2(A/f,S/f)
orig=read(O/'ORIGINAL_SOURCE130.json');acc={z['id']:z for z in read(next(B.glob('mqft_restore79_20*'))/'ITEM_ACCEPTANCE79.json')['items']}
for x in orig['archives'].values():assert sha(x['path'])==x['sha256']
cross=[]
for x in orig['items']:
 with zipfile.ZipFile(orig['archives'][x['archive']]['path']) as z:b=z.read(x['member'])
 assert hashlib.sha256(b).hexdigest()==x['member_sha']
 if x['id'] in ['L37','Q10']:
  a=acc[x['id']]['original_source'];l,h=x['source_lines'];assert (l,h)==(a['start'],a['end'])
  s='\n'.join(b.decode().splitlines()[l-1:h]);hs=hashlib.sha256(s.encode()).hexdigest();assert hs==a['span_sha']
  f=S/'source_spans'/f"{x['id']}.txt";f.write_text(s)
  cross.append(dict(id=x['id'],member=x['member'],lines=[l,h],span_sha=hs,file=str(f.relative_to(S)),original_acceptance=acc[x['id']]['final_acceptance'],original_disposition=acc[x['id']]['claim_disposition']))
with zipfile.ZipFile(orig['archives']['mcts_study.zip']['path']) as z:
 for x in orig['study']:assert hashlib.sha256(z.read(x['member'])).hexdigest()==x['sha256']
 n='mcts_study/v3.0/qft-mcts-statistical.md';b=z.read(n);s='\n'.join(b.decode().splitlines()[154:204]);f=S/'source_spans/guide_RG.txt';f.write_text(s)
 guide=dict(member=n,lines=[155,204],member_sha=hashlib.sha256(b).hexdigest(),span_sha=sha(f))
shutil.copy2(O/'ORIGINAL_SOURCE130.json',S/'ORIGINAL_SOURCE131.json');shutil.copy2(O/'HARNESS_CORRECTION.md',S/'HARNESS_CORRECTION.md')
dump(S/'SOURCE_CROSSWALK131.json',dict(items=cross,guide=guide))
src={};receipts=[]
def pin(n,*fs):
 d=next(B.glob(f'mqft_restore{n}_20*'));m=d/f'RUN_MANIFEST{n}.json';mh=sha(m);src[str(m.relative_to(B))]=mh;mm=read(m)
 for f in fs:
  p=d/f;h=sha(p);assert mm['files'][f]==h,(f,h,mm['files'].get(f))
  src[str(p.relative_to(B))]=h;receipts.append(dict(path=str(p.relative_to(B)),sha256=h,manifest=str(m.relative_to(B)),manifest_sha=mh))
pin(77,'ORIGINAL_RG_AUDIT77.json','SUMMARY77.json','CLOSURE77.json','RG77.json','THEORY.md')
pin(79,'ITEM_ACCEPTANCE79.json')
pin(76,'SUMMARY76.json','CRITICAL76.json','THEORY.md')
pin(98,'SUMMARY98.json','RG98.json','THEORY.md')
pin(105,'SUMMARY105.json','RG105.json','THEORY.md')
pin(106,'SUMMARY106.json','PHASE106.json','THEORY.md')
pin(115,'SUMMARY115.json','THEORY.md')
pin(118,'SUMMARY118.json','THEORY.md')
pin(119,'SUMMARY119.json','THEORY.md')
pin(120,'SUMMARY120.json','THEORY.md')
pin(125,'SUMMARY125.json','THEORY.md')
pin(129,'PANEL_DATA129.json','THEORY.md')
pin(130,'HARNESS_CORRECTION.md','THEORY.md','REFERENCE130.json','TRANSFER130.csv','SUMMARY130.json','DAG.json','CONVERGENCE130.json','PROGRESS130.json','SCIENCE_OBLIGATIONS130.json','QUALITY_MATRIX130.csv','PLOT_INVENTORY130.csv','ORIGINAL_OUTPUT_PROGRESS130.csv','NEXT_DYNAMICS.md','ITEM_REPORTS130.json')
src[str((O/'CLOSEOUT130.json').relative_to(B))]=sha(O/'CLOSEOUT130.json')
reg=dict(stage=131,authority='RESTORE69+HARNESS_CORRECTION',parent=parent,parent_dag_sha=sha(O/'DAG.json'),authority_hashes=auth,source_hashes=src,input_receipts=receipts,contract_sha=sha(S/'THEORY_REGISTERED131.md'),harness_sha=sha(S/'HARNESS_CORRECTION.md'),original_source_sha=sha(S/'ORIGINAL_SOURCE131.json'),crosswalk_sha=sha(S/'SOURCE_CROSSWALK131.json'),target=['L37','Q10'],Kc=float(np.arcsinh(1)/2),oneD_K=[.1,.4,1.,2.],oneD_H=[-.5,0.,.5],oneD_stages=list(range(7)),projection_widths=[4,6,8],projection_K=[.35,float(np.arcsinh(1)/2),.5],powers=[2,4,8],Kx=[.3,.4,.5,.6],Ky=[i/40 for i in range(8,29)],widths=[4,6,8,12],pairs=[[4,8],[6,12]],FD=[1e-4,5e-5],native_subagent='NOT_RUN',new_native_histories=0)
dump(S/'REGISTRATION.json',reg)
v=(O/'verify_prior130.py').read_text().replace('MQFT_RESTORE129_COMPLETE_20261130','MQFT_RESTORE130_COMPLETE_20261130').replace('1bb2c177c960118f24e980c0ff31b8293e9793eb2edb257a75a404f583336867','32481e4c013501db24ade928bb39ef02966afff2af4d955c9fc40d9592fe0c67').replace('PRIOR_SNAPSHOT_VERIFY130','PRIOR_SNAPSHOT_VERIFY131')
(S/'verify_prior131.py').write_text(v)
print('REGISTERED',len(receipts),len(src),reg['contract_sha'],flush=True)
