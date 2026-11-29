from pathlib import Path
import hashlib,json,zipfile,subprocess,os,datetime
S=Path(__file__).resolve().parent;B=S.parent;O=B/'mqft_restore120_20261129';P=B/'mqft_restore39_20261125/repo';D=Path.home()/'Dropbox/personal_projects/mqft_backups'
read=lambda p:json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(8<<20),b''):h.update(c)
 return h.hexdigest()
def identity(p):
 s=p.stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]
def fsync(p):
 with p.open('rb') as f:os.fsync(f.fileno())
def dirsync(p):
 fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY)
 try:os.fsync(fd)
 finally:os.close(fd)
def write(p,x):
 tmp=p.with_name(p.name+'.tmp')
 tmp.write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False)+'\n');fsync(tmp);os.replace(tmp,p);dirsync(p.parent)
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
def member(z,k):
 h=hashlib.sha256();n=0
 with z.open(k) as f:
  for c in iter(lambda:f.read(8<<20),b''):h.update(c);n+=len(c)
 return h.hexdigest(),n
pub=read(S/'PUBLICATION_RECEIPT.json');reg=read(S/'REGISTRATION.json');prior=read(O/'BACKUP_RECEIPT.json');m=read(S/'RUN_MANIFEST121.json');pv=read(S/'PRIOR_SNAPSHOT_VERIFY121.json')
assert git('rev-parse','HEAD')==pub['commit']==git('ls-remote','origin','refs/heads/main').split()[0] and not git('status','--porcelain')
assert sha(S/'DAG.json')==pub['dag_sha256']==sha(P/'docs/DAG.json')
assert all(sha(S/k)==h for k,h in m['files'].items())
assert all(sha(B/k)==h for k,h in m['inputs'].items())
assert all(sha(B/k)==h for k,h in m['prior_raw_receipts'].items())
old=D/'MQFT_RESTORE120_COMPLETE_20261129';new=D/'MQFT_RESTORE121_COMPLETE_20261130';tmp=D/(new.name+'.part')
assert not new.exists() and not tmp.exists() and [str(old)]==prior['snapshot_dirs'] and pv['root']==str(old)
assert pv['status']=='PASS' and sha(old/'MANIFEST.json')==pv['manifest_sha256']==prior['manifest_sha256']
def check(root):
 for k,v in pv['components'].items():assert identity(root/k)==v['identity'],k
check(old)
bundle=S/'MQFT_RESTORE121_INCREMENTAL.git.bundle'
assert sha(bundle)==pub['git_bundle_sha256']
assert bundle.parent==S and bundle.is_file() and not bundle.is_symlink()
# Preserve old pointer without changing historical documents.
ptr=B/'CURRENT_RESEARCH_PLAN.md'
assert ptr.read_text().startswith('# MQFT current entry: RESTORE120 ')
before=S/'CURRENT_RESEARCH_PLAN_before.md';assert not before.exists();before.write_bytes(ptr.read_bytes())
entries={}
def add(p,k):
 assert p.is_file() and not p.is_symlink() and k not in entries
 i=identity(p);h=sha(p);assert identity(p)==i
 entries[k]={'path':p,'sha256':h,'bytes':i[2],'identity':i}
for p in sorted(S.rglob('*')):
 if p.is_file() and '__pycache__' not in p.parts and p.name not in ('BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json','backup121.log') and not p.name.endswith(('.part','.tmp')):
  add(p,S.name+'/'+p.relative_to(S).as_posix())
for f in ('BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json','PUBLICATION_RECEIPT.json'):
 add(O/f,'prior_receipts/R120/'+f)
dm=dict(schema='mqft_stage_delta_v2',stage=S.name,commit=pub['commit'],prior_snapshot_manifest_sha256=prior['manifest_sha256'],entries={k:{a:v[a] for a in ('sha256','bytes')} for k,v in entries.items()},git_restore={'incremental_bundle':S.name+'/'+bundle.name,'required_parent':pub['parent']})
tmp.mkdir();dn='MQFT_RESTORE121_DELTA_20261130.zip';delta=tmp/dn
with zipfile.ZipFile(delta,'x',allowZip64=True) as z:
 for k,v in entries.items():
  p=v['path'];typ=zipfile.ZIP_STORED if p.suffix in ('.zip','.png','.pdf','.npz','.bundle','.gz') else zipfile.ZIP_DEFLATED
  z.write(p,k,compress_type=typ,compresslevel=3 if typ==zipfile.ZIP_DEFLATED else None)
 z.writestr('MANIFEST.json',json.dumps(dm,indent=2,sort_keys=True),compress_type=zipfile.ZIP_DEFLATED)
fsync(delta)
with zipfile.ZipFile(delta) as z:
 assert len(z.namelist())==len(set(z.namelist()))==len(entries)+1 and set(z.namelist())==set(entries)|{'MANIFEST.json'}
 assert json.loads(z.read('MANIFEST.json'))==dm
 for k,v in entries.items():assert member(z,k)==(v['sha256'],v['bytes']) and identity(v['path'])==v['identity'],k
digest=sha(delta);size=delta.stat().st_size
bm=dict(schema='mqft_verified_incremental_snapshot_v2',stage=S.name,commit=pub['commit'],dag_sha256=pub['dag_sha256'],components=[dict(role='immutable_predecessor_snapshot',kind='snapshot_directory',relative_path='prior_snapshot',manifest_sha256=prior['manifest_sha256'],component_bytes=prior['bytes_per_snapshot_components']),dict(role='new_stage_delta',kind='zip_archive',relative_path=dn,bytes=size,sha256=digest,entries=len(entries))],restore='Restore prior_snapshot recursively, then extract delta to same scratch root. Incremental Git bundle requires R120 predecessor history.',backup_policy='DROPBOX_ONLY')
write(tmp/'MANIFEST.json',bm)
(tmp/'RESTORE.md').write_text('# RESTORE121 snapshot\nVerify manifest recursively and all component hashes. Restore prior_snapshot, then extract RESTORE121 delta to same scratch root. Predecessor snapshot chain retained, including original sidecar instructions. Git bundle requires R120 commit '+pub['parent']+'; verify the incremental bundle before importing. Full extraction drill not run.\n')
fsync(tmp/'RESTORE.md');dirsync(tmp);assert old.stat().st_dev==tmp.stat().st_dev
check(old)
try:
 os.rename(old,tmp/'prior_snapshot');dirsync(tmp);os.rename(tmp,new);dirsync(D)
 check(new/'prior_snapshot');assert sha(new/dn)==digest and read(new/'MANIFEST.json')==bm
except Exception:
 for root in (new,tmp):
  q=root/'prior_snapshot'
  if q.exists() and not old.exists():os.rename(q,old);dirsync(D)
 raise
mh=sha(new/'MANIFEST.json');receipt=dict(status='VERIFIED_DROPBOX_ONLY_SNAPSHOT',snapshot_dirs=[str(new)],manifest_sha256=mh,components=bm['components'],bytes_per_snapshot_components=prior['bytes_per_snapshot_components']+size,delta_manifest_entries=len(entries),repo_commit=pub['commit'],dag_sha256=pub['dag_sha256'],prior_components_verified_before_atomic_relocation=True,prior_component_identity_count=len(pv['components']),delta_verification='all members hashed and post-relocation archive hash',cloud_sync='not separately verified',full_extraction_restore_drill='not run')
for p in (S/'BACKUP_RECEIPT.json',D/'RESTORE121_BACKUP_RECEIPT.json'):write(p,receipt)
# Exact byte-identity only; previous snapshot moved, not destroyed.
removed=[]
with zipfile.ZipFile(new/dn) as z:
 for f,k in [(bundle,S.name+'/'+bundle.name)]:
  v=entries[k];assert identity(f)==v['identity'] and sha(f)==v['sha256'] and member(z,k)==(v['sha256'],v['bytes'])
  f.unlink();dirsync(f.parent)
  removed.append(dict(path=str(f),member=k,sha256=v['sha256'],bytes=v['bytes']))
cleanup=dict(status='PASS_SCOPE_LIMITED',removed_exact_duplicate_archives=removed,bytes_removed=sum(x['bytes'] for x in removed),predecessor_relocated_to=str(new/'prior_snapshot'),prior_snapshot_preserved=True,other_history_untouched=True,verified_backup_manifest_sha256=mh)
for p in (S/'CLEANUP_RECEIPT.json',D/'RESTORE121_CLEANUP_RECEIPT.json'):write(p,cleanup)
# Publish current pointer only after verified backup and cleanup.
assert ptr.read_bytes()==before.read_bytes()
content=f"""# MQFT current entry: RESTORE121 (2026-11-30 KST)
Active repository: https://github.com/cosmosapjw-quantum/mcts_project
main commit: {pub['commit']}
Local checkout: {P}
DAG: {S.name}/DAG.json (sha256 {pub['dag_sha256']})
Results: {S.name}/RESULTS_KO.md
Integrated atlas: mqft_restore109_20261129/deliverable/index.html (immutable)
Current overlay: {S.name}/ATLAS_SUPPLEMENT121.html; R117 L44 canonical and all prior canonical reports preserved.
Physics: {S.name}/THEORY.md, SUMMARY121.json, CALIBRATION121.json, NATIVE121.json, PATHS121.npz, PROTOCOLS121.csv
Audit: {S.name}/AUDIT121.json
Progress: {S.name}/PROGRESS121.json
Plot inventory: {S.name}/PLOT_INVENTORY121.csv
Original item progress: {S.name}/ORIGINAL_OUTPUT_PROGRESS121.csv
Residual: {S.name}/SCIENCE_OBLIGATIONS121.json
Next: {S.name}/NEXT_DYNAMICS.md
Backup: {new}/MANIFEST.json (sha256 {mh}); verified Dropbox-only incremental snapshot; predecessor chain retained.
0 fresh native searches;96,664 cumulative. 24 historical traces;3072 actual events;96 frozen pair contexts;480 control cases;192 declared F/R protocols;98304 exact marked paths/direction;786432 samples/direction;independent software metrology.
885 distinct plot pairs (+4);121/121 mapped;109/121 corrected;109 scoped claims (+3);4 original OPEN,2 negative dispositions,12 residual; original final physical certification0.
13 nodes with evidence (1 scope-complete,7 scoped,5 partial). Q06/Q19/Q20: identical visible work law, distinct reservoir heat and entropy; software calibration only; native physical transducer and reverse remain missing. R122 independent measurement intake or critical pivot.
Previous plan follows.

"""
pt=ptr.with_name(ptr.name+'.tmp121');pt.write_text(content+before.read_text());fsync(pt);os.replace(pt,ptr);dirsync(B)
assert ptr.read_text().startswith('# MQFT current entry: RESTORE121 ')
print('BACKUP',json.dumps(receipt),flush=True)
print('CLEANUP',json.dumps(cleanup),flush=True)
print('POINTER',ptr.read_text().splitlines()[0],flush=True)
