"""Verified RESTORE134 incremental preservation and exact duplicate cleanup."""
from pathlib import Path
import hashlib,json,zipfile,subprocess,os
S=Path(__file__).resolve().parent;B=S.parent;O=B/'mqft_restore133_20261130';P=B/'mqft_restore39_20261125/repo'
D=Path('/home/cosmosapjw/Dropbox/personal_projects/mqft_backups')
PARENT='036ab1b08c86f2a204c5550b5272e243c83777cf'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def identity(p):
 q=Path(p).stat();return [q.st_dev,q.st_ino,q.st_size,q.st_mtime_ns]
def fsync(p):
 with Path(p).open('rb') as f:os.fsync(f.fileno())
def dirsync(p):
 fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY)
 try:os.fsync(fd)
 finally:os.close(fd)
def write(p,x):
 p=Path(p);t=p.with_name(p.name+'.tmp134')
 t.write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n');fsync(t);os.replace(t,p);dirsync(p.parent)
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
def member(z,k):
 h=hashlib.sha256();n=0
 with z.open(k) as f:
  for c in iter(lambda:f.read(8<<20),b''):h.update(c);n+=len(c)
 return h.hexdigest(),n
pub=read(S/'PUBLICATION_RECEIPT.json');reg=read(S/'REGISTRATION.json');prior=read(O/'BACKUP_RECEIPT.json')
m=read(S/'RUN_MANIFEST134.json');pv=read(S/'PRIOR_SNAPSHOT_VERIFY134.json');PV_SHA=sha(S/'PRIOR_SNAPSHOT_VERIFY134.json')
assert S.name=='mqft_restore134_20261130'
assert pub['parent']==reg['parent']==prior['repo_commit']==PARENT
assert git('rev-parse','HEAD')==pub['commit']==git('ls-remote','origin','refs/heads/main').split()[0]
assert not git('status','--porcelain')
assert sha(S/'DAG.json')==pub['dag_sha256']==sha(P/'docs/DAG.json')
assert m['files']['backup134.py']==sha(Path(__file__))
assert all(sha(S/k)==h for k,h in m['files'].items())
assert pub['prior_verification_sha256']==PV_SHA
assert read(S/'RELEASE_VERIFY134.json')['status']=='PASS'
ext=read(S/'RESTORE_EXTENSION134.json')
assert ext['status']=='PASS' and ext['commit']==pub['commit']
old=D/'MQFT_RESTORE133_COMPLETE_20261130';new=D/'MQFT_RESTORE134_COMPLETE_20261130';tmp=D/(new.name+'.part')
assert not new.exists() and not tmp.exists()
assert prior['snapshot_dirs']==[str(old)] and pv['root']==str(old)
assert pv['status']=='PASS' and pv['component_count']==len(pv['components'])
assert sha(old/'MANIFEST.json')==pv['manifest_sha256']==prior['manifest_sha256']
assert pv['archive_bytes']==prior['bytes_per_snapshot_components']
def check_prior(root):
 for rel,v in pv['components'].items():
  f=root/rel
  assert f.is_file() and not f.is_symlink() and identity(f)==v['identity'],rel
 assert sha(root/'MANIFEST.json')==pv['manifest_sha256']
check_prior(old)
bundle=S/'MQFT_RESTORE134_INCREMENTAL.git.bundle'
assert bundle.is_file() and not bundle.is_symlink() and sha(bundle)==pub['git_bundle_sha256']
ptr=B/'CURRENT_RESEARCH_PLAN.md';before=S/'CURRENT_RESEARCH_PLAN_before.md'
assert ptr.read_text().startswith('# MQFT current entry: RESTORE133 ') and not before.exists()
before.write_bytes(ptr.read_bytes());fsync(before);dirsync(S)
entries={}
def add(p,k):
 assert p.is_file() and not p.is_symlink() and k not in entries
 ident=identity(p);h=sha(p);assert identity(p)==ident
 entries[k]={'path':p,'sha256':h,'bytes':ident[2],'identity':ident}
excluded={'BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json','CLOSEOUT134.json','backup134.log','publish134.log'}
for p in sorted(S.rglob('*')):
 if p.is_file() and '__pycache__' not in p.parts and p.name not in excluded and not p.name.endswith(('.part','.tmp','.tmp134')):
  add(p,S.name+'/'+p.relative_to(S).as_posix())
for f in ('BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json','PUBLICATION_RECEIPT.json','CLOSEOUT133.json'):
 add(O/f,'prior_receipts/R133/'+f)
dm={'schema':'mqft_stage_delta_v2','stage':S.name,'commit':pub['commit'],'prior_snapshot_manifest_sha256':prior['manifest_sha256'],'prior_verification_receipt_sha256':PV_SHA,'entries':{k:{a:v[a] for a in ('sha256','bytes')} for k,v in entries.items()},'git_restore':{'incremental_bundle':S.name+'/'+bundle.name,'required_parent':PARENT},'recovery_verified_before_backup':'Full R133 tracked repository restored from backup plus current R134 bundle extension; selected science/canonical assets and documented R133 replay verified.'}
tmp.mkdir();dn='MQFT_RESTORE134_DELTA_20261130.zip';delta=tmp/dn
with zipfile.ZipFile(delta,'x',allowZip64=True) as z:
 for k,v in entries.items():
  p=v['path'];typ=zipfile.ZIP_STORED if p.suffix.lower() in ('.zip','.png','.pdf','.gif','.npz','.bundle','.gz') else zipfile.ZIP_DEFLATED
  z.write(p,k,compress_type=typ,compresslevel=3 if typ==zipfile.ZIP_DEFLATED else None)
 z.writestr('MANIFEST.json',json.dumps(dm,indent=2,sort_keys=True,ensure_ascii=False),compress_type=zipfile.ZIP_DEFLATED)
fsync(delta)
with zipfile.ZipFile(delta) as z:
 assert len(z.namelist())==len(set(z.namelist()))==len(entries)+1
 assert set(z.namelist())==set(entries)|{'MANIFEST.json'} and json.loads(z.read('MANIFEST.json'))==dm
 for k,v in entries.items():assert member(z,k)==(v['sha256'],v['bytes']) and identity(v['path'])==v['identity'],k
digest=sha(delta);size=delta.stat().st_size
bm={'schema':'mqft_verified_incremental_snapshot_v2','stage':S.name,'commit':pub['commit'],'dag_sha256':pub['dag_sha256'],'components':[{'role':'immutable_predecessor_snapshot','kind':'snapshot_directory','relative_path':'prior_snapshot','manifest_sha256':prior['manifest_sha256'],'component_bytes':prior['bytes_per_snapshot_components']},{'role':'new_stage_delta','kind':'zip_archive','relative_path':dn,'bytes':size,'sha256':digest,'entries':len(entries)}],'restore':'Restore predecessor chain as required, then extract R134 delta; incremental bundle requires R133 history. Full current Git recovery and selected science replay were tested; all nested historical archives were not expanded.','backup_policy':'DROPBOX_ONLY','restore_validation_receipt_sha256':sha(S/'RESTORE134.json'),'restore_extension_receipt_sha256':sha(S/'RESTORE_EXTENSION134.json')}
write(tmp/'MANIFEST.json',bm)
(tmp/'RESTORE.md').write_text('# RESTORE134 scoped closure snapshot\nVerify the recursive manifest chain and ZIP hashes. Restore the R117 full Git bundle and R118–R134 incremental bundles (or any verified applicable ancestor), then restore selected scientific payloads with their recorded SHA256. See the retained R134 restore134.py and RESTORE134.json for executed commands and exact scope. The original criteria and all prior archives are retained. Dropbox cloud synchronization is not separately verified. Extraction of every nested historical ZIP is not claimed.\n')
fsync(tmp/'RESTORE.md');dirsync(tmp);assert old.stat().st_dev==tmp.stat().st_dev
check_prior(old)
try:
 os.rename(old,tmp/'prior_snapshot');dirsync(tmp)
 os.rename(tmp,new);dirsync(D)
 check_prior(new/'prior_snapshot')
 assert sha(new/dn)==digest and read(new/'MANIFEST.json')==bm
except Exception:
 for root in (new,tmp):
  q=root/'prior_snapshot'
  if q.exists() and not old.exists():os.rename(q,old);dirsync(D)
 raise
mh=sha(new/'MANIFEST.json')
receipt={'status':'VERIFIED_DROPBOX_ONLY_SNAPSHOT','snapshot_dirs':[str(new)],'manifest_sha256':mh,'components':bm['components'],'bytes_per_snapshot_components':prior['bytes_per_snapshot_components']+size,'delta_manifest_entries':len(entries),'repo_commit':pub['commit'],'dag_sha256':pub['dag_sha256'],'prior_component_identity_count':len(pv['components']),'prior_verification_receipt_sha256':PV_SHA,'prior_components_verified_before_atomic_relocation':True,'delta_verification':'Every member SHA256 and byte length verified against source identity; post-relocation ZIP SHA256 matched.','prior_verification_scope':'All predecessor directory manifests and ZIP hashes checked once; registered file identities preserved across atomic relocation.','cloud_sync':'not separately verified','recovery_scope':'Full Git history/tracked tree through R134 and selected canonical/science payloads; actual documented R133 audit replay.','full_nested_historical_archive_extraction':'not run','restore_receipt_sha256':sha(S/'RESTORE134.json'),'extension_receipt_sha256':sha(S/'RESTORE_EXTENSION134.json')}
for p in (S/'BACKUP_RECEIPT.json',D/'RESTORE134_BACKUP_RECEIPT.json'):write(p,receipt)
removed=[]
with zipfile.ZipFile(new/dn) as z:
 k=S.name+'/'+bundle.name;v=entries[k]
 assert identity(bundle)==v['identity'] and sha(bundle)==v['sha256'] and member(z,k)==(v['sha256'],v['bytes'])
 bundle.unlink();dirsync(S);removed.append({'path':str(bundle),'member':k,'sha256':v['sha256'],'bytes':v['bytes']})
cleanup={'status':'PASS_SCOPE_LIMITED','removed_exact_duplicate_archives':removed,'bytes_removed':sum(v['bytes'] for v in removed),'predecessor_relocated_to':str(new/'prior_snapshot'),'prior_snapshot_preserved':True,'other_history_untouched':True,'verified_backup_manifest_sha256':mh,'temporary_restore_worktree':'retained pending optional verified temporary duplicate cleanup'}
for p in (S/'CLEANUP_RECEIPT.json',D/'RESTORE134_CLEANUP_RECEIPT.json'):write(p,cleanup)
assert ptr.read_bytes()==before.read_bytes()
content=f"""# MQFT current entry: RESTORE134 (2026-11-30 KST)
Status: corrected original-output phase closed; original physical research routes remain open.
Repository: https://github.com/cosmosapjw-quantum/mcts_project
main commit: {pub['commit']}
Scientific SSOT: RESTORE69 + immutable R130 HARNESS_CORRECTION. Execution parent: R133 {PARENT}.
Canonical atlas: {S.name}/deliverable/index.html
Results: {S.name}/RESULTS_KO.md
Scientific synthesis and reopen conditions: {S.name}/SCIENTIFIC_CLOSURE_KO.md
DAG: {S.name}/DAG.json (sha256 {pub['dag_sha256']}); active entry null; no automatic next stage.
Progress: {S.name}/PROGRESS134.json
121/121 corrected scoped original artifacts; 138 retained accepted scoped claims; 932 cumulative scientific PNG/PDF pairs (1864 files); 96936 cumulative native histories.
13 nodes retain evidence (1 complete within scope, 7 scoped, 5 partial); 12 physical obligations, 4 overlapping OPEN claims, 2 prior scoped negative dispositions; final original physical certifications 0.
No new science plots, claims, animations or native histories in this closure.
Restoration: {S.name}/RESTORE134.json and RESTORE_EXTENSION134.json; actual backup-only Git recovery, selected science/canonical assets and documented R133 numerical replay.
Verified backup: {new}/MANIFEST.json (sha256 {mh}).
Prior current-pointer history: {S.name}/CURRENT_RESEARCH_PLAN_before.md (preserved verbatim).
"""
pt=ptr.with_name(ptr.name+'.tmp134');pt.write_text(content);fsync(pt);os.replace(pt,ptr);dirsync(B)
assert ptr.read_text().startswith('# MQFT current entry: RESTORE134 ')
print('BACKUP',json.dumps(receipt),flush=True)
print('CLEANUP',json.dumps(cleanup),flush=True)
print('POINTER',ptr.read_text().splitlines()[0],flush=True)
