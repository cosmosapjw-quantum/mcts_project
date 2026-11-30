"""Finish verified R134 preservation; remove only the created recovery duplicate."""
from pathlib import Path
import json,hashlib,subprocess,shutil,os,zipfile
S=Path(__file__).resolve().parent;B=S.parent;P=B/'mqft_restore39_20261125/repo';D=Path('/home/cosmosapjw/Dropbox/personal_projects/mqft_backups')
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):
 p=Path(p);t=p.with_name(p.name+'.tmp134');t.write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False)+'\n');os.replace(t,p)
def git(root,*a):return subprocess.check_output(['git','-C',str(root),*a],text=True).strip()
pub=read(S/'PUBLICATION_RECEIPT.json');backup=read(S/'BACKUP_RECEIPT.json');cleanup=read(S/'CLEANUP_RECEIPT.json');ext=read(S/'RESTORE_EXTENSION134.json');summary=read(S/'SUMMARY134.json')
assert git(P,'rev-parse','HEAD')==pub['commit']==git(P,'ls-remote','origin','refs/heads/main').split()[0] and not git(P,'status','--porcelain')
assert ext['status']=='PASS' and ext['commit']==pub['commit']
snap=Path(backup['snapshot_dirs'][0]);assert snap==D/'MQFT_RESTORE134_COMPLETE_20261130'
assert sha(snap/'MANIFEST.json')==backup['manifest_sha256'] and sha(snap/'prior_snapshot/MANIFEST.json')==read(S/'PRIOR_SNAPSHOT_VERIFY134.json')['manifest_sha256']
assert (B/'CURRENT_RESEARCH_PLAN.md').read_text().startswith('# MQFT current entry: RESTORE134 ')
drill=B/'mqft_restore134_drill_20261130'
assert drill==Path(read(S/'RESTORE134.json')['drill_root']) and drill.is_dir() and not drill.is_symlink()
assert {p.name for p in drill.iterdir()}=={'evidence','repo'}
recovered=drill/'repo';evidence=drill/'evidence'
assert git(recovered,'rev-parse','HEAD')==pub['commit'] and git(recovered,'rev-parse','HEAD^{tree}')==pub['tree'] and not git(recovered,'status','--porcelain')
registered=read(S/'RESTORE_INPUTS134.json')['files']
actual={str(p.relative_to(evidence)) for p in evidence.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
assert actual==set(registered),('unregistered restoration files',actual-set(registered),set(registered)-actual)
for rel,v in registered.items():
 f=evidence/rel;assert not f.is_symlink() and f.stat().st_size==v['bytes'] and sha(f)==v['sha256'],rel
tracked=set(subprocess.check_output(['git','-C',str(recovered),'ls-files','-z']).decode().rstrip('\0').split('\0'))
actual_tree={str(p.relative_to(recovered)) for p in recovered.rglob('*') if p.is_file() and '.git' not in p.relative_to(recovered).parts}
assert actual_tree==tracked,('unregistered worktree files',actual_tree-tracked)
assert all(not p.is_symlink() for p in drill.rglob('*'))
logical_bytes=sum(p.stat().st_size for p in drill.rglob('*') if p.is_file())
assert logical_bytes<20*1024**3
# Unique replay outputs and commands are sealed stage artifacts and present in the new delta.
delta=snap/'MQFT_RESTORE134_DELTA_20261130.zip'
with zipfile.ZipFile(delta) as z:
 for f in ['RESTORE134.json','RESTORE_INPUTS134.json','RESTORE_AUDIT133_REPLAY.json','RESTORE_COMMANDS134.json','RESTORE_EXTENSION134.json','RESTORE_RELEASE_GIT_BLOBS134.json']:
  k=S.name+'/'+f
  assert hashlib.sha256(z.read(k)).hexdigest()==sha(S/f),f
shutil.rmtree(drill)
assert not drill.exists()
cleanup['temporary_restore_worktree']={'status':'REMOVED_AFTER_VERIFIED_FINAL_BACKUP','path':str(drill),'logical_bytes_removed':logical_bytes,'rehashed_evidence_files':len(registered),'tracked_git_files':len(tracked),'identity':'Recovered payload SHA256 and exact tracked path set; current commit/tree and clean state matched R134. Generated Git metadata discarded with the explicitly created duplicate workspace.','unique_run_outputs_preserved_in_snapshot':True}
for f in [S/'CLEANUP_RECEIPT.json',D/'RESTORE134_CLEANUP_RECEIPT.json']:dump(f,cleanup)
tops=sorted(p.name for p in D.glob('MQFT_RESTORE*_COMPLETE_*') if p.is_dir() and not p.name.endswith('.part'))
assert tops==[snap.name]
result=dict(summary)
result.update(status='R1_R10_C1_C10_COMPLETED_SCOPED_WITH_VERIFIED_RECOVERY_AND_PRESERVATION',commit=pub['commit'],tree=pub['tree'],clean_worktree=True,remote_main_verified=True,artifact_phase_closed=True,physics_goal_closed=False,current_entry=None,next_stage=None,backup_manifest_sha256=backup['manifest_sha256'],backup_directory=str(snap),backup_component_bytes=backup['bytes_per_snapshot_components'],exact_duplicate_archive_bytes_removed=cleanup['bytes_removed'],temporary_restore_logical_bytes_removed=logical_bytes,temporary_restore_worktree_removed=True,prior_snapshot_chain_preserved=True,top_level_complete_snapshots=tops,current_pointer_verified=True,restored_final_git_files=ext['git']['tracked_files'],restored_final_git_bytes=ext['git']['tracked_bytes'],limitations={'Dropbox_cloud_sync':'not separately verified','all_nested_historical_zip_extraction':'not run','all_historical_science_rerun':'not run; selected R133 audit only','external_NNUE_new_native_campaign':'not run; not needed for selected recovery','original_physical_certifications':0},receipts={f:sha(S/f) for f in ['PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json','RESTORE134.json','RESTORE_EXTENSION134.json','RELEASE_VERIFY134.json']})
for f in [S/'CLOSEOUT134.json',D/'RESTORE134_CLOSEOUT.json']:dump(f,result)
post=snap/'postcommit';assert not post.exists();post.mkdir()
for f in ['PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json','RESTORE_EXTENSION134.json','RELEASE_VERIFY134.json','CLOSEOUT134.json']:shutil.copy2(S/f,post/f)
op={'schema':'mqft_postcommit_operations_v1','base_snapshot_manifest_sha256':backup['manifest_sha256'],'files':{p.name:sha(p) for p in post.iterdir() if p.is_file()},'scope':'Postcommit operations bind publication/recovery/backup/cleanup without self-referential commit or ZIP hashes.'}
dump(post/'OPERATIONS_MANIFEST.json',op)
assert all(sha(post/f)==h for f,h in op['files'].items())
print(json.dumps({'status':result['status'],'commit':pub['commit'],'tree':pub['tree'],'backup_manifest_sha256':backup['manifest_sha256'],'operations_manifest_sha256':sha(post/'OPERATIONS_MANIFEST.json'),'closeout_sha256':sha(S/'CLOSEOUT134.json'),'exact_duplicate_archive_bytes_removed':cleanup['bytes_removed'],'temporary_restore_logical_bytes_removed':logical_bytes,'top_level_complete_snapshots':tops,'final_git_files':ext['git']['tracked_files'],'final_git_bytes':ext['git']['tracked_bytes']},ensure_ascii=False))
