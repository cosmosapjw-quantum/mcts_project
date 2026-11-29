"""Dropbox-only verified snapshot, remove only byte-proven redundant backup copies."""
from base61 import *
import os,shutil,subprocess,zipfile,struct,re,io
P=B/'mqft_restore39_20261125/repo';O=B/'mqft_restore108_20261129';D=Path.home()/'Dropbox/personal_projects/mqft_backups'
release=read(S/'RELEASE_PACKAGE109.json');assert sha(S/release['archive'])==release['sha256'];pub=read(S/'PUBLICATION_RECEIPT.json');oldrec=read(O/'BACKUP_RECEIPT.json');m=read(S/'RUN_MANIFEST109.json')
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
assert git('rev-parse','HEAD')==pub['commit']==git('ls-remote','origin','refs/heads/main').split()[0] and not git('status','--porcelain')
assert sha(S/'DAG.json')==pub['dag_sha256']==sha(P/'docs/DAG.json')
assert all(sha(S/k)==h for k,h in m['files'].items())
assert all(sha(B/k)==h for k,h in m['prior_raw_receipts'].items())
assert all(sha(B/k)==h for k,h in m['inputs'].items())
def fsync(p):
 with p.open('rb') as f:os.fsync(f.fileno())
def syncdir(p):
 fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY)
 try:os.fsync(fd)
 finally:os.close(fd)
def store(p,obj):
 dump(p,obj);fsync(p)
def ident(p):
 s=p.stat();return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns
def tree(root,expected):
 assert root.is_dir() and not root.is_symlink() and sha(root/'MANIFEST.json')==expected
 for c in read(root/'MANIFEST.json')['components']:
  q=root/c['relative_path']
  if c.get('kind')=='snapshot_directory':tree(q,c['manifest_sha256'])
  else:assert q.is_file() and not q.is_symlink() and q.stat().st_size==c['bytes'] and sha(q)==c['sha256']
def file_index(root):
 out={}
 for p in root.rglob('*'):
  assert not p.is_symlink(),str(p)
  if p.is_file():
   i=ident(p);h=sha(p);assert ident(p)==i
   out[p.relative_to(root).as_posix()]=(i,h)
 return out
old=D/'MQFT_RESTORE108_COMPLETE_20261129';new=D/'MQFT_RESTORE109_COMPLETE_20261129';tmp=D/(new.name+'.part')
assert [str(old)]==oldrec['snapshot_dirs'] and not new.exists() and not tmp.exists()
assert sha(old/'MANIFEST.json')==oldrec['manifest_sha256']
di=file_index(old)
def check_index(root,expected):
 key=(root/'MANIFEST.json').relative_to(old).as_posix();assert di[key][1]==expected
 for c in read(root/'MANIFEST.json')['components']:
  p=root/c['relative_path'];k=p.relative_to(old).as_posix()
  if c.get('kind')=='snapshot_directory':check_index(p,c['manifest_sha256'])
  else:assert di[k][1]==c['sha256'] and di[k][0][2]==c['bytes']
check_index(old,oldrec['manifest_sha256'])
print('PRIOR DROPBOX TREE VERIFIED',len(di),flush=True)
tmp.mkdir();entries={}
portable=tmp/release['archive'];shutil.copy2(S/release['archive'],portable);fsync(portable);assert sha(portable)==release['sha256'] and portable.stat().st_size==release['bytes']
def add(p,k):
 assert p.is_file() and not p.is_symlink() and k not in entries
 entries[k]={'path':p,'bytes':p.stat().st_size,'sha256':sha(p)}
for f in ('BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json','PUBLICATION_RECEIPT.json'):add(O/f,'prior_receipts/R108/'+f)
for p in sorted(S.rglob('*')):
 if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts and 'chrome_profile' not in p.parts and 'deliverable' not in p.relative_to(S).parts and p.name!=release['archive'] and not p.name.endswith('.part') and p.name not in ('BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json','backup109.log'):
  add(p,S.name+'/'+p.relative_to(S).as_posix())
dm=dict(schema='mqft_stage_delta_v2',stage=S.name,commit=pub['commit'],prior_snapshot_manifest_sha256=oldrec['manifest_sha256'],entries={k:{a:v[a] for a in ('bytes','sha256')} for k,v in entries.items()})
dn='MQFT_RESTORE109_DELTA_20261129.zip';delta=tmp/dn
with zipfile.ZipFile(delta,'x',allowZip64=True) as z:
 for k,v in entries.items():
  p=v['path'];typ=zipfile.ZIP_STORED if p.suffix in ('.zip','.gz','.png','.pdf','.npz','.bundle','.pt','.bin') else zipfile.ZIP_DEFLATED
  z.write(p,k,compress_type=typ,compresslevel=3 if typ==zipfile.ZIP_DEFLATED else None)
 z.writestr('MANIFEST.json',json.dumps(dm,indent=2,sort_keys=True),compress_type=zipfile.ZIP_DEFLATED)
fsync(delta)
def member_sha(z,k):
 h=hashlib.sha256();n=0
 with z.open(k) as f:
  for chunk in iter(lambda:f.read(4<<20),b''):h.update(chunk);n+=len(chunk)
 return h.hexdigest(),n
with zipfile.ZipFile(delta) as z:
 assert len(z.namelist())==len(set(z.namelist()))==len(entries)+1 and set(z.namelist())==set(entries)|{'MANIFEST.json'} and json.loads(z.read('MANIFEST.json'))==dm
 for k,v in entries.items():assert member_sha(z,k)==(v['sha256'],v['bytes']),k
with zipfile.ZipFile(portable) as z:
 assert len(z.namelist())==len(set(z.namelist()))==release['entries']
 expected={str(p.relative_to(S/'deliverable')) for p in (S/'deliverable').rglob('*') if p.is_file() and '__pycache__' not in p.parts}
 assert set(z.namelist())==expected
 for k in expected:
  p=S/'deliverable'/k;assert member_sha(z,k)==(sha(p),p.stat().st_size),k
 assert member_sha(z,'RELEASE_MANIFEST.json')[0]==release['manifest_sha256']
digest=sha(delta);size=delta.stat().st_size
bm=dict(schema='mqft_verified_incremental_snapshot_v2',stage=S.name,commit=pub['commit'],dag_sha256=pub['dag_sha256'],components=[dict(role='immutable_predecessor_snapshot',kind='snapshot_directory',relative_path='prior_snapshot',manifest_sha256=oldrec['manifest_sha256'],component_bytes=oldrec['bytes_per_snapshot_components']),dict(role='new_stage_delta',kind='zip_archive',relative_path=dn,bytes=size,sha256=digest,entries=len(entries))],restore='Recursively restore prior_snapshot; extract stage delta to scratch root; extract portable research atlas ZIP into '+S.name+'/deliverable. All three components required.',backup_policy='DROPBOX_ONLY')
bm['components'].append(dict(role='portable_research_atlas',kind='zip_archive',relative_path=release['archive'],bytes=release['bytes'],sha256=release['sha256'],entries=release['entries'],restore_relative_directory=S.name+'/deliverable'));store(tmp/'MANIFEST.json',bm);(tmp/'RESTORE.md').write_text('# RESTORE109 Dropbox-only snapshot\nVerify recursively prior_snapshot/MANIFEST.json and all components. Restore prior_snapshot, then extract the new verified delta to same scratch root. Extract MQFT_UPGRADED_RESEARCH_R109_20261129.zip into mqft_restore109_20261129/deliverable. Portable atlas independently fully extracted and verified; full historical snapshot extraction drill not run.\n');fsync(tmp/'RESTORE.md');syncdir(tmp)
assert old.stat().st_dev==tmp.stat().st_dev and all(ident(old/k)==v[0] for k,v in di.items())
try:
 os.rename(old,tmp/'prior_snapshot');syncdir(tmp);os.rename(tmp,new);syncdir(D)
 assert all(ident(new/'prior_snapshot'/k)==v[0] for k,v in di.items()) and sha(new/dn)==digest and sha(new/release['archive'])==release['sha256'] and read(new/'MANIFEST.json')==bm
except Exception:
 for root in (new,tmp):
  q=root/'prior_snapshot'
  if q.exists() and not old.exists():os.rename(q,old);syncdir(D)
 raise
mh=sha(new/'MANIFEST.json')
receipt=dict(status='VERIFIED_DROPBOX_ONLY_SNAPSHOT',snapshot_dirs=[str(new)],manifest_sha256=mh,components=bm['components'],bytes_per_snapshot_components=oldrec['bytes_per_snapshot_components']+size+release['bytes'],portable_release_path=str(new/release['archive']),portable_release_sha256=release['sha256'],portable_release_restore_drill='full extracted verified',delta_manifest_entries=len(entries),repo_commit=pub['commit'],dag_sha256=pub['dag_sha256'],prior_components_verified_before_atomic_relocation=True,delta_verification='all member hashes; post-relocation byte digest',cloud_sync='pending separate daemon query; local Dropbox bytes verified',full_extraction_restore_drill='not run')
for p in (S/'BACKUP_RECEIPT.json',D/'RESTORE109_BACKUP_RECEIPT.json'):store(p,receipt)
print('DROPBOX DELTA VERIFIED',size,digest,len(entries),flush=True)
# Verify transient standalone archive copies against members of the new delta.
candidates=[]
for st in B.glob('mqft_restore*'):
 if not st.is_dir() or st.is_symlink() or not re.fullmatch(r'mqft_restore\d+_\d{8}',st.name):continue
 for p in st.iterdir():
  if p.is_file() and not p.is_symlink() and re.fullmatch(r'MQFT_RESTORE\d+(?:\.git\.bundle|_SOURCE\.zip)',p.name):candidates.append(p)
matches=[];unmatched=[]
with zipfile.ZipFile(new/dn) as z:
 for p in sorted(candidates):
  k=str(p.relative_to(B));i=ident(p);h=sha(p)
  if k in entries and member_sha(z,k)==(h,i[2]):matches.append(dict(path=str(p),member=k,sha256=h,bytes=i[2],identity=list(i)))
  else:unmatched.append(str(p))
p=S/release['archive'];i=ident(p);h=sha(p)
assert h==sha(new/release['archive'])==release['sha256'] and i[2]==release['bytes']
matches.append(dict(path=str(p),member=release['archive'],sha256=h,bytes=i[2],identity=list(i),component='portable_research_atlas'))
assert len(matches)==3 and {Path(x['path']).name for x in matches}=={'MQFT_RESTORE109.git.bundle','MQFT_RESTORE109_SOURCE.zip',release['archive']}
local_complete=[str(p) for p in B.glob('MQFT_RESTORE*_COMPLETE_*') if p.exists()]
plan=dict(status='PREPARED_EXACT_DUPLICATE_REMOVAL',retained_snapshot=str(new),retained_manifest_sha256=mh,standalone_matches=matches,unmatched=unmatched,local_complete_candidates=local_complete,originals_and_active_raw='preserved')
for p in (S/'CLEANUP_RECEIPT.json',D/'RESTORE109_CLEANUP_RECEIPT.json'):store(p,plan)
before=shutil.disk_usage(B).free
for x in matches:
 p=Path(x['path']);assert ident(p)==tuple(x['identity']) and sha(p)==x['sha256'];p.unlink();assert not p.exists();x['status']='REMOVED_VERIFIED_DUPLICATE'
after=shutil.disk_usage(B).free
plan.update(status='DROPBOX_ONLY_DUPLICATES_REMOVED',deleted_standalone=len(matches),deleted_standalone_logical_bytes=sum(x['bytes'] for x in matches),disk_free_before=before,disk_free_after=after,disk_free_delta=after-before)
for p in (S/'CLEANUP_RECEIPT.json',D/'RESTORE109_CLEANUP_RECEIPT.json'):store(p,plan)
# Update current plan only once complete; keep old bytes as history.
p=B/'CURRENT_RESEARCH_PLAN.md';assert p.read_bytes()==(S/'CURRENT_RESEARCH_PLAN_before.md').read_bytes()
head=f"""# MQFT current entry: RESTORE109 (2026-11-29 KST)
Active repository: https://github.com/cosmosapjw-quantum/mcts_project
main commit: {pub['commit']}
Local checkout: {P}
DAG: {S.name}/DAG.json (sha256 {pub['dag_sha256']})
Results: {S.name}/RESULTS_KO.md
Integrated atlas: {S.name}/deliverable/index.html
Portable atlas: {new}/{release['archive']} (sha256 {release['sha256']})
Physics: {S.name}/THEORY.md, BRIDGE109.json, INTEGRATION109.json, CONVERGENCE109.json
Audit: {S.name}/INDEPENDENT109.json
Progress: {S.name}/PROGRESS109.json
Plot inventory: {S.name}/PLOT_INVENTORY109.csv
Original item progress: {S.name}/ORIGINAL_OUTPUT_PROGRESS109.csv
Next: {S.name}/NEXT_DYNAMICS.md
Backup: {new}/MANIFEST.json (sha256 {mh}); verified Dropbox-only snapshot. No redundant local complete backup.
0 fresh fixed-root searches; 93,336 cumulative. 4184 prior raw hashes verified; 5760 declared states, 19008 bipartitions, 36288 tripartitions. No new optimizer/game.
831 distinct plot pairs (+2), no new GIF; portable atlas 161 selected pairs and 9 animations. 121/121 mapped; 105/121 corrected artifacts unchanged; 72 scoped claims (+2), six open; 16 residual; final original science certification 0.
13 nodes with evidence (1 scope-complete,7 scoped,5 partial).
R109 integrated original deliverable completed scoped. Next R110 controlled marked-state closure with explicit candidate state and new falsifier.
Execution storage: archive-only historical data restore via MQFT_EXECUTION_CLEANUP_20261129/restore_archived_data.py; prior cleanup index retained; no rehydration this round.
Prior plan follows.

"""
q=p.with_suffix('.md.part')
with q.open('xb') as f:f.write(head.encode()+p.read_bytes());f.flush();os.fsync(f.fileno())
q.replace(p);syncdir(B)
print('BACKUP',receipt,flush=True);print('CLEANUP', {k:v for k,v in plan.items() if k not in ('local_file_hashes','standalone_matches')},flush=True)
