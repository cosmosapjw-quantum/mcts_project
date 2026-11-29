"""Preserve R114 science; finalize the publication-time mutable-log receipt."""
from base61 import *
import os, shutil, subprocess, zipfile
P=B/'mqft_restore39_20261125/repo'
D=P/'research/restore114'
def git(*a): return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
pub=read(S/'PUBLICATION_RECEIPT.json')
first=pub['commit']
assert first=='f9cbd651573606622bb6eb77d9e9a26722a33a50'
assert git('rev-parse','HEAD')==first==git('ls-remote','origin','refs/heads/main').split()[0]
assert not git('status','--porcelain')
mp=S/'RUN_MANIFEST114.json'; m=read(mp); oldm=sha(mp)
assert oldm==pub['run_manifest_sha256']
bad=[k for k,h in m['files'].items() if sha(S/k)!=h]
assert bad==['publish114_retry.log'],bad
log=S/bad[0]; actual=sha(log); expected=m['files'][bad[0]]
assert expected==hashlib.sha256(b'').hexdigest()
assert sha(D/bad[0])==expected
assert sha(S/'DAG.json')==pub['dag_sha256']==sha(P/'docs/DAG.json')
assert sha(S/'PROGRESS114.json')==pub['progress_sha256']
oldzip=S/'MQFT_RESTORE114_SOURCE.zip'; oldbundle=S/'MQFT_RESTORE114.git.bundle'
assert sha(oldzip)==pub['source_zip_sha256'] and sha(oldbundle)==pub['git_bundle_sha256']
git('bundle','verify',str(oldbundle))
refs=git('bundle','list-heads',str(oldbundle)).splitlines()
# A commit archive is deterministic: verify the first temporary source ZIP is exactly regenerable.
p=subprocess.Popen(['git','-C',str(P),'archive','--format=zip',first],stdout=subprocess.PIPE)
h=hashlib.sha256()
for block in iter(lambda:p.stdout.read(4<<20),b''): h.update(block)
assert p.wait()==0 and h.hexdigest()==pub['source_zip_sha256']
for a,b in [('RUN_MANIFEST114.json','RUN_MANIFEST114_before_log_correction.json'),('PUBLICATION_RECEIPT.json','PUBLICATION_RECEIPT114_before_log_correction.json')]:
 assert not (S/b).exists();shutil.copy2(S/a,S/b)
(S/'logs').mkdir(exist_ok=True)
final_log=S/'logs/publication_attempt114.log'
assert not final_log.exists();log.rename(final_log);assert sha(final_log)==actual
# Preserve the failed backup assertion as a completed diagnostic, not a live manifest log.
if (S/'backup114.log').is_file():
 q=S/'logs/backup_initial_failure114.log';assert not q.exists();(S/'backup114.log').rename(q)
# Exclude any live retry log in future scratch runs.
script=S/'publish114.py'
t=script.read_text()
old="and not x.name.endswith('.part') and x.name not in"
new="and not x.name.endswith('.part') and not (x.name.startswith('publish114') and x.name.endswith('.log')) and x.name not in"
assert t.count(old)==1;script.write_text(t.replace(old,new))
note=dict(status='PROVENANCE_CORRECTION_ONLY',first_commit=first,original_manifest_sha256=oldm,original_retry_log_sha256=expected,final_retry_log_sha256=actual,final_retry_log='logs/publication_attempt114.log',mismatched_files=bad,scientific_results_unchanged=True,dag_sha256=pub['dag_sha256'],progress_sha256=pub['progress_sha256'],first_archive_reproduced_byte_exact=True,first_bundle_refs=refs,first_source_zip_sha256=pub['source_zip_sha256'],first_git_bundle_sha256=pub['git_bundle_sha256'],scope='One running publication retry log had been hashed before completion. Preserve original receipts and complete log; no scientific output changed. Supersede temporary archives only after regenerated final archives and ancestor/ref coverage verified.')
dump(S/'PUBLICATION_LOG_CORRECTION114.json',note)
del m['files']['publish114_retry.log']
extra=['RUN_MANIFEST114_before_log_correction.json','PUBLICATION_RECEIPT114_before_log_correction.json','logs/publication_attempt114.log','PUBLICATION_LOG_CORRECTION114.json','correct_publication114.py','publish114.py']
if (S/'logs/backup_initial_failure114.log').exists():extra.append('logs/backup_initial_failure114.log')
for k in extra:m['files'][k]=sha(S/k)
m['publication_log_correction']='PUBLICATION_LOG_CORRECTION114.json'
dump(mp,m)
assert all(sha(S/k)==v for k,v in m['files'].items())
git('rm','research/restore114/publish114_retry.log')
for k in extra+['RUN_MANIFEST114.json']:
 q=D/k;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/k,q)
git('add','research/restore114')
git('diff','--cached','--check','--','.',':(exclude)research/restore114/logs')
git('commit','-m','RESTORE114: finalize publication log provenance')
commit=git('rev-parse','HEAD')
assert git('rev-parse','HEAD^')==first and not git('status','--porcelain')
git('push','origin','main')
assert git('ls-remote','origin','refs/heads/main').split()[0]==commit
print('CORRECTION_PUSH_VERIFIED',commit,flush=True)
zp=oldzip.with_name(oldzip.name+'.part');bp=oldbundle.with_name(oldbundle.name+'.part')
assert not zp.exists() and not bp.exists()
git('bundle','create',str(bp),'--all')
git('bundle','verify',str(bp))
newrefs=dict((k,v) for v,k in (l.split() for l in git('bundle','list-heads',str(bp)).splitlines()))
for l in refs:
 v,k=l.split()
 if k in newrefs:
  git('merge-base','--is-ancestor',v,newrefs[k])
 else:
  git('merge-base','--is-ancestor',v,commit)
assert newrefs['refs/heads/main']==commit
git('archive','--format=zip','--output='+str(zp),'HEAD')
with zipfile.ZipFile(zp) as z:
 assert hashlib.sha256(z.read('research/restore114/RUN_MANIFEST114.json')).hexdigest()==sha(mp)
 assert hashlib.sha256(z.read('research/restore114/logs/publication_attempt114.log')).hexdigest()==actual
 assert hashlib.sha256(z.read('docs/DAG.json')).hexdigest()==pub['dag_sha256']
zsha=sha(zp);bsha=sha(bp)
assert sha(oldzip)==pub['source_zip_sha256'] and sha(oldbundle)==pub['git_bundle_sha256']
os.replace(zp,oldzip);os.replace(bp,oldbundle)
assert sha(oldzip)==zsha and sha(oldbundle)==bsha
pub.update(commit=commit,remote_main=commit,tree=git('rev-parse','HEAD^{tree}'),commit_parent=first,run_manifest_sha256=sha(mp),source_zip_sha256=zsha,git_bundle_sha256=bsha,publication_log_correction_sha256=sha(S/'PUBLICATION_LOG_CORRECTION114.json'),clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub)
assert all(sha(S/k)==v for k,v in m['files'].items()) and not git('status','--porcelain')
print('FINAL_PUBLICATION',pub,flush=True)
