from base61 import *
import time
O=B/'mqft_restore113_20261129';D=Path.home()/'Dropbox/personal_projects/mqft_backups'
oldrec=read(O/'BACKUP_RECEIPT.json');old=D/'MQFT_RESTORE113_COMPLETE_20261129'
assert oldrec['snapshot_dirs']==[str(old)] and sha(old/'MANIFEST.json')==oldrec['manifest_sha256']
def ident(p):
 s=p.stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]
t=time.monotonic();di={}
for p in sorted(old.rglob('*')):
 assert not p.is_symlink()
 if p.is_file():
  i=ident(p);h=sha(p);assert ident(p)==i;di[p.relative_to(old).as_posix()]=[i,h]
def check(root,h):
 assert di[(root/'MANIFEST.json').relative_to(old).as_posix()][1]==h
 for c in read(root/'MANIFEST.json')['components']:
  p=root/c['relative_path'];k=p.relative_to(old).as_posix()
  if c.get('kind')=='snapshot_directory':check(p,c['manifest_sha256'])
  else:assert di[k][1]==c['sha256'] and di[k][0][2]==c['bytes']
check(old,oldrec['manifest_sha256'])
assert all(ident(old/k)==v[0] for k,v in di.items())
dump(S/'PRIOR_SNAPSHOT_VERIFY114.json',dict(status='PASS',snapshot=str(old),manifest_sha256=oldrec['manifest_sha256'],entries=di,seconds=time.monotonic()-t))
print('PRIOR DROPBOX TREE VERIFIED',len(di),flush=True)
