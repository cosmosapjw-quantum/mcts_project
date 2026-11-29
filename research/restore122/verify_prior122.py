from pathlib import Path
import hashlib,json,time
S=Path(__file__).resolve().parent;B=S.parent;D=Path.home()/'Dropbox/personal_projects/mqft_backups'
root=D/'MQFT_RESTORE121_COMPLETE_20261130'
expected='442d1f7fe32893f48fde5959e79ffda893724b3cef255c7e1ef2f469ea5f2d33'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(8<<20),b''):h.update(x)
 return h.hexdigest()
def identity(p):
 s=p.stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]
out={}
def walk(p,expected):
 m=p/'MANIFEST.json';assert not p.is_symlink() and sha(m)==expected
 for c in json.loads(m.read_text())['components']:
  q=p/c['relative_path'];assert not q.is_symlink()
  if c.get('kind','zip_archive')=='snapshot_directory':walk(q,c['manifest_sha256'])
  else:
   i=identity(q);assert q.stat().st_size==c['bytes'] and sha(q)==c['sha256'] and identity(q)==i
   out[q.relative_to(root).as_posix()]={'identity':i,'sha256':c['sha256']}
   print('VERIFIED',q.name,i[2],flush=True)
 out[m.relative_to(root).as_posix()]={'identity':identity(m),'sha256':expected}
t=time.monotonic();walk(root,expected)
(S/'PRIOR_SNAPSHOT_VERIFY122.json').write_text(json.dumps({'status':'PASS','root':str(root),'manifest_sha256':expected,'components':out,'seconds':time.monotonic()-t},indent=2))
print('PASS PRIOR',len(out),time.monotonic()-t,flush=True)
