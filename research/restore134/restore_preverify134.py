"""R134 backup-chain preverification; read-only on the retained snapshot."""
from pathlib import Path
import hashlib,json,time,os
S=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('MQFT_RESTORE134_BASE_SNAPSHOT','/home/cosmosapjw/Dropbox/personal_projects/mqft_backups/MQFT_RESTORE133_COMPLETE_20261130')).resolve()
EXPECTED='334a9e8bbd4ac492878c59ac4baaa6a80d518a3cc93117cb2eb664d20ef1e005'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(8<<20),b''):h.update(c)
 return h.hexdigest()
def identity(p):
 t=p.stat();return[t.st_dev,t.st_ino,t.st_size,t.st_mtime_ns]
def safe(base,rel):
 q=Path(rel)
 assert not q.is_absolute() and '..' not in q.parts
 p=base/q
 assert p.resolve().is_relative_to(ROOT.resolve()) and not p.is_symlink()
 return p
out={}
def walk(p,expected):
 m=p/'MANIFEST.json';before=identity(m)
 assert not p.is_symlink() and sha(m)==expected
 j=json.loads(m.read_text())
 for c in j['components']:
  q=safe(p,c['relative_path'])
  if c.get('kind','zip_archive')=='snapshot_directory':
   walk(q,c['manifest_sha256'])
  else:
   i=identity(q)
   assert q.is_file() and q.stat().st_size==c['bytes']
   assert sha(q)==c['sha256'] and identity(q)==i
   out[q.relative_to(ROOT).as_posix()]={'identity':i,'sha256':c['sha256']}
   print('VERIFIED',q.name,i[2],flush=True)
 assert identity(m)==before
 out[m.relative_to(ROOT).as_posix()]={'identity':before,'sha256':expected}
def main():
 st=time.monotonic()
 assert sha(S/'REGISTRATION.json')=='6a956436bb6e6497a75971e8cb253d140f34d1daf138454e2e13cfdee7ea099e'
 walk(ROOT,EXPECTED)
 actual={p.relative_to(ROOT).as_posix()for p in ROOT.rglob('*')if p.is_file() and (p.name=='MANIFEST.json' or p.suffix=='.zip')}
 assert set(out)==actual
 receipt={'status':'PASS','root':str(ROOT),'manifest_sha256':EXPECTED,'components':out,'component_count':len(out),'zip_archives':sum(k.endswith('.zip')for k in out),'directory_manifests':sum(k.endswith('MANIFEST.json')for k in out),'archive_bytes':sum(v['identity'][2]for k,v in out.items()if k.endswith('.zip')),'seconds':time.monotonic()-st,'identity_type':'BYTE_IDENTITY','scope':'All actual snapshot-directory manifests and all directly retained ZIP byte payloads; archive member extraction and scientific replay recorded separately.'}
 (S/'PRIOR_SNAPSHOT_VERIFY134.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
 print('PASS PRIOR',receipt['component_count'],receipt['archive_bytes'],receipt['seconds'],flush=True)
if __name__=='__main__':main()
