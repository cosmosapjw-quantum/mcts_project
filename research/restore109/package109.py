from common109 import *
import zipfile,subprocess,shutil
D=S/'deliverable'
def main():
 q=read(S/'INTEGRATION109.json');name='MQFT_UPGRADED_RESEARCH_R109_20261129.zip';p=S/name
 assert not p.exists() and not (D/'RELEASE_MANIFEST.json').exists()
 fs={str(f.relative_to(D)):dict(bytes=f.stat().st_size,sha256=sha(f)) for f in sorted(D.rglob('*')) if f.is_file() and '__pycache__' not in f.parts}
 dump(D/'RELEASE_MANIFEST.json',dict(schema='mqft_portable_research_atlas_v1',authority='RESTORE69',historical_parent='847f622d7d65dba3a492897f7ae15831f132b112',counts=q['counts'],files=fs,scope='Offline viewing and selected evidence, not full raw re-execution.'))
 a=subprocess.check_output(['python3',str(D/'verify_release.py')],text=True);print(a,flush=True)
 v=__import__('json').loads(a);dump(S/'OFFLINE_VERIFY109.json',v)
 with zipfile.ZipFile(p,'x',allowZip64=True) as z:
  for f in sorted(D.rglob('*')):
   if f.is_file() and '__pycache__' not in f.parts:z.write(f,str(f.relative_to(D)),compress_type=zipfile.ZIP_STORED if f.suffix.lower() in ('.png','.pdf','.gif','.npz','.gz') else zipfile.ZIP_DEFLATED,compresslevel=None if f.suffix.lower() in ('.png','.pdf','.gif','.npz','.gz') else 6)
 with zipfile.ZipFile(p) as z:
  assert set(z.namelist())==set(fs)|{'RELEASE_MANIFEST.json'} and len(set(z.namelist()))==len(z.namelist())
  for k in z.namelist():
   f=D/k;h=hashlib.sha256()
   with z.open(k) as a:
    for b in iter(lambda:a.read(4<<20),b''):h.update(b)
   assert h.hexdigest()==sha(f) and z.getinfo(k).file_size==f.stat().st_size,k
 # Full extraction of this standalone result atlas (not full historical backup).
 scratch=S/'release_restore_probe';assert not scratch.exists();scratch.mkdir()
 try:
  with zipfile.ZipFile(p) as z:z.extractall(scratch)
  restored=__import__('json').loads(subprocess.check_output(['python3',str(scratch/'verify_release.py')],text=True));assert restored==v
 finally:shutil.rmtree(scratch)
 dump(S/'RELEASE_PACKAGE109.json',dict(status='VERIFIED_PORTABLE_ATLAS_FULL_EXTRACTION',archive=name,sha256=sha(p),bytes=p.stat().st_size,entries=len(fs)+1,manifest_sha256=sha(D/'RELEASE_MANIFEST.json'),restore_verification=v,scope='Complete portable atlas extraction and offline verification; not full MQFT raw historical snapshot restore.'))
 print('PORTABLE',read(S/'RELEASE_PACKAGE109.json'),flush=True)
if __name__=='__main__':main()
