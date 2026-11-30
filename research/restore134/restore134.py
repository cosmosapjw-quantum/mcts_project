"""Backup-only R134 recovery and documented R133 scientific replay.
Usage:
  python3 restore134.py core
  python3 restore134.py assets /absolute/path/atlas_sources134.json
  python3 restore134.py extend /absolute/path/R134.bundle COMMIT TREE
Only the separate drill directory and this stage's restore receipts are written.
"""
from pathlib import Path
import os,sys,json,hashlib,time,subprocess,zipfile,shutil,re,platform
S=Path(__file__).resolve().parent
B=S.parent
ROOT=Path(os.environ.get('MQFT_RESTORE134_BASE_SNAPSHOT','/home/cosmosapjw/Dropbox/personal_projects/mqft_backups/MQFT_RESTORE133_COMPLETE_20261130')).resolve()
DRILL=Path(os.environ.get('MQFT_RESTORE134_DRILL_ROOT',str(B/'mqft_restore134_drill_20261130'))).resolve()
E=DRILL/'evidence'
P=DRILL/'repo'
EXPECTED='036ab1b08c86f2a204c5550b5272e243c83777cf'
TREE='77395647acdb0d747d76e90839eda24436aed5ad'
REGSHA='6a956436bb6e6497a75971e8cb253d140f34d1daf138454e2e13cfdee7ea099e'
CEILING=20*(1<<30)
MIN_FREE=10*(1<<30)
COMMANDS=[]
RESTORED={}
INDEX={}
ARCHIVES=[]
PV=None
ENV=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',GIT_LFS_SKIP_SMUDGE='1')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for c in iter(lambda:f.read(8<<20),b''):h.update(c)
 return h.hexdigest()
def identity(p):
 q=p.stat();return[q.st_dev,q.st_ino,q.st_size,q.st_mtime_ns]
def read(p):return json.loads(Path(p).read_text())
def dump(p,obj):
 p=Path(p);tmp=p.with_name(p.name+'.tmp')
 tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')
 os.replace(tmp,p)
def relsafe(x):
 r=Path(x)
 assert not r.is_absolute() and '..' not in r.parts and str(r) not in ('','.'), x
 return r
def logical_bytes(root):
 return sum(p.stat().st_size for p in root.rglob('*')if p.is_file()and not p.is_symlink())if root.exists()else 0
def guard():
 assert shutil.disk_usage(DRILL.parent).free>MIN_FREE,'free-space reserve'
 n=logical_bytes(DRILL);assert n<=CEILING,('disk ceiling',n)
 return n
def command(argv,cwd=None,timeout=600):
 t=time.monotonic()
 r=subprocess.run(argv,cwd=cwd,env=ENV,capture_output=True,text=True,timeout=timeout)
 rec={'argv':list(map(str,argv)),'cwd':str(cwd or Path.cwd()),'returncode':r.returncode,'seconds':time.monotonic()-t,'stdout':r.stdout[-10000:],'stderr':r.stderr[-10000:]}
 COMMANDS.append(rec)
 print('COMMAND',json.dumps({'argv':rec['argv'],'returncode':r.returncode,'seconds':rec['seconds']}),flush=True)
 assert r.returncode==0,rec
 return r.stdout.strip()
def git(*args):return command(['git','-C',str(P),*map(str,args)])
def load_index():
 global PV,ARCHIVES
 PV=read(S/'PRIOR_SNAPSHOT_VERIFY134.json')
 assert PV['status']=='PASS'and PV['root']==str(ROOT)
 assert sha(ROOT/'MANIFEST.json')==PV['manifest_sha256']
 for rel,v in PV['components'].items():
  p=ROOT/relsafe(rel)
  assert p.is_file()and not p.is_symlink()and identity(p)==v['identity'],rel
  if p.suffix=='.zip':ARCHIVES.append(p)
 for p in ARCHIVES:
  with zipfile.ZipFile(p)as z:
   names=z.namelist();assert len(names)==len(set(names)),p.name
   for name in names:
    if name.endswith('/'):continue
    relsafe(name)
    INDEX.setdefault(name,[]).append(p)
 print('INDEX',len(ARCHIVES),len(INDEX),flush=True)
def transport(target,expected,role,aliases=None):
 rel=relsafe(target);dest=E/rel;dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.exists():
  assert sha(dest)==expected,('existing restored bytes',target)
  if target not in RESTORED:
   choices=[(p,name)for name in [target]+list(aliases or [])for p in INDEX.get(name,[])]
   assert len(choices)==1,('ambiguous retained payload provenance',target)
   p,name=choices[0]
   assert identity(p)==PV['components'][p.relative_to(ROOT).as_posix()]['identity']
   with zipfile.ZipFile(p)as z:
    h=hashlib.sha256()
    with z.open(name)as f:
     for c in iter(lambda:f.read(8<<20),b''):h.update(c)
    assert h.hexdigest()==expected
   RESTORED[target]={'sha256':expected,'bytes':dest.stat().st_size,'role':[role],'archive_relative_snapshot':p.relative_to(ROOT).as_posix(),'archive_sha256':PV['components'][p.relative_to(ROOT).as_posix()]['sha256'],'member':name,'mapping':'IDENTICAL_RELATIVE_PATH'if name==target else('EXPLICIT_PORTABLE_R109_ATLAS_NAMESPACE'if target.startswith('mqft_restore109_20261129/deliverable/')else'EXPLICIT_POSTCOMMIT_RECEIPT_ALIAS'),'source':'Matching prior extraction retained and archived member rehashed'}
  elif role not in RESTORED[target]['role']:RESTORED[target]['role'].append(role)
  return dest
 candidates=[target]+list(aliases or [])
 choices=[(p,name)for name in candidates for p in INDEX.get(name,[])]
 assert choices,('not in backup',target)
 errors=[]
 for p,name in choices:
  before=identity(p);assert before==PV['components'][p.relative_to(ROOT).as_posix()]['identity']
  with zipfile.ZipFile(p)as z:
   zi=z.getinfo(name)
   assert (zi.external_attr>>16)&0o170000 != 0o120000,('symlink archive member',name)
   tmp=dest.with_name(dest.name+'.part');h=hashlib.sha256();n=0
   with z.open(zi)as f,tmp.open('xb')as g:
    for c in iter(lambda:f.read(8<<20),b''):
     n+=len(c);h.update(c);g.write(c)
   assert n==zi.file_size
   if h.hexdigest()!=expected:
    errors.append({'archive':p.name,'member':name,'sha256':h.hexdigest()});tmp.unlink();continue
   os.replace(tmp,dest)
  assert identity(p)==before and sha(dest)==expected
  RESTORED[target]={'sha256':expected,'bytes':n,'role':[role],'archive_relative_snapshot':p.relative_to(ROOT).as_posix(),'archive_sha256':PV['components'][p.relative_to(ROOT).as_posix()]['sha256'],'member':name,'mapping':'IDENTICAL_RELATIVE_PATH'if name==target else('EXPLICIT_PORTABLE_R109_ATLAS_NAMESPACE'if target.startswith('mqft_restore109_20261129/deliverable/')else'EXPLICIT_POSTCOMMIT_RECEIPT_ALIAS')}
  return dest
 raise AssertionError(('no matching archived identity',target,errors))
def manifest(p):
 with zipfile.ZipFile(p)as z:return json.loads(z.read('MANIFEST.json'))
def stage_archive(n):
 found=[p for p in ARCHIVES if re.fullmatch(r'MQFT_RESTORE'+str(n)+r'_DELTA_\d+\.zip',p.name)]
 assert len(found)==1,(n,found)
 return found[0]
def extract_bundle(n):
 a=stage_archive(n);m=manifest(a)
 entries=m['entries']
 names=[k for k in entries if k.endswith('.bundle')]
 assert len(names)==1,(n,names)
 name=names[0];v=entries[name]
 p=transport(name,v['sha256'],'git_bundle')
 assert p.stat().st_size==v['bytes']
 return p,m
def check_tracked_bytes(expected,tree):
 assert git('rev-parse','HEAD')==expected and git('rev-parse','HEAD^{tree}')==tree
 assert git('status','--porcelain')==''
 assert not(P/'.git/objects/info/alternates').exists()
 raw=subprocess.check_output(['git','-C',str(P),'ls-tree','-r','-z','HEAD'])
 checks=[];paths=[];expected_objects=[]
 for record in raw.split(b'\0'):
  if not record:continue
  left,name=record.split(b'\t',1)
  mode,kind,oid=left.decode().split()
  assert kind=='blob'and mode in ('100644','100755'),(mode,kind,name)
  rel=name.decode();f=P/relsafe(rel)
  assert f.is_file()and not f.is_symlink(),rel
  paths.append(str(f));expected_objects.append(oid)
  checks.append({'path':rel,'git_blob':oid,'bytes':f.stat().st_size,'sha256':sha(f)})
 # git hash-object --stdin-paths independently hashes actual working-tree bytes;
 # no path filter is requested, so stored blob identity applies.
 actual=subprocess.run(['git','-C',str(P),'hash-object','--no-filters','--stdin-paths'],input='\n'.join(paths)+'\n',capture_output=True,text=True,env=ENV)
 assert actual.returncode==0 and actual.stdout.splitlines()==expected_objects
 assert git('status','--porcelain')==''
 dump(S/'RESTORE_GIT_BLOBS134.json',{'commit':expected,'tree':tree,'files':checks,'identity_type':'BYTE_IDENTITY_TO_GIT_BLOBS'})
 return {'commit':expected,'tree':tree,'tracked_files':len(checks),'tracked_bytes':sum(x['bytes']for x in checks),'all_worktree_blob_identities_match':True,'object_alternates':False,'clean_worktree':True,'blob_manifest_sha256':sha(S/'RESTORE_GIT_BLOBS134.json')}
def core(resume=False):
 global COMMANDS
 assert sha(S/'REGISTRATION.json')==REGSHA
 if resume:
  assert DRILL.exists() and P.exists() and (S/'RESTORE_COMMANDS_FAILURE134.json').exists() and not (S/'RESTORE134.json').exists()
  COMMANDS=read(S/'RESTORE_COMMANDS_FAILURE134.json')
 else:assert not DRILL.exists(),('existing drill; inspect before any retry',DRILL)
 assert DRILL.parent.is_dir()
 assert shutil.disk_usage(DRILL.parent).free>CEILING+MIN_FREE
 st=time.monotonic();load_index();DRILL.mkdir(exist_ok=resume);E.mkdir(exist_ok=resume)
 bundles=[];last=None
 for n in range(117,134):
  bp,m=extract_bundle(n)
  bundles.append({'stage':n,'path':str(bp.relative_to(DRILL)),'sha256':sha(bp),'target_commit':m['commit'],'required_parent':m.get('git_restore',{}).get('required_parent')})
  with bp.open('rb')as f:
   head=[]
   while True:
    line=f.readline()
    if line in (b'\n',b''):break
    head.append(line.decode().rstrip())
  prerequisites=[line[1:].split()[0]for line in head if line.startswith('-')]
  bundles[-1]['bundle_header_prerequisites']=prerequisites
  if n==117:
   assert prerequisites==[]
   if not resume:command(['git','clone','--no-checkout','--single-branch','--branch','main',str(bp),str(P)])
   git('bundle','verify',str(bp))
   last=m['commit'];assert git('rev-parse','refs/heads/main')==last
  else:
   assert prerequisites==[last],(n,prerequisites,last)
   git('cat-file','-e',last+'^{commit}')
   git('bundle','verify',str(bp))
   git('fetch',str(bp),'refs/heads/main:refs/remotes/recovery/restore'+str(n))
   nxt=git('rev-parse','refs/remotes/recovery/restore'+str(n))
   assert nxt==m['commit']
   git('merge-base','--is-ancestor',last,nxt)
   segment=git('rev-list','--reverse',last+'..'+nxt).splitlines()
   assert segment and segment[-1]==nxt
   bundles[-1]['imported_commits']=segment
   bundles[-1]['imported_commit_count']=len(segment)
   last=nxt
  guard()
 assert last==EXPECTED
 git('checkout','-B','main',EXPECTED)
 git('fsck','--full','--no-reflogs')
 recovered=check_tracked_bytes(EXPECTED,TREE)
 # Restore the complete current stage payload and all explicitly pinned inputs.
 a=stage_archive(133);m=manifest(a)
 for k,v in m['entries'].items():
  if k.startswith('mqft_restore133_20261130/'):transport(k,v['sha256'],'complete_R133_stage_payload')
 rstage=E/'mqft_restore133_20261130'
 reg=read(rstage/'REGISTRATION.json')
 inputs={}
 for k,h in reg['source_hashes'].items():inputs[k]=h
 for z in reg['raw_receipts']:inputs[z['path']]=z['sha256']
 for z in reg['input_receipts']:
  if z['manifest']in inputs:assert inputs[z['manifest']]==z['manifest_sha']
  inputs[z['manifest']]=z['manifest_sha']
 for k,h in inputs.items():
  aliases=['prior_receipts/R132/CLOSEOUT132.json']if k=='mqft_restore132_20261130/CLOSEOUT132.json'else[]
  transport(k,h,'R133_pinned_scientific_input',aliases)
 assert len(inputs)==196
 assert sha(rstage/'RUN_MANIFEST133.json')=='deb0288d17953d404bb0652848e2d7d021bb7b125912c32c5883945d13a9e88f'
 old_audit=(rstage/'AUDIT133.json').read_bytes()
 dump(S/'RESTORE_INPUTS134.json',{'status':'BYTE_IDENTITY_VERIFIED_BEFORE_REPLAY','files':RESTORED})
 before={k:sha(E/k)for k in RESTORED}
 replay_st=time.monotonic()
 result=subprocess.run(['python3','audit133.py'],cwd=rstage,env=ENV,capture_output=True,text=True,timeout=600)
 (S/'restore_audit133.log').write_text(result.stdout+result.stderr)
 COMMANDS.append({'argv':['python3','audit133.py'],'cwd':str(rstage),'environment_overrides':{k:ENV[k]for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','PYTHONDONTWRITEBYTECODE']},'returncode':result.returncode,'seconds':time.monotonic()-replay_st,'log':'restore_audit133.log'})
 if result.returncode!=0:
  (rstage/'AUDIT133.json').write_bytes(old_audit)
  dump(S/'RESTORE_COMMANDS134.json',COMMANDS)
  raise AssertionError(('R133 documented audit failed',result.returncode,result.stderr[-4000:]))
 replay=read(rstage/'AUDIT133.json');original=json.loads(old_audit)
 dump(S/'RESTORE_AUDIT133_REPLAY.json',replay)
 (rstage/'AUDIT133.json').write_bytes(old_audit)
 assert replay['status']==original['status']and replay['counts']==original['counts']and replay['inputs']==original['inputs']
 assert replay['checks'].keys()==original['checks'].keys()
 # Original audit code's individual ck() tolerances execute unmodified.
 # Metadata seconds can differ; no regenerated JSON byte identity is claimed.
 comparison={'status':'PASS','required_identity':'NUMERICAL_IDENTITY_AND_EXACT_INTEGER_COUNTS','same_status':True,'same_counts':True,'same_input_hashes':True,'same_check_keys':True,'max_change_in_reported_residuals':max(abs(replay['checks'][k]-original['checks'][k])for k in original['checks']),'original_audit_sha256':hashlib.sha256(old_audit).hexdigest(),'replayed_audit_sha256':sha(S/'RESTORE_AUDIT133_REPLAY.json'),'acceptance':'All original unmodified numerical assertions passed; exact integer populations and input hashes agree. Timing metadata excluded from scientific identity.','counts':replay['counts'],'run_seconds':COMMANDS[-1]['seconds']}
 after={k:sha(E/k)for k in RESTORED};assert before==after
 dump(S/'RESTORE_REPLAY_COMPARISON134.json',comparison)
 dump(S/'RESTORE_INPUTS134.json',{'status':'BYTE_IDENTITY_VERIFIED_BEFORE_AND_AFTER_REPLAY','files':RESTORED})
 dump(S/'RESTORE_COMMANDS134.json',COMMANDS)
 size=guard()
 receipt={'schema':'mqft_restore_drill134_v1','status':'CORE_PASS_CANONICAL_ASSETS_PENDING','base_snapshot':str(ROOT),'snapshot_manifest_sha256':PV['manifest_sha256'],'preverification_sha256':sha(S/'PRIOR_SNAPSHOT_VERIFY134.json'),'drill_root':str(DRILL),'authority_registration_sha256':REGSHA,'source':'ONLY_VERIFIED_BACKUP_ARCHIVES; no live checkout or network objects borrowed','git':recovered,'bundles':bundles,'scientific_inputs':len(inputs),'restored_unique_files':len(RESTORED),'restored_payload_bytes':sum(v['bytes']for v in RESTORED.values()),'inputs_manifest_sha256':sha(S/'RESTORE_INPUTS134.json'),'replay':comparison,'disk_logical_bytes':size,'disk_ceiling_bytes':CEILING,'disk_free_bytes_after':shutil.disk_usage(DRILL.parent).free,'seconds':time.monotonic()-st,'limitations':{'all_historical_nested_archive_extraction':'NOT_RUN','historical_campaign_reruns':'NOT_RUN; selected documented R133 audit only','Dropbox_cloud_sync':'NOT_SEPARATELY_VERIFIED','physical_certification':'UNCHANGED_NOT_CERTIFIED','fresh_native_engine_build_and_campaign':'NOT_RUN; external NNUE release/model weights are not implied by a Git bundle. Selected R133 audit uses archived raw evidence.'},'skill_context_used':['physmath-research-loop1.3.0/SKILL.md','POLICY_INTEGRATION.md','EVIDENCE_AND_HANDOFF.md','CODING_LOOP.md'],'software':{'python':platform.python_version(),'platform':platform.platform(),'numpy':__import__('numpy').__version__,'scipy':__import__('scipy').__version__,'git':subprocess.check_output(['git','--version'],text=True).strip()}}
 dump(S/'RESTORE134.json',receipt)
 print('CORE_PASS',json.dumps({k:receipt[k]for k in ['status','scientific_inputs','restored_unique_files','disk_logical_bytes','seconds']}),flush=True)
def assets(path):
 global RESTORED
 st=time.monotonic();load_index();prior=read(S/'RESTORE134.json');RESTORED=read(S/'RESTORE_INPUTS134.json')['files']
 source=Path(path);manifest_source=read(source);rows=manifest_source['files'];seen={}
 for z in rows:
  k=z['source_relative_B'];h=z['sha256']
  if k in seen:assert seen[k]==h
  seen[k]=h
  pref='mqft_restore109_20261129/deliverable/'
  if k.startswith('mqft_r116_l37_cumulant_sidecar_20261129/'):
   gp='research/'+k;src=P/relsafe(gp);dest=E/relsafe(k)
   assert src.is_file()and sha(src)==h
   blobrows=read(S/'RESTORE_GIT_BLOBS134.json')['files']
   brow=next(q for q in blobrows if q['path']==gp)
   assert brow['sha256']==h
   dest.parent.mkdir(parents=True,exist_ok=True)
   if not dest.exists():shutil.copyfile(src,dest)
   assert sha(dest)==h
   RESTORED[k]={'sha256':h,'bytes':dest.stat().st_size,'role':['canonical_asset'],'mapping':'EXPLICIT_RECOVERED_GIT_SIDECAR_NAMESPACE','source_kind':'BACKUP_ONLY_RECOVERED_GIT_BLOB','git_commit':EXPECTED,'git_path':gp,'git_blob':brow['git_blob'],'git_restore_receipt':'RESTORE_GIT_BLOBS134.json'}
  else:
   transport(k,h,'canonical_asset',[k[len(pref):]]if k.startswith(pref)else[])
 assert all(sha(E/k)==h for k,h in seen.items())
 countitems=set()
 for z in rows:countitems.update(z.get('items',[]))
 import csv
 with (E/'mqft_restore133_20261130/ORIGINAL_TARGET_CATALOG.csv').open()as f:expected_ids={z['id']for z in csv.DictReader(f)}
 report_ids=set().union(*(set(z.get('items',[]))for z in rows if 'canonical_report'in z.get('roles',[])))
 assert countitems==expected_ids==report_ids
 assert len(expected_ids)==121
 out={'status':'PASS','source_manifest':str(source),'source_manifest_sha256':sha(source),'canonical_rows':len(rows),'unique_canonical_files':len(seen),'canonical_bytes':sum((E/k).stat().st_size for k in seen),'represented_item_ids':sorted(countitems),'item_count':len(countitems),'files':{k:RESTORED[k]for k in seen},'seconds':time.monotonic()-st,'identity_type':'BYTE_IDENTITY','canonical_report_ids':sorted(report_ids),'coverage_matches_original_catalog':True}
 dump(S/'RESTORE_CANONICAL134.json',out)
 dump(S/'RESTORE_INPUTS134.json',{'status':'BYTE_IDENTITY_VERIFIED_AFTER_REPLAY_AND_CANONICAL_EXTRACTION','files':RESTORED})
 prior.update(status='PASS',scope_status='BACKUP_ONLY_GIT_SELECTED_EVIDENCE_AND_REPLAY',canonical={'source_manifest_sha256':sha(source),'unique_files':len(seen),'rows':len(rows),'item_count':len(countitems),'bytes':out['canonical_bytes'],'receipt_sha256':sha(S/'RESTORE_CANONICAL134.json')},restored_unique_files=len(RESTORED),restored_payload_bytes=sum(v['bytes']for v in RESTORED.values()),inputs_manifest_sha256=sha(S/'RESTORE_INPUTS134.json'),disk_logical_bytes=guard(),disk_free_bytes_after=shutil.disk_usage(DRILL.parent).free)
 dump(S/'RESTORE134.json',prior)
 print('CANONICAL_PASS',len(seen),len(countitems),out['canonical_bytes'],flush=True)
def extend(bundle,commit,tree):
 st=time.monotonic();assert P.exists()
 bp=Path(bundle);assert bp.is_file()
 assert git('rev-parse','HEAD')==EXPECTED
 git('bundle','verify',str(bp))
 git('fetch',str(bp),'refs/heads/main:refs/remotes/recovery/restore134')
 assert git('rev-parse','refs/remotes/recovery/restore134')==commit
 git('merge-base','--is-ancestor',EXPECTED,commit)
 imported_commits=git('rev-list','--reverse',EXPECTED+'..'+commit).splitlines()
 assert imported_commits and imported_commits[-1]==commit
 git('checkout','-B','main',commit)
 git('fsck','--full','--no-reflogs')
 # Preserve R133 manifest; new stage's full tracked verification has its own receipt.
 old=(S/'RESTORE_GIT_BLOBS134.json').read_bytes()
 q=check_tracked_bytes(commit,tree)
 (S/'RESTORE_RELEASE_GIT_BLOBS134.json').write_bytes((S/'RESTORE_GIT_BLOBS134.json').read_bytes())
 (S/'RESTORE_GIT_BLOBS134.json').write_bytes(old)
 q['blob_manifest_sha256']=sha(S/'RESTORE_RELEASE_GIT_BLOBS134.json')
 receipt={'status':'PASS','parent':EXPECTED,'commit':commit,'tree':tree,'bundle_sha256':sha(bp),'bundle_bytes':bp.stat().st_size,'source_bundle':str(bp),'git':q,'commands':COMMANDS,'seconds':time.monotonic()-st,'disk_logical_bytes':guard(),'imported_commits':imported_commits,'scope':'Actual R134 incremental application on the previously backup-only recovered R133 tree; all tracked bytes verified. New bundle provenance must be bound to the verified R134 snapshot by publication closeout.'}
 receipt['executed_utility_sha256']=sha(Path(__file__))
 dump(S/'RESTORE_EXTENSION134.json',receipt)
 print('RELEASE_PASS',commit,q['tracked_files'],flush=True)
if __name__=='__main__':
 try:
  if sys.argv[1]=='core':core()
  elif sys.argv[1]=='core-resume':core(resume=True)
  elif sys.argv[1]=='assets':assets(sys.argv[2])
  elif sys.argv[1]=='extend':extend(*sys.argv[2:5])
  else:raise ValueError('mode')
 except Exception:
  if COMMANDS:dump(S/'RESTORE_COMMANDS_FAILURE134.json',COMMANDS)
  raise
