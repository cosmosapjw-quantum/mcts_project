from pathlib import Path
import hashlib,json,shutil,zipfile,subprocess,csv
S=Path(__file__).resolve().parent;B=S.parent;O=B/'mqft_restore128_20261130';A=B/'mqft_restore69_20261126';P=B/'mqft_restore39_20261125/repo'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for c in iter(lambda:f.read(8<<20),b''):h.update(c)
 return h.hexdigest()
read=lambda p:json.loads(Path(p).read_text())
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n')
git=lambda *a:subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
parent='83d9e5ba73a2ef8071ec9881ab57f965624aa7b9';assert git('rev-parse','HEAD')==parent==git('ls-remote','origin','refs/heads/main').split()[0] and not git('status','--porcelain')
auth=read(O/'REGISTRATION.json')['authority_hashes']
for f,h in auth.items():assert sha(A/f)==sha(O/f)==h;shutil.copy2(A/f,S/f)
orig=read(O/'ORIGINAL_SOURCE128.json')
for x in orig['archives'].values():assert sha(x['path'])==x['sha256']
critical=['L07','L17','L28','Q14','Q15','Q31']
acc={x['id']:x for x in read(B/'mqft_restore79_20261127/ITEM_ACCEPTANCE79.json')['items']}
source_spans=[]
for x in orig['items']:
 with zipfile.ZipFile(orig['archives'][x['archive']]['path']) as z:b=z.read(x['member'])
 assert hashlib.sha256(b).hexdigest()==x['member_sha']
 if x['id'] in critical:
  a=acc[x['id']]['original_source'];l,h=x['source_lines'];assert (l,h)==(a['start'],a['end'])
  v='\n'.join(b.decode().splitlines()[l-1:h]);hs=hashlib.sha256(v.encode()).hexdigest();assert hs==a['span_sha'] and a['member_sha']==x['member_sha']
  dst=S/'source_spans'/f"{x['id']}.txt";dst.write_text(v)
  source_spans.append(dict(id=x['id'],member=x['member'],lines=[l,h],member_sha=x['member_sha'],span_sha=hs,file=str(dst.relative_to(S)),acceptance=acc[x['id']]['final_acceptance'],disposition=acc[x['id']]['claim_disposition']))
with zipfile.ZipFile(orig['archives']['mcts_study.zip']['path']) as z:
 for x in orig['study']:assert hashlib.sha256(z.read(x['member'])).hexdigest()==x['sha256']
 guide_spans=[]
 for name,l,h in [('mcts_study/v3.0/qft-mcts-statistical.md',265,279),('mcts_study/v2.0/qft-mcts-math-foundations-v2.md',438,446),('mcts_study/v5.0/COMPREHENSIVE_PLOT_DOCUMENTATION.md',353,410)]:
  b=z.read(name);v='\n'.join(b.decode().splitlines()[l-1:h]);dst=S/'source_spans'/f'guide_{len(guide_spans)}.txt';dst.write_text(v)
  guide_spans.append(dict(member=name,lines=[l,h],member_sha=hashlib.sha256(b).hexdigest(),span_sha=sha(dst),file=str(dst.relative_to(S))))
shutil.copy2(O/'ORIGINAL_SOURCE128.json',S/'ORIGINAL_SOURCE129.json')
dump(S/'SOURCE_CROSSWALK129.json',dict(items=source_spans,guide_spans=guide_spans,scope='Exact source span SHA matches R79 acceptance. R128 excerpt_sha uses separate convention; not overwritten.'))
src={};receipts=[]
def add(p):src[str(p.relative_to(B))]=sha(p)
def pin(stage,*files):
 dirs=list(B.glob(f'mqft_restore{stage}_20*'));assert len(dirs)==1,dirs
 d=dirs[0];m=d/f'RUN_MANIFEST{stage}.json';add(m);data=read(m)
 for f in files:
  p=d/f;h=sha(p);assert data['files'][f]==h,(p,data['files'].get(f),h)
  src[str(p.relative_to(B))]=h;receipts.append(dict(stage=stage,path=str(p.relative_to(B)),sha256=h,manifest=str(m.relative_to(B)),manifest_sha256=sha(m)))
pin(76,'CRITICAL76.json','THEORY.md','ORIGINAL_CLAIM_AUDIT76.json')
pin(79,'ITEM_ACCEPTANCE79.json')
pin(87,'CRITICAL87.json','THEORY.md')
pin(99,'FITS99.json','SCALE99.json','THEORY.md')
pin(106,'PHASE106.json','PHASE106.npz','phase106.py','THEORY.md')
pin(116,'SUMMARY116.json','FINITE_SIZE116.json','THEORY.md')
pin(122,'NATIVE_PATHS122.csv','NATIVE_WAVES122.csv','REGISTRATION.json','THEORY.md')
pin(125,'WAVE_CASES125.csv','THEORY.md')
pin(126,'SPATIAL_COV126.csv','SPATIAL_RESPONSE126.csv','THEORY.md')
pin(127,'PULSE_RESPONSE127.csv','EVALUATION127.json','UNIFORM127.json','THEORY.md')
pin(128,'EVALUATION128.json','THEORY.md','GEOMETRY_CONTRAST128.csv','FIELD_RINGS128.csv','DRIFT_WATCHDOG.md','DAG.json','NEXT_DYNAMICS.md','PROGRESS128.json','CONVERGENCE128.json','SCIENCE_OBLIGATIONS128.json','PLOT_INVENTORY128.csv')
add(O/'CLOSEOUT128.json')
dump(S/'INPUT_RECEIPTS129.json',dict(status='PINNED_PUBLISHED_DERIVED_ARTIFACTS',files=receipts,scope='Prior immutable manifests, source data are derived verified tables, not independent new experiments.'))
reg=dict(stage=129,authority='RESTORE69',parent=parent,parent_dag_sha=sha(O/'DAG.json'),authority_hashes=auth,source_hashes=src,contract_sha=sha(S/'THEORY_REGISTERED129.md'),original_source_sha=sha(S/'ORIGINAL_SOURCE129.json'),crosswalk_sha=sha(S/'SOURCE_CROSSWALK129.json'),input_receipts_sha=sha(S/'INPUT_RECEIPTS129.json'),critical=critical,selected_rho=[.25,.5,.75],native_subagent='NOT_RUN',new_native_histories=0,original_accepted_before=109,reference=dict(nu=.63002,nu_error=.00010,eta=.03627,eta_error=.00010,doi='10.1103/PhysRevB.82.174433',publication_date='2010-11-23',check2021=dict(nu=.62998,eta=.036284,doi='10.1103/PhysRevB.104.014426'),scispace='https://scispace.com/papers/a-finite-size-scaling-study-of-lattice-models-in-the-three-b3aosc3kvi1x',scope='Primary abstract; derived exponents via standard scaling relations, not MCTS measurements.'))
assert reg['parent_dag_sha']=='91208f156dbf30b3ad0dbf36c1d719f618dbd3637d1eecefa66d6529ed50d6f3'
dump(S/'REGISTRATION.json',reg)
v=(O/'verify_prior128.py').read_text().replace('MQFT_RESTORE127_COMPLETE_20261130','MQFT_RESTORE128_COMPLETE_20261130').replace('aac8faad26a6a0fa564a9f68248b706ee8bc83a09535ccdb1ef4828771079990','4ad1e5f1ed00086efc3239c3b10cf8ca92bcc3f5cea55b2896605f5bf4684a9c').replace('PRIOR_SNAPSHOT_VERIFY128','PRIOR_SNAPSHOT_VERIFY129')
(S/'verify_prior129.py').write_text(v)
print('REGISTERED',len(receipts),len(src),reg['contract_sha'],flush=True)
