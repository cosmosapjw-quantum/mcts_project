"""Integrate the completed RESTORE122 cycle and publish its reproducible evidence."""
from pathlib import Path
import csv,json,hashlib,subprocess,shutil,re
S=Path(__file__).resolve().parent
B=S.parent;O=B/'mqft_restore121_20261130';P=B/'mqft_restore39_20261125/repo';A=B/'mqft_restore69_20261126'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(8<<20),b''):h.update(x)
 return h.hexdigest()
read=lambda p:json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n')
def cr(p):
 with p.open() as f:return list(csv.DictReader(f))
def cw(p,r):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(r[0]),lineterminator='\n');w.writeheader();w.writerows(r)
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
reg=read(S/'REGISTRATION.json');q=read(S/'SUMMARY122.json');v=read(S/'C9_AUDIT122.json');pm=read(S/'PLOT_MANIFEST122.json')
parent=reg['parent']
assert parent=='29d2eea8976ff47b4d17efd6d184a44881ca5573'
assert git('rev-parse','HEAD')==parent==git('ls-remote','origin','refs/heads/main').split()[0]
assert not git('status','--porcelain')
assert sha(O/'DAG.json')==reg['parent_dag_sha']==sha(P/'docs/DAG.json')
assert sha(S/'THEORY_REGISTERED122.md')==reg['contract_sha']
assert all(sha(A/f)==sha(O/f)==sha(S/f)==h for f,h in reg['authority_hashes'].items())
assert q['status']=='PASS_SCOPED_CONVERGENCE' and v['status']=='PASS_SCOPED_C9'
assert all(sha(S/k)==h for k,h in {**v['inputs'],**v['additional_inputs']}.items())
assert all(sha(B/k)==h for k,h in reg['source_hashes'].items())
assert len(reg['raw_receipts'])==240 and all(sha(B/r['path'])==r['sha256'] for r in reg['raw_receipts'])
assert pm['count']==4 and pm['status']=='GENERATED_STRUCTURALLY_CHECKED_AND_VISUALLY_REVIEWED'
assert all(sha(S/f)==h for f,h in pm['sources'].items())
assert all(sha(S/f)==h for f,h in q['evidence'].items())
for f in ('THEORY.md','RESULTS_KO.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md','STAGE_LEDGER.md','backup122.py'):
 assert (S/f).is_file() and (S/f).stat().st_size>1000
assert sha(S/'backup122.py')=='5e9371cdc43a6daa658d4436d1293834aa82169f930b238e02282b7fd6c55eb9'
inv=cr(O/'PLOT_INVENTORY121.csv');prev=read(O/'PROGRESS121.json')
assert len(inv)==885 and sha(O/'PLOT_INVENTORY121.csv')==prev['inventory_sha256']
for f in pm['figures']:
 a=S/'plots'/(f['figure']+'.png');b=a.with_suffix('.pdf')
 assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==889
cw(S/'PLOT_INVENTORY122.csv',inv)
c=read(O/'CONVERGENCE121.json');old=list(c['corrected_report_artifacts_accepted'])
assert len(old)==109 and c['accepted_subclaims']==109
negative=c['negative_dispositions'];assert set(negative)=={'Q-RECORD-03','STAT-TRANSFER-04'}
ev=lambda *f:[S.name+'/'+x for x in f]
critical=['L07','L17','L28','Q14','Q15','Q31'];thermal=['Q06','Q19','Q20'];intake=thermal+['Q43'];touched=critical+intake
claims=[
 dict(id='SCALE-ADAPTIVE-DISCOVERY-86',stage=122,items=critical,status='ACCEPTED_DERIVED_AND_CHECKED',
 claim='Constant-positive-mark adaptive discovery: exact geometric holding times and frozen-wave finite recursion; B=floor(rho*n), r=n^alpha gives K_B/n^(1-alpha/2)->sqrt(2rho) for0<alpha<2, finite random pure-birth critical law at alpha2 and K_B->1 foralpha>2. Critical window theta=beta*q-2logn, survival exp(-rho*exp(-theta)); singleton startup and fixed wave width. Bounded diffuse prior/bonus has constructive discovery-count sandwich.279exact distributions,122880holding-time samples,8192bonus paths/2621440draws, zero coupling violations in registered producer run.',
 limit='Defined adaptive model and score units; threshold is budget-dependent, not native spatial or Ising universality. Diffuse bounded-prior sufficient condition is not satisfied automatically by actual native data. Finite bonus and size corrections retained; no whole-path TV or strong no-go claim.',
 evidence=ev('THEORY_REGISTERED122.md','THEORY.md','CONTROL122.json','CONTROL_CASES122.csv','CONTROL_DISTRIBUTIONS122.npz','GEOMETRIC_SAMPLES122.npz','BONUS122.json','BONUS_PATHS122.npz','REVIEW122.md','C9_AUDIT122.json')),
 dict(id='SCALE-NATIVE-DISCOVERY-87',stage=122,items=critical,status='ACCEPTED_DERIVED_AND_CHECKED',
 claim='Exact conditional unseen-action novelty mean and variance, Jensen gap, martingale compensator and state-dependent effective-odds identity from actual frozen native waves. Replayed240native histories/66240events/17040waves with all raw receipts verified. Independent positive multinomial pair review on20waves/702391pairs; variance agreement1.69e-14. Native marks, prior concentration and finite bonus quantified against declared q=1,c=0 model without fitting effectiveq.',
 limit='Conditional finite-native identities and transfer diagnostics, not autonomous temporal prediction, native asymptotic critical law, reservoir calibration or physical certification.240reused histories are not new native searches.8geometry blocks with2replicas; pointwise uncertainties, no simultaneous or fully independent across-size inference.',
 evidence=ev('THEORY.md','NATIVE122.json','NATIVE_WAVES122.csv','NATIVE_PATHS122.csv','NATIVE_PROVENANCE122.json','C9_AUDIT122.json','plots/native_discovery_transfer.png'))]
assert not {x['id'] for x in claims}&{x['id'] for x in c['claims']}
c['claims']+=claims
assert sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==111
assert sum(x['status'].startswith('OPEN') for x in c['claims'])==4
figs=[x['figure'] for x in pm['figures']]
scope='R122 exact adaptive-discovery control and finite-native novelty identities. Constant positive mark and diffuse-small-bonus transfer conditions checked, not assumed. Original native physical critical claims remain unresolved.'
iscope='R122 bounded original-source intake: proposed power metrology exists, but independent physical energy/channel heat/reversal records absent in reviewed inputs; action/hbar calibration also unresolved. No universal impossibility.'
items=[]
for k in touched:
 fs=[x['figure'] for x in pm['figures'] if k in x['items']]
 items.append(dict(id=k,decision='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE' if k in critical else 'SOURCE_INTAKE_BLOCKER_RECORDED_NO_ACCEPTANCE_CHANGE',
  figures=fs,method=scope if k in critical else iscope,original_science='NOT_CERTIFIED',
  evidence=ev('THEORY.md','SUMMARY122.json','NATIVE122.json') if k in critical else ev('THERMAL_SOURCE_AUDIT122.md','THERMAL_SOURCE_AUDIT122.json')))
dump(S/'ITEM_RECONSTRUCTION122.json',dict(status='BLOCKER_DIRECTED_CONVERGENCE',items=items,prior_report_artifacts=old,new_corrected_artifacts=[],corrected_artifacts_total=109,original_scientific_certifications=0,atlas_supplement='ATLAS_SUPPLEMENT122.html',atlas_supplement_sha256=sha(S/'ATLAS_SUPPLEMENT122.html')))
c.update(status='SCOPED_CONVERGENCE_BLOCKER_DIRECTED',accepted_subclaims=111,new_accepted_subclaims=2,new_corrected_artifacts=0,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION122.json'),scope='109 corrected scoped reports;111 scoped claims;12 residual,4 original OPEN,2 prior negative dispositions; no final native physical certification.')
dump(S/'CONVERGENCE122.json',c)
r0=read(O/'SCIENCE_OBLIGATIONS121.json')
assert len(r0['items'])==12 and {x['id'] for x in r0['items']}==set(q['residual_ids'])
for x in r0['items']:
 k=x['id'];x['R122_disposition']='PARTIAL_ADAPTIVE_DISCOVERY_CONTROL_NATIVE_TRANSFER_UNRESOLVED' if k in critical else ('SOURCE_LIMITED_EXTERNAL_MEASUREMENT_BLOCKER' if k in intake else 'UNCHANGED')
 x['R122_evidence']=scope if k in critical else (iscope if k in intake else '')
 if k in critical:
  x['resume']='R123: bounded heterogeneous-mark/prior discovery bridge; frozen-state exact law is the oracle, pre-outcome free prediction on held-out geometry must be evaluated separately. Do not fit state-dependent q_eff as predictive closure or repeat the same generic size grid.'
 if k in thermal:
  x['resume']='Require independently calibrated physical state energy, bath/channel labels or heat, and a physically specified reverse protocol. Device power is proposed but no preserved calibrated data were found in reviewed inputs; investigate a supplied measurement record if it appears.'
 if k=='Q15':
  x['R122_source_interpretation']='Original 3D means visualization; no physical-space dimensional requirement follows from that word. Verified critical ansatz, native observable and held-out discrimination remain unresolved.'
r0.update(closed_corrected_items=[],scope='12 residual,4 original OPEN,2 prior negative.6 critical items gain partial discovery evidence; thermal/action source blocker refined; no final physical certification.')
dump(S/'SCIENCE_OBLIGATIONS122.json',r0)
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS121.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ee=[]
for x in rows:
 k=x['id'];x['R122_evidence']=scope if k in critical else (iscope if k in intake else '')
 x['R122_scope_status']='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE' if k in critical else ('SOURCE_INTAKE_BLOCKER_RECORDED_NO_ACCEPTANCE_CHANGE' if k in intake else '')
 x['R122_source_interpretation']='3D is visualization; critical ansatz remains unresolved.' if k=='Q15' else ''
 if k in touched:
  y=cat[k];fs=[z['figure'] for z in pm['figures'] if k in z['items']]
  ee.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(fs),evidence_files='THEORY.md;SUMMARY122.json;NATIVE122.json' if k in critical else 'THERMAL_SOURCE_AUDIT122.md;THERMAL_SOURCE_AUDIT122.json',
   source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R122_scope_status'],scope=x['R122_evidence']))
assert len(rows)==121 and len(ee)==10 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows)
cw(S/'ORIGINAL_OUTPUT_PROGRESS122.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE122.csv',ee)
qm=cr(O/'QUALITY_MATRIX121.csv')
for x in qm:
 k=x['id'];x['R122_atlas']='ATLAS_SUPPLEMENT122.html' if k in touched else ''
 x['R122_convergence_subclaims']=';'.join(z['id'] for z in claims if k in z['items'])
 x['R122_scope']=scope if k in critical else (iscope if k in intake else '')
 x['R122_source_interpretation']='3D is visualization; no imposed physical-space dimension.' if k=='Q15' else ''
assert {x['id'] for x in qm if x['corrected_output_state'].startswith('ACCEPTED_CORRECTED')}|{'L31'}==set(old)
cw(S/'QUALITY_MATRIX122.csv',qm)
dump(S/'ITEM_CONVERGENCE122.json',dict(items=items,claims=claims,prior_negative_dispositions=negative,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX121.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE121.json'),artifact_reconstruction_sha256=sha(S/'ITEM_RECONSTRUCTION122.json')))
prev.update(figure_pairs=889,distinct_png_sha=889,files_paired=1778,current_pairs=4,prior_pairs=885,current_animations=0,
 inventory_sha256=sha(S/'PLOT_INVENTORY122.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE122.csv'),
 original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS122.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX122.csv'),
 accepted_corrected_subclaims=111,final_scientific_certified=0,animation_scope='No new animation; immutable R109 and prior supplements retained.')
prev['stages'][S.name]=4
prev['original_output_evidence'].update(current=10,R55_R122_union=121,scope='121 mapped;109 corrected scoped;111 scoped claims;4 original OPEN,2 prior negative dispositions.')
prev['R122_supplement']=dict(counts=q['counts'],html_sha256=sha(S/'ATLAS_SUPPLEMENT122.html'),new_corrected_artifacts=[],remaining_original_items=12,
 original_item_roles=dict(critical_new_science=critical,thermal_action_source_intake=intake))
dump(S/'PROGRESS122.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT122.md').write_text('# RESTORE122 original-output reconstruction supplement\n\n[Current overlay](ATLAS_SUPPLEMENT122.html) · [Theory](THEORY.md) · [Korean results](RESULTS_KO.md) · [Residual obligations](SCIENCE_OBLIGATIONS122.json).\n\n109 corrected scoped reports (unchanged),111 scoped claims (+2),12 residual,4 original OPEN,2 prior negative dispositions,0 final physical certifications. Six critical original items gain adaptive-discovery/finite-native evidence; Q06/Q19/Q20/Q43 gain bounded source-intake clarification. R109 atlas and R117 L44 canonical retained. Four distinct PNG/PDF pairs bring the inventory to889 pairs/1778 files; QA contact previews excluded.\n')
dag=read(O/'DAG.json')
assert len(dag['nodes'])==len(dag['edges'])==13
node=next(n for n in dag['nodes'] if n['id']=='REPLAN-04.C')
assert 'restore122_followup' not in node
node['restore122_followup']=dict(original_items=critical,supplement=S.name+'/ATLAS_SUPPLEMENT122.html',accepted_subclaims=[z['id'] for z in claims],
 acceptance_change=[],remaining='Heterogeneous return/prior free discovery prediction and independent native asymptotic/physical critical identification unresolved.')
next(n for n in dag['nodes'] if n['id']=='REPLAN-06')['restore122_followup']=dict(original_items=thermal,evidence=S.name+'/THERMAL_SOURCE_AUDIT122.md',
 status='SOURCE_LIMITED_EXTERNAL_MEASUREMENT_BLOCKER',remaining='Native physical state energy, channel heat and reverse protocol not preserved in reviewed sources. Hardware metrology proposals exist.')
dag.update(revision='RESTORE122_20261130',scope='Constructive adaptive-discovery critical control and exact finite-native novelty diagnostics; original physical critical/thermal claims remain open',
 previous_entry=dag['entry'],entry='REPLAN-04.C',supersedes_next=dag['next_stage_id'],
 next_stage_id='MQFT-RESTORE123-HETEROGENEOUS-MARK-DISCOVERY-BRIDGE',
 mainline_priorities=['R123 bounded heterogeneous-return/prior discovery bridge with independently held-out prediction gate','Preserve source-limited physical measurement blocker; use calibrated records if supplied','12 residual,4 original OPEN,2 prior negative; no strength optimization or claim inflation'],
 research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX122.csv',convergence_ledger='CONVERGENCE122.json',current_atlas_overlay=S.name+'/ATLAS_SUPPLEMENT122.html')
rec=dict(status='PASS_SCOPED_ADAPTIVE_DISCOVERY',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),
 fresh_fixed_root_histories=0,cumulative_fixed_root_histories=96664,fresh_backups=0,compatibility_replays=0,compatibility_backups=0,
 figures=4,animations=0,retained_pairs=889,original_evidence_items=10,original_evidence_union_R55_R122=121,original_obligations=121,
 corrected_report_artifact_accepted=109,new_corrected_artifacts=0,accepted_corrected_subclaims=111,new_accepted_subclaims=2,
 prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=12,final_scientific_certified=0,
 native_subagent='EXECUTED',subagent_tasks=reg['subagents'],subagent_independence='Distinct native agents and independent algorithms; no claim of different underlying model families.',
 counts=q['counts'],remaining='Constant-mark/diffuse control not automatically native; free heterogeneous discovery prediction and physical native calibration remain open.')
evidence_files=['REGISTRATION.json','THEORY_REGISTERED122.md','SUMMARY122.json','CONTROL122.json','NATIVE122.json','BONUS122.json','C9_AUDIT122.json','C9_AUDIT122.md',
 'REVIEW122.json','THERMAL_SOURCE_AUDIT122.json','EXTERNAL_EVIDENCE122.json','CONVERGENCE122.json','SCIENCE_OBLIGATIONS122.json','ITEM_RECONSTRUCTION122.json',
 'ORIGINAL_OUTPUT_REPORT122.md','ITEM_CONVERGENCE122.json','QUALITY_MATRIX122.csv','PLOT_MANIFEST122.json','PLOT_INVENTORY122.csv',
 'ORIGINAL_OUTPUT_EVIDENCE122.csv','ORIGINAL_OUTPUT_PROGRESS122.csv','PROGRESS122.json','THEORY.md','RESULTS_KO.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md','STAGE_LEDGER.md','ATLAS_SUPPLEMENT122.html']
for f in evidence_files:rec[f+'_sha256']=sha(S/f)
dag['restore122']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json')
prov['restore122']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=reg['source_hashes'],scientific_authority_hashes=reg['authority_hashes'])
dump(S/'PROVENANCE.json',prov)
with (S/'CHECKPOINT.md').open('a') as f:
 f.write('\nR1-R10 and C1-C9 complete. C10 scientific package integrated:111 scoped claims;109/121 corrected original artifacts unchanged;889 paired figures;12 residual. Post-commit publication/backup/cleanup receipts close operational C10. NextR123 is planned, not executed.\n')
links=re.findall(r'(?:href|src)="([^"]+)"',(S/'ATLAS_SUPPLEMENT122.html').read_text())
assert all((S/f).is_file() or f=='RUN_MANIFEST122.json' for f in links)
excluded={'RUN_MANIFEST122.json','PRIOR_SNAPSHOT_VERIFY122.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json','publish122.log','backup122.log'}
files=[str(p.relative_to(S)) for p in sorted(S.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in excluded and not p.name.endswith(('.part','.tmp'))]
assert not any('git.bundle' in f for f in files)
manifest=dict(schema='mqft_restore122_adaptive_discovery_run_v1',parent=parent,status='completed_scoped_science',
 commands=['OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 control122.py','OPENBLAS_NUM_THREADS=1 python3 bonus122.py','OPENBLAS_NUM_THREADS=1 python3 native122.py','OPENBLAS_NUM_THREADS=1 python3 audit122.py','python3 plot122.py'],
 files={f:sha(S/f) for f in files},inputs=reg['source_hashes'],prior_raw_receipts={r['path']:r['sha256'] for r in reg['raw_receipts']},
 raw_receipts={},diagnostic_receipts={},software=dict(python=subprocess.check_output(['python3','--version'],text=True).strip()),
 limits=rec['remaining'],backup_policy='Dropbox only',operational_closeout='Publication, backup and cleanup are recorded in post-commit receipts; no new native engine histories.')
dump(S/'RUN_MANIFEST122.json',manifest)
dst=P/'research/restore122';assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST122.json']:
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS122.csv','ORIGINAL_OUTPUT_EVIDENCE122.csv','PLOT_INVENTORY122.csv','PROGRESS122.json','QUALITY_MATRIX122.csv','CONVERGENCE122.json','ITEM_RECONSTRUCTION122.json','SCIENCE_OBLIGATIONS122.json']:
 shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE122_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE122_RESULTS.md')
(P/'docs/RESTORE122_ATLAS.md').write_text('# RESTORE122 current atlas supplement\n\n[Immutable R109 integrated atlas](../research/restore109/deliverable/index.html) · [R117 L44 canonical](../research/restore117/L44_CANONICAL117.html) · [R122 current supplement](../research/restore122/ATLAS_SUPPLEMENT122.html).\n\n109/121 corrected scoped original artifacts;111 scoped claims;12 residual;0 final physical certifications. Four new scientific PNG/PDF pairs,889 cumulative; QA previews excluded.\n')
git('add','research/restore122','docs')
staged=git('diff','--cached','--name-only').splitlines();assert all(x.startswith(('research/restore122/','docs/')) for x in staged)
assert all(sha(dst/f)==h for f,h in manifest['files'].items())
git('diff','--cached','--check','--','research/restore122/control122.py','research/restore122/bonus122.py','research/restore122/native122.py','research/restore122/audit122.py','research/restore122/plot122.py','research/restore122/prepare122.py','research/restore122/publish122.py','research/restore122/backup122.py','research/restore122/THEORY.md','research/restore122/RESULTS_KO.md','docs/DAG.json','docs/PROVENANCE.json')
git('commit','-m','RESTORE122: adaptive discovery limit and native novelty transfer')
commit=git('rev-parse','HEAD')
assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain')
print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main')
remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
bundle=S/'MQFT_RESTORE122_INCREMENTAL.git.bundle'
git('bundle','create',str(bundle),parent+'..main');git('bundle','verify',str(bundle))
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),
 dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST122.json'),git_bundle_sha256=sha(bundle),
 git_bundle_scope='incremental from R121 parent; predecessor repo history required',progress_sha256=sha(S/'PROGRESS122.json'),
 fresh_paths=0,fresh_backups=0,figures=4,animations=0,cumulative_retained_pairs=889,original_union=121,
 accepted_corrected_subclaims=111,corrected_report_artifact_accepted=109,prior_negative_dispositions=list(negative),open_claims=4,
 residual_original_items=12,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',json.dumps(pub),flush=True)
