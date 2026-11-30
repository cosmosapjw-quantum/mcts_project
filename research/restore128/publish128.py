"""Integrate R128 fixed-support geometry intervention; preserve R69 acceptance."""
from pathlib import Path
import csv,json,hashlib,subprocess,shutil,re
S=Path(__file__).resolve().parent
B=S.parent;O=B/'mqft_restore127_20261130';P=B/'mqft_restore39_20261125/repo';A=B/'mqft_restore69_20261126'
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
reg=read(S/'REGISTRATION.json');q=read(S/'SUMMARY128.json');v=read(S/'AUDIT128.json');pm=read(S/'PLOT_MANIFEST128.json');f=read(S/'PREDICTION128.json');e=read(S/'EVALUATION128.json');ac=read(S/'ACQUISITION128.json');fr=read(S/'FIELD_RECEIPT128.json')
parent=reg['parent'];assert parent=='462c3f22366bfc9ac399bbf653500af9de153624'
assert git('rev-parse','HEAD')==parent==git('ls-remote','origin','refs/heads/main').split()[0] and not git('status','--porcelain')
assert sha(O/'DAG.json')==reg['parent_dag_sha']==sha(P/'docs/DAG.json')
assert sha(S/'THEORY_REGISTERED128.md')==reg['contract_sha']
assert all(sha(A/f)==sha(O/f)==sha(S/f)==h for f,h in reg['authority_hashes'].items())
assert q['status']=='PASS_SCOPED_GEOMETRY_FIRST_UPDATE_PARTIAL_TRANSFER' and v['status']=='PASS_SCOPED_SAME_AGENT_AUDIT'
assert (ac['native_histories'],ac['native_backups'],fr['queries'],fr['root_wrappers'])==(256,20480,10176,40)
assert (e['first_marks'],e['primary_finite_pass'],e['primary_robust_pass'])==(8870,4,0)
assert sha(S/'PREDICTION128.json')==ac['prediction_receipt_sha'] and sha(S/'FIELD_RECEIPT128.json')==ac['field_receipt_sha']==f['field_receipt_sha']
assert all(sha(S/k)==h for k,h in {**f['files'],**e['files'],**v['inputs'],**q['evidence'],**pm['sources']}.items())
assert all(sha(B/k)==h for k,h in reg['source_hashes'].items())
assert all(sha(B/r['path'])==r['sha256'] for r in reg['geometry_sources'])
raws=ac['native_receipts'];diag=fr['rows']+[r for z in fr['rows'] for r in z['roots']]
assert len(raws)==256 and len(diag)==48 and all(sha(S/r['path'])==r['sha256'] for r in raws+diag)
assert pm['count']==4 and pm['status']=='GENERATED_STRUCTURALLY_CHECKED'
inv=cr(O/'PLOT_INVENTORY127.csv');prev=read(O/'PROGRESS127.json')
assert len(inv)==909 and sha(O/'PLOT_INVENTORY127.csv')==prev['inventory_sha256']
for f in pm['figures']:
 a=S/'plots'/(f['figure']+'.png');b=a.with_suffix('.pdf')
 assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==913;cw(S/'PLOT_INVENTORY128.csv',inv)
c=read(O/'CONVERGENCE127.json');old=list(c['corrected_report_artifacts_accepted']);assert len(old)==109 and c['accepted_subclaims']==125
negative=c['negative_dispositions'];assert set(negative)=={'Q-RECORD-03','STAT-TRANSFER-04'}
ev=lambda *f:[S.name+'/'+x for x in f]
critical=['L07','L17','L28','Q14','Q15','Q31']
claims=[
 dict(id='SCALE-FIXED-SUPPORT-GEOMETRY-102',stage=128,items=critical,status='ACCEPTED_DERIVED_AND_CHECKED',claim='Actual legal-support-preserving near/remote opposite-color swaps and rotation on8 new L13 blocks;5088 child states,10176 independent seeded field measurements and40 root queries before native outcomes. Split-product all-site mark energy near .132900 plus/minus .043165, remote .296077 plus/minus .122088, rotated -.003199 plus/minus .003324; prior TV .483116/.748973/.024704. Eight reordered same-color root hash/policy/prior matches.',limit='Two field realizations/cell, finite geometry cohort; split product unbiased under independent draws, negative estimates retained. Near/remote pair content confounds distance. Not physical response or D4 exact invariance.',evidence=ev('THEORY.md','THEORY_REGISTERED128.md','FIELD_RECEIPT128.json','FIELD128.npz','FIELD_RINGS128.csv','REORDER_CONTROL128.csv','AUDIT128.json')),
 dict(id='SCALE-FIRST-UPDATE-ATTRIBUTION-103',stage=128,items=critical,status='ACCEPTED_DERIVED_AND_CHECKED',claim='Uniform t0, exact first-update conditional law integrated over independent first marks, joint J and G/K2 occupancy. Symmetric prior/mark hybrid decomposition exact for empirical field. Remote high-beta K2 contrast .0351639= .0420269 prior-.0068630 mark. Exact Wolfram rational and independent scalar checks for10176 conditional rows.',limit='Empirical two-sample conditional mark law, hybrid counterfactual convention not actual hybrid board, not unique causal factorization or free multi-wave closure.',evidence=ev('THEORY.md','PREDICTION128.json','PREDICT128.npz','GEOMETRY_CONTRAST128.csv','AUDIT128.json')),
 dict(id='SCALE-GEOMETRY-FIRST-UPDATE-TRANSFER-104',stage=128,items=critical,status='ACCEPTED_DERIVED_AND_CHECKED',claim='256 fresh native histories/20480 backups/5632 waves,8870 first-ever marks source matched. Four primary near/remote beta conditions improve average L2 and log loss vs zero-mark,0 robust. Remote high-beta K80 contrast +11.6875 plus/minus7.02765, uniform-reference drift10.87283/innovation .81467. All64 seed groups same initial uniform, zero common first action triple due category order. Failure of robust gate retained.',limit='8 blocks,4 replicas/condition, finite field and deliberately limited zero-mark comparator; same seed not pathwise coupling, endpoint adaptive drift not factor attribution, no spatial phase or physical criticality.',evidence=ev('ACQUISITION128.json','EVALUATION128.json','NATIVE_ROWS128.csv','FIRST_MARKS128.csv','SEED_MATCH128.csv','GEOMETRY_CONTRAST128.csv','AUDIT128.json'))]
assert not {x['id'] for x in claims}&{x['id'] for x in c['claims']}
c['claims']+=claims;assert sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==128 and sum(x['status'].startswith('OPEN') for x in c['claims'])==4
scope='R128 actual fixed-support board geometry intervention and independent first-return field, exact first-update attribution and fresh finite forecast. Robust transfer and original physical criticality remain unresolved.'
items=[dict(id=k,decision='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE',figures=[x['figure'] for x in pm['figures'] if k in x['items']],method=scope,original_science='NOT_CERTIFIED',evidence=ev('THEORY.md','SUMMARY128.json','EVALUATION128.json','AUDIT128.json')) for k in critical]
dump(S/'ITEM_RECONSTRUCTION128.json',dict(status='BLOCKER_DIRECTED_CONVERGENCE',items=items,prior_report_artifacts=old,new_corrected_artifacts=[],corrected_artifacts_total=109,original_scientific_certifications=0,atlas_supplement='ATLAS_SUPPLEMENT128.html',atlas_supplement_sha256=sha(S/'ATLAS_SUPPLEMENT128.html')))
c.update(status='SCOPED_CONVERGENCE_BLOCKER_DIRECTED',accepted_subclaims=128,new_accepted_subclaims=3,new_corrected_artifacts=0,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION128.json'),scope='109 corrected scoped reports;128 scoped claims;12 residual,4 original OPEN,2 prior negative dispositions; no final native physical certification.')
dump(S/'CONVERGENCE128.json',c)
r0=read(O/'SCIENCE_OBLIGATIONS127.json');assert len(r0['items'])==12
for x in r0['items']:
 k=x['id'];x['R128_disposition']='PARTIAL_GEOMETRY_FIRST_UPDATE_PHYSICAL_CRITICALITY_UNRESOLVED' if k in critical else 'UNCHANGED';x['R128_evidence']=scope if k in critical else ''
 if k in critical:x['resume']='R129: source-authenticated direct reconstruction of six original critical panels with competing null/crossover and geometry response evidence; exact remaining physical inputs and closure decision, no repeated generic scan.'
r0.update(closed_corrected_items=[],scope='12 residual,4 original OPEN,2 prior negatives.6 critical items gain actual geometry intervention and first-update partial transfer; original physical acceptance unchanged.')
dump(S/'SCIENCE_OBLIGATIONS128.json',r0)
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS127.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ee=[]
for x in rows:
 k=x['id'];x['R128_evidence']=scope if k in critical else '';x['R128_scope_status']='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE' if k in critical else ''
 if k in critical:
  y=cat[k];fs=[z['figure'] for z in pm['figures'] if k in z['items']]
  ee.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(fs),evidence_files='THEORY.md;SUMMARY128.json;EVALUATION128.json',source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R128_scope_status'],scope=scope))
assert len(rows)==121 and len(ee)==6 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows)
cw(S/'ORIGINAL_OUTPUT_PROGRESS128.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE128.csv',ee)
qm=cr(O/'QUALITY_MATRIX127.csv')
for x in qm:
 k=x['id'];x['R128_atlas']='ATLAS_SUPPLEMENT128.html' if k in critical else '';x['R128_convergence_subclaims']=';'.join(z['id'] for z in claims if k in z['items']);x['R128_scope']=scope if k in critical else ''
assert {x['id'] for x in qm if x['corrected_output_state'].startswith('ACCEPTED_CORRECTED')}|{'L31'}==set(old)
cw(S/'QUALITY_MATRIX128.csv',qm)
dump(S/'ITEM_CONVERGENCE128.json',dict(items=items,claims=claims,prior_negative_dispositions=negative,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX127.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE127.json'),artifact_reconstruction_sha256=sha(S/'ITEM_RECONSTRUCTION128.json')))
prev.update(figure_pairs=913,distinct_png_sha=913,files_paired=1826,current_pairs=4,prior_pairs=909,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY128.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE128.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS128.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX128.csv'),accepted_corrected_subclaims=128,final_scientific_certified=0,animation_scope='No new animation; immutable R109 and prior supplements retained.')
prev['stages'][S.name]=4;prev['original_output_evidence'].update(current=6,R55_R128_union=121,scope='121 mapped;109 corrected scoped;128 scoped claims;4 original OPEN,2 prior negative dispositions.')
prev['R128_supplement']=dict(counts=q['counts'],html_sha256=sha(S/'ATLAS_SUPPLEMENT128.html'),new_corrected_artifacts=[],remaining_original_items=12);dump(S/'PROGRESS128.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT128.md').write_text('# RESTORE128 original-output reconstruction supplement\n\n[Current overlay](ATLAS_SUPPLEMENT128.html) · [Theory](THEORY.md) · [Results](RESULTS_KO.md) · [Residuals](SCIENCE_OBLIGATIONS128.json).\n\n109/121 corrected scoped;128 scoped claims (+3),12 residual,4 OPEN,2 prior negatives,0 final physical certification. 913 scientific plot pairs (+4). Six critical items gain actual geometry intervention and first-update partial transfer; physical criticality remains unresolved.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
node=next(n for n in dag['nodes'] if n['id']=='REPLAN-04.C')
assert 'restore128_followup' not in node
node['restore128_followup']=dict(original_items=critical,supplement=S.name+'/ATLAS_SUPPLEMENT128.html',accepted_subclaims=[z['id'] for z in claims],acceptance_change=[],remaining='Actual fixed-support geometry and independent first mark field established; first-update finite improvement not robust; physical criticality unresolved.')
dag.update(revision='RESTORE128_20261130',scope='Actual fixed-support geometry intervention, independent first-update response and fresh finite transfer; physical criticality unresolved',previous_entry=dag['entry'],entry='REPLAN-04.C',supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE129-ORIGINAL-CRITICAL-PANEL-RECONSTRUCTION',mainline_priorities=['R129 reconstruct six original critical panels with source-authenticated existing evidence and precise physical blocker/closure decision','No repeated generic size, beta, pulse or geometry scan without new structural input','12 residual,4 original OPEN,2 prior negatives; no optimization drift'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX128.csv',convergence_ledger='CONVERGENCE128.json',current_atlas_overlay=S.name+'/ATLAS_SUPPLEMENT128.html')
rec=dict(status='PASS_SCOPED_GEOMETRY_FIRST_UPDATE_PARTIAL_TRANSFER',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=256,cumulative_fixed_root_histories=96936,fresh_backups=20480,field_wrapper_searches=10216,compatibility_replays=0,compatibility_backups=0,figures=4,animations=0,retained_pairs=913,original_evidence_items=6,original_evidence_union_R55_R128=121,original_obligations=121,corrected_report_artifact_accepted=109,new_corrected_artifacts=0,accepted_corrected_subclaims=128,new_accepted_subclaims=3,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=12,final_scientific_certified=0,native_subagent='NOT_RUN',counts=q['counts'],remaining='Actual geometry first-mark field and first-update attribution established; robust transfer not met, original physical criticality, autonomous closure, thermal and action calibration unresolved.')
for f in ['REGISTRATION.json','THEORY_REGISTERED128.md','ORIGINAL_SOURCE128.json','SUMMARY128.json','FIELD_RECEIPT128.json','FIELD128.npz','PREDICTION128.json','PREDICT128.npz','ACQUISITION128.json','EVALUATION128.json','FIELD_RINGS128.csv','FIELD_SITES128.csv','REORDER_CONTROL128.csv','CHILD_IDENTITY128.json','NATIVE_ROWS128.csv','FIRST_MARKS128.csv','SEED_MATCH128.csv','NATIVE_ARRAYS128.npz','GEOMETRY_CONTRAST128.csv','AUDIT128.json','CONVERGENCE128.json','SCIENCE_OBLIGATIONS128.json','ITEM_RECONSTRUCTION128.json','ORIGINAL_OUTPUT_REPORT128.md','ITEM_CONVERGENCE128.json','QUALITY_MATRIX128.csv','PLOT_MANIFEST128.json','PLOT_INVENTORY128.csv','ORIGINAL_OUTPUT_EVIDENCE128.csv','ORIGINAL_OUTPUT_PROGRESS128.csv','PROGRESS128.json','THEORY.md','RESULTS_KO.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md','STAGE_LEDGER.md','ATLAS_SUPPLEMENT128.html']:rec[f+'_sha256']=sha(S/f)
dag['restore128']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore128']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=reg['source_hashes'],scientific_authority_hashes=reg['authority_hashes']);dump(S/'PROVENANCE.json',prov)
(S/'CHECKPOINT.md').write_text('# RESTORE128 closeout\nFixed-support geometry and independent field,256 fresh paths, finite4/4 robust0/4, separate exact audit and four plot pairs complete. C10 Git/backup receipts separate. R129 not executed.\n')
assert all((S/f).is_file() for f in re.findall(r'(?:href|src)="([^"]+)"',(S/'ATLAS_SUPPLEMENT128.html').read_text()))
excluded={'RUN_MANIFEST128.json','PRIOR_SNAPSHOT_VERIFY128.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json','publish128.log','backup128.log'}
files=[str(p.relative_to(S)) for p in sorted(S.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in excluded and not p.name.endswith(('.part','.tmp'))]
assert not any('git.bundle' in f for f in files)
manifest=dict(schema='mqft_restore128_geometry_first_update_v1',parent=parent,status='completed_scoped_science',commands=['python3 register128.py','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 acquire128.py field','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 predict128.py','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 acquire128.py native','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 evaluate128.py','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 audit128.py','OPENBLAS_NUM_THREADS=1 python3 plot128.py'],files={f:sha(S/f) for f in files},inputs=reg['source_hashes'],prior_raw_receipts={},raw_receipts={r['path']:r['sha256'] for r in raws},diagnostic_receipts={r['path']:r['sha256'] for r in diag},software=dict(python=subprocess.check_output(['python3','--version'],text=True).strip()),limits=rec['remaining'],backup_policy='Dropbox only',operational_closeout='Post-commit receipts;256 fresh native histories,10216 wrapper searches separate.')
dump(S/'RUN_MANIFEST128.json',manifest)
dst=P/'research/restore128';assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST128.json']:
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS128.csv','ORIGINAL_OUTPUT_EVIDENCE128.csv','PLOT_INVENTORY128.csv','PROGRESS128.json','QUALITY_MATRIX128.csv','CONVERGENCE128.json','ITEM_RECONSTRUCTION128.json','SCIENCE_OBLIGATIONS128.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE128_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE128_RESULTS.md')
(P/'docs/RESTORE128_ATLAS.md').write_text('# RESTORE128 current atlas\n\n[Immutable R109](../research/restore109/deliverable/index.html) · [R117 L44 canonical](../research/restore117/L44_CANONICAL117.html) · [R128 supplement](../research/restore128/ATLAS_SUPPLEMENT128.html).\n\n109/121 corrected scoped;128 claims;12 residual;0 final physical certifications.913 plot pairs.\n')
git('add','research/restore128','docs');assert all(x.startswith(('research/restore128/','docs/')) for x in git('diff','--cached','--name-only').splitlines())
assert all(sha(dst/f)==h for f,h in manifest['files'].items())
git('diff','--cached','--check','--',*[f'research/restore128/{f}' for f in files if f.endswith('.py')],'research/restore128/THEORY.md','research/restore128/RESULTS_KO.md','docs/DAG.json','docs/PROVENANCE.json')
git('commit','-m','RESTORE128: fixed-support geometry and independent first-update field')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain')
print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
bundle=S/'MQFT_RESTORE128_INCREMENTAL.git.bundle';git('bundle','create',str(bundle),parent+'..main');git('bundle','verify',str(bundle))
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST128.json'),git_bundle_sha256=sha(bundle),git_bundle_scope='incremental from R127 parent; predecessor repo history required',progress_sha256=sha(S/'PROGRESS128.json'),fresh_paths=256,fresh_backups=20480,field_wrapper_searches=10216,figures=4,animations=0,cumulative_retained_pairs=913,original_union=121,accepted_corrected_subclaims=128,corrected_report_artifact_accepted=109,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=12,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',json.dumps(pub),flush=True)
