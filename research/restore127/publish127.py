"""Integrate R127 spatial endpoint discovery and allocation null; preserve R69 original acceptance."""
from pathlib import Path
import csv,json,hashlib,subprocess,shutil,re
S=Path(__file__).resolve().parent
B=S.parent;O=B/'mqft_restore126_20261130';P=B/'mqft_restore39_20261125/repo';A=B/'mqft_restore69_20261126'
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
reg=read(S/'REGISTRATION.json');q=read(S/'SUMMARY127.json');v=read(S/'AUDIT127.json');pm=read(S/'PLOT_MANIFEST127.json');w=read(S/'PULSE127.json');e=read(S/'EVALUATION127.json');u=read(S/'UNIFORM127.json')
parent=reg['parent'];assert parent=='09d242d2ad87c093b9cf4e794af50b300176590f'
assert git('rev-parse','HEAD')==parent==git('ls-remote','origin','refs/heads/main').split()[0] and not git('status','--porcelain')
assert sha(O/'DAG.json')==reg['parent_dag_sha']==sha(P/'docs/DAG.json')
assert sha(S/'THEORY_REGISTERED127.md')==reg['contract_sha']
assert all(sha(A/f)==sha(O/f)==sha(S/f)==h for f,h in reg['authority_hashes'].items())
assert q['status']=='PASS_SCOPED_DELAYED_DISCOVERY_PULSE_NULL' and v['status']=='PASS_SCOPED_SAME_AGENT_AUDIT'
assert (w['histories'],w['events'],w['waves'],w['matched_triples'])==(2304,294912,73728,768)
assert (e['response_rows'],e['controlled_lr_se_reduced'],e['delayed_final_primary_nonzero'])==(351,130,0)
assert (u['cohorts'],u['paths'],u['draws'])==(16384,262144,108003328)
assert all(sha(S/k)==h for k,h in {**w['files'],**e['files'],**u['files'],**v['inputs'],**q['evidence'],**pm['sources']}.items())
assert all(sha(B/k)==h for k,h in reg['source_hashes'].items())
assert len(reg['raw_receipts'])==2304 and all(sha(B/r['path'])==r['sha256'] for r in reg['raw_receipts'])
assert pm['count']==4 and pm['status']=='GENERATED_STRUCTURALLY_CHECKED'
inv=cr(O/'PLOT_INVENTORY126.csv');prev=read(O/'PROGRESS126.json')
assert len(inv)==905 and sha(O/'PLOT_INVENTORY126.csv')==prev['inventory_sha256']
for f in pm['figures']:
 a=S/'plots'/(f['figure']+'.png');b=a.with_suffix('.pdf')
 assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==909;cw(S/'PLOT_INVENTORY127.csv',inv)
c=read(O/'CONVERGENCE126.json');old=list(c['corrected_report_artifacts_accepted']);assert len(old)==109 and c['accepted_subclaims']==122
negative=c['negative_dispositions'];assert set(negative)=={'Q-RECORD-03','STAT-TRANSFER-04'}
ev=lambda *f:[S.name+'/'+x for x in f]
critical=['L07','L17','L28','Q14','Q15','Q31']
claims=[
 dict(id='SCALE-LOCALIZED-DEPLETION-99',stage=127,items=critical,status='ACCEPTED_DERIVED_AND_CHECKED',claim='Exact two-epoch first-discovery pulse null: delayed sitewise contrast equals minus immediate contrast times future hit probability; cumulative contrast decays by survival. Postpulse H36+D+M decomposition, exact finite secant excess. 1458 exact fixed/adaptive pulse words and2304 historical R74 paths with768 matched prefixes,294912 events and73728 waves. All15 final delayed total/ring nominal intervals include0.',limit='Reference selector fixed at common pre-pulse state; depletion is not feedback; finite retrospective non-rejection is not no-go or physical criticality.',evidence=ev('THEORY.md','THEORY_REGISTERED127.md','PULSE127.json','PULSE_PATHS127.npz','PULSE_RESPONSE127.csv','AUDIT127.json')),
 dict(id='SCALE-PULSE-RESPONSE-CONTROL-100',stage=127,items=critical,status='ACCEPTED_DERIVED_AND_CHECKED',claim='Pulse-only likelihood ratio and score are measurable at pulse end, postpulse M conditional mean0. Integrate H36 exactly and estimate score/LR times D only. Exact conditional LR second moment and Fraction checks. Controlled LR and score geometry-block SE lower130/135 each; median LR SE ratios .246446/.133503/.110436 across three families; no final spatial signal resolved.',limit='Under same-history h-independent downstream law; zero-mean control, not full Rao-Blackwellization or universal variance reduction; algorithmic source only.',evidence=ev('THEORY.md','EVALUATION127.json','PULSE_RESPONSE127.csv','PULSE_OVERLAP127.json','AUDIT127.json')),
 dict(id='SCALE-UNIFORM-RESIDUAL-CALIBRATION-101',stage=127,items=critical,status='ACCEPTED_DERIVED_AND_CHECKED',claim='Exact n415 B412 occupancy DP and conditional discovery moments; joint retrospective residual calibration via16384 independent16-path ideal iid cohorts,262144 count paths,108003328 draw transitions, plus4096 explicit categorical paths. Historical lower-tail frequencies .01885986/.07208252, both .01837158; correlation .944039. Exact 81-word uniform controls, actual historical replay and cohort readback.',limit='Historical thresholds selected after R122/R126; correlated same16 native paths, no confirmatory p-value, no native RNG certification; fresh native replication unresolved.',evidence=ev('THEORY.md','UNIFORM127.json','UNIFORM127.npz','uniform127.py','AUDIT127.json'))]
assert not {x['id'] for x in claims}&{x['id'] for x in c['claims']}
c['claims']+=claims;assert sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==125 and sum(x['status'].startswith('OPEN') for x in c['claims'])==4
scope='R127 exact localized discovery depletion null and controlled delayed response; historical R74 pulse and independent ideal uniform residual calibration. Physical spatial criticality and independent geometry response remain unresolved.'
items=[dict(id=k,decision='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE',figures=[x['figure'] for x in pm['figures'] if k in x['items']],method=scope,original_science='NOT_CERTIFIED',evidence=ev('THEORY.md','SUMMARY127.json','PULSE127.json','AUDIT127.json')) for k in critical]
dump(S/'ITEM_RECONSTRUCTION127.json',dict(status='BLOCKER_DIRECTED_CONVERGENCE',items=items,prior_report_artifacts=old,new_corrected_artifacts=[],corrected_artifacts_total=109,original_scientific_certifications=0,atlas_supplement='ATLAS_SUPPLEMENT127.html',atlas_supplement_sha256=sha(S/'ATLAS_SUPPLEMENT127.html')))
c.update(status='SCOPED_CONVERGENCE_BLOCKER_DIRECTED',accepted_subclaims=125,new_accepted_subclaims=3,new_corrected_artifacts=0,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION127.json'),scope='109 corrected scoped reports;125 scoped claims;12 residual,4 original OPEN,2 prior negative dispositions; no final native physical certification.')
dump(S/'CONVERGENCE127.json',c)
r0=read(O/'SCIENCE_OBLIGATIONS126.json');assert len(r0['items'])==12
for x in r0['items']:
 k=x['id'];x['R127_disposition']='PARTIAL_DELAYED_PULSE_NULL_PHYSICAL_CRITICALITY_UNRESOLVED' if k in critical else 'UNCHANGED';x['R127_evidence']=scope if k in critical else ''
 if k in critical:x['resume']='R128: genuinely new legal-support-preserving board geometry intervention, independent evaluator field before native outcomes; inspect prior D4/field evidence first, or pivot to independent physical input.'
r0.update(closed_corrected_items=[],scope='12 residual,4 original OPEN,2 prior negatives.6 critical items gain localized depletion-null and delayed response control; original physical acceptance unchanged.')
dump(S/'SCIENCE_OBLIGATIONS127.json',r0)
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS126.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ee=[]
for x in rows:
 k=x['id'];x['R127_evidence']=scope if k in critical else '';x['R127_scope_status']='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE' if k in critical else ''
 if k in critical:
  y=cat[k];fs=[z['figure'] for z in pm['figures'] if k in z['items']]
  ee.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(fs),evidence_files='THEORY.md;SUMMARY127.json;PULSE127.json',source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R127_scope_status'],scope=scope))
assert len(rows)==121 and len(ee)==6 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows)
cw(S/'ORIGINAL_OUTPUT_PROGRESS127.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE127.csv',ee)
qm=cr(O/'QUALITY_MATRIX126.csv')
for x in qm:
 k=x['id'];x['R127_atlas']='ATLAS_SUPPLEMENT127.html' if k in critical else '';x['R127_convergence_subclaims']=';'.join(z['id'] for z in claims if k in z['items']);x['R127_scope']=scope if k in critical else ''
assert {x['id'] for x in qm if x['corrected_output_state'].startswith('ACCEPTED_CORRECTED')}|{'L31'}==set(old)
cw(S/'QUALITY_MATRIX127.csv',qm)
dump(S/'ITEM_CONVERGENCE127.json',dict(items=items,claims=claims,prior_negative_dispositions=negative,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX126.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE126.json'),artifact_reconstruction_sha256=sha(S/'ITEM_RECONSTRUCTION127.json')))
prev.update(figure_pairs=909,distinct_png_sha=909,files_paired=1818,current_pairs=4,prior_pairs=905,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY127.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE127.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS127.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX127.csv'),accepted_corrected_subclaims=125,final_scientific_certified=0,animation_scope='No new animation; immutable R109 and prior supplements retained.')
prev['stages'][S.name]=4;prev['original_output_evidence'].update(current=6,R55_R127_union=121,scope='121 mapped;109 corrected scoped;125 scoped claims;4 original OPEN,2 prior negative dispositions.')
prev['R127_supplement']=dict(counts=q['counts'],html_sha256=sha(S/'ATLAS_SUPPLEMENT127.html'),new_corrected_artifacts=[],remaining_original_items=12);dump(S/'PROGRESS127.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT127.md').write_text('# RESTORE127 original-output reconstruction supplement\n\n[Current overlay](ATLAS_SUPPLEMENT127.html) · [Theory](THEORY.md) · [Results](RESULTS_KO.md) · [Residuals](SCIENCE_OBLIGATIONS127.json).\n\n109/121 corrected scoped;125 scoped claims (+3),12 residual,4 OPEN,2 prior negatives,0 final physical certification. 909 scientific plot pairs (+4). Six critical items gain localized delayed discovery null and improved response estimator; physical criticality remains unresolved.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
node=next(n for n in dag['nodes'] if n['id']=='REPLAN-04.C')
assert 'restore127_followup' not in node
node['restore127_followup']=dict(original_items=critical,supplement=S.name+'/ATLAS_SUPPLEMENT127.html',accepted_subclaims=[z['id'] for z in claims],acceptance_change=[],remaining='Localized depletion null and response control established; no resolved final delayed excess, physical criticality and autonomous closure unresolved.')
dag.update(revision='RESTORE127_20261130',scope='Localized discovery pulse, exact depletion null and controlled delayed response; independent ideal uniform calibration; physical criticality unresolved',previous_entry=dag['entry'],entry='REPLAN-04.C',supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE128-GEOMETRY-INTERVENTION',mainline_priorities=['R128 new legal-support-preserving board geometry intervention and independent evaluator field; inspect R78/R124 overlap first','Do not repeat logit pulse scans; fresh uniform native replication only when needed, or pivot to actual physical calibration','12 residual,4 original OPEN,2 prior negatives; no optimization drift'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX127.csv',convergence_ledger='CONVERGENCE127.json',current_atlas_overlay=S.name+'/ATLAS_SUPPLEMENT127.html')
rec=dict(status='PASS_SCOPED_DELAYED_DISCOVERY_PULSE_NULL',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=0,cumulative_fixed_root_histories=96680,fresh_backups=0,field_wrapper_searches=0,compatibility_replays=0,compatibility_backups=0,figures=4,animations=0,retained_pairs=909,original_evidence_items=6,original_evidence_union_R55_R127=121,original_obligations=121,corrected_report_artifact_accepted=109,new_corrected_artifacts=0,accepted_corrected_subclaims=125,new_accepted_subclaims=3,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=12,final_scientific_certified=0,native_subagent='NOT_RUN',counts=q['counts'],remaining='Localized depletion-null and response control resolved; no resolved late spatial response, native uniform residual not independently replicated; physical criticality, closure, thermal and action calibration unresolved.')
for f in ['REGISTRATION.json','THEORY_REGISTERED127.md','ORIGINAL_SOURCE127.json','SUMMARY127.json','PULSE127.json','PULSE_PATHS127.npz','PULSE_META127.json','PULSE_RESPONSE127.csv','PULSE_OVERLAP127.json','EVALUATION127.json','UNIFORM127.json','UNIFORM127.npz','AUDIT127.json','CONVERGENCE127.json','SCIENCE_OBLIGATIONS127.json','ITEM_RECONSTRUCTION127.json','ORIGINAL_OUTPUT_REPORT127.md','ITEM_CONVERGENCE127.json','QUALITY_MATRIX127.csv','PLOT_MANIFEST127.json','PLOT_INVENTORY127.csv','ORIGINAL_OUTPUT_EVIDENCE127.csv','ORIGINAL_OUTPUT_PROGRESS127.csv','PROGRESS127.json','THEORY.md','RESULTS_KO.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md','STAGE_LEDGER.md','ATLAS_SUPPLEMENT127.html']:rec[f+'_sha256']=sha(S/f)
dag['restore127']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore127']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=reg['source_hashes'],scientific_authority_hashes=reg['authority_hashes']);dump(S/'PROVENANCE.json',prov)
(S/'CHECKPOINT.md').write_text('# RESTORE127 closeout\nLocalized pulse theory,2304 historical native paths,16384 ideal null cohorts, separate exact audit and four plot pairs complete. C10 Git and backup receipts separate. R128 not executed.\n')
assert all((S/f).is_file() for f in re.findall(r'(?:href|src)="([^"]+)"',(S/'ATLAS_SUPPLEMENT127.html').read_text()))
excluded={'RUN_MANIFEST127.json','PRIOR_SNAPSHOT_VERIFY127.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json','publish127.log','backup127.log'}
files=[str(p.relative_to(S)) for p in sorted(S.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in excluded and not p.name.endswith(('.part','.tmp'))]
assert not any('git.bundle' in f for f in files)
manifest=dict(schema='mqft_restore127_delayed_discovery_pulse_null_v1',parent=parent,status='completed_scoped_science',commands=['python3 register127.py','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 pulse127.py','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 uniform127.py','OPENBLAS_NUM_THREADS=1 python3 evaluate127.py','OPENBLAS_NUM_THREADS=1 python3 audit127.py','OPENBLAS_NUM_THREADS=1 python3 plot127.py'],files={f:sha(S/f) for f in files},inputs=reg['source_hashes'],prior_raw_receipts={r['path']:r['sha256'] for r in reg['raw_receipts']},raw_receipts={},diagnostic_receipts={},software=dict(python=subprocess.check_output(['python3','--version'],text=True).strip()),limits=rec['remaining'],backup_policy='Dropbox only',operational_closeout='Post-commit receipts;2304 reused native histories, no new native history;262144 ideal null paths separately.')
dump(S/'RUN_MANIFEST127.json',manifest)
dst=P/'research/restore127';assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST127.json']:
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS127.csv','ORIGINAL_OUTPUT_EVIDENCE127.csv','PLOT_INVENTORY127.csv','PROGRESS127.json','QUALITY_MATRIX127.csv','CONVERGENCE127.json','ITEM_RECONSTRUCTION127.json','SCIENCE_OBLIGATIONS127.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE127_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE127_RESULTS.md')
(P/'docs/RESTORE127_ATLAS.md').write_text('# RESTORE127 current atlas\n\n[Immutable R109](../research/restore109/deliverable/index.html) · [R117 L44 canonical](../research/restore117/L44_CANONICAL117.html) · [R127 supplement](../research/restore127/ATLAS_SUPPLEMENT127.html).\n\n109/121 corrected scoped;125 claims;12 residual;0 final physical certifications.909 plot pairs.\n')
git('add','research/restore127','docs');assert all(x.startswith(('research/restore127/','docs/')) for x in git('diff','--cached','--name-only').splitlines())
assert all(sha(dst/f)==h for f,h in manifest['files'].items())
git('diff','--cached','--check','--',*[f'research/restore127/{f}' for f in files if f.endswith('.py')],'research/restore127/THEORY.md','research/restore127/RESULTS_KO.md','docs/DAG.json','docs/PROVENANCE.json')
git('commit','-m','RESTORE127: delayed discovery pulse and uniform null calibration')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain')
print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
bundle=S/'MQFT_RESTORE127_INCREMENTAL.git.bundle';git('bundle','create',str(bundle),parent+'..main');git('bundle','verify',str(bundle))
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST127.json'),git_bundle_sha256=sha(bundle),git_bundle_scope='incremental from R126 parent; predecessor repo history required',progress_sha256=sha(S/'PROGRESS127.json'),fresh_paths=0,fresh_backups=0,field_wrapper_searches=0,figures=4,animations=0,cumulative_retained_pairs=909,original_union=121,accepted_corrected_subclaims=125,corrected_report_artifact_accepted=109,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=12,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',json.dumps(pub),flush=True)
