"""Integrate R124 finite predictive discriminator; preserve R69 original acceptance."""
from pathlib import Path
import csv,json,hashlib,subprocess,shutil,re
S=Path(__file__).resolve().parent
B=S.parent;O=B/'mqft_restore123_20261130';P=B/'mqft_restore39_20261125/repo';A=B/'mqft_restore69_20261126'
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
reg=read(S/'REGISTRATION.json');q=read(S/'SUMMARY124.json');v=read(S/'AUDIT124.json');pm=read(S/'PLOT_MANIFEST124.json');e=read(S/'EVALUATION124.json');fr=read(S/'FORECAST_RECEIPT124.json')
parent=reg['parent'];assert parent=='342a487ae4a8eb07aa2321237a325e4ffb4243bb'
assert git('rev-parse','HEAD')==parent==git('ls-remote','origin','refs/heads/main').split()[0] and not git('status','--porcelain')
assert sha(O/'DAG.json')==reg['parent_dag_sha']==sha(P/'docs/DAG.json')
assert sha(S/'THEORY_REGISTERED124.md')==reg['contract_sha']
assert all(sha(A/f)==sha(O/f)==sha(S/f)==h for f,h in reg['authority_hashes'].items())
assert q['status']=='PASS_SCOPED_FIRST_FIELD_PARTIAL_TRANSFER' and v['status']=='PASS_SCOPED_SAME_AGENT_AUDIT'
assert e['finite_passes']==1 and e['robust_passes']==0 and fr['sampled_draws']==4194304 and fr['particle_paths']==262144
assert all(sha(S/k)==h for k,h in {**fr['inputs'],**e['files'],**q['evidence'],**pm['sources'],**read(S/'EXTRACT124.json')['files'],**read(S/'CONTROL124.json')['files']}.items())
assert sha(S/'FORECAST124.npz')==fr['output_sha']
assert all(sha(B/k)==h for k,h in reg['source_hashes'].items())
ac=read(S/'ACQUISITION124.json');field=read(S/'FIELD_RECEIPT124.json')
assert ac['native_histories']==16 and ac['native_backups']==1280 and field['queries']==2544 and field['wrapper_searches']==2540
assert sha(S/'FIELD_RECEIPT124.json')==ac['field_receipt_sha']
assert all(sha(S/r['path'])==r['sha256'] for r in ac['native_receipts']+field['rows'])
assert all(sha(B/r['path'])==r['sha256'] for r in reg['geometry_sources'])
assert pm['count']==4 and pm['status']=='GENERATED_STRUCTURALLY_CHECKED'
inv=cr(O/'PLOT_INVENTORY123.csv');prev=read(O/'PROGRESS123.json')
assert len(inv)==893 and sha(O/'PLOT_INVENTORY123.csv')==prev['inventory_sha256']
for f in pm['figures']:
 a=S/'plots'/(f['figure']+'.png');b=a.with_suffix('.pdf')
 assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==897;cw(S/'PLOT_INVENTORY124.csv',inv)
c=read(O/'CONVERGENCE123.json');old=list(c['corrected_report_artifacts_accepted']);assert len(old)==109 and c['accepted_subclaims']==113
negative=c['negative_dispositions'];assert set(negative)=={'Q-RECORD-03','STAT-TRANSFER-04'}
ev=lambda *f:[S.name+'/'+x for x in f]
critical=['L07','L17','L28','Q14','Q15','Q31']
claims=[
 dict(id='SCALE-TWO-TYPE-DISCOVERY-90',stage=124,items=critical,status='ACCEPTED_DERIVED_AND_CHECKED',claim='Explicit two-type sequential fixed-weight discovery model: weighted embedded order and geometric holds; 0<alpha<2 probability limit sqrt(2 rho abar/(a+ omega)), critical CTMC from (1,J) with J geometric failures, supercritical geometric(omega) instead of point mass.38 finite cases incl8 width4. Critical sequential TV f=.25 n512 .00169133; width4 n128 .131705 relative to sequential limit. Exact rational and uniformization checks.',limit='Sequential theorem for fixed positive fraction and bounded negative visited weight; wave finite DP only, no wave limit equivalence, no mean convergence assertion from probability convergence alone, no native physical scaling.',evidence=ev('THEORY.md','THEORY_REGISTERED124.md','control124.py','CONTROL124.json','CONTROL_CASES124.csv','CONTROL_PMFS124.npz','AUDIT124.json')),
 dict(id='SCALE-INDEPENDENT-FIRST-MARK-91',stage=124,items=critical,status='ACCEPTED_DERIVED_AND_CHECKED',claim='Pinned source-matched first-visit evaluation from child state, pre-outcome 2544 mark samples on636 legal actions across4 new geometry blocks, 2540 wrappers and4 terminal marks.16 fresh native histories/1280 backups;611 first-ever marks verified; field first-mark MSE .012274/.012393 vs R123 empirical .389423/.497352 at beta10/3/log n. All nonterminal first-ever child hashes and NNUE policies match.',limit='Four independent seeds per action, four geometry blocks, finite conditional mark prediction not full selection law or exact revisit model. Wrapper cost separate; no performance improvement claim.',evidence=ev('FIELD_RECEIPT124.json','ACQUISITION124.json','EXTRACT124.json','FIELD124.npz','FIRST_MARKS124.csv','EVALUATION124.json','AUDIT124.json')),
 dict(id='SCALE-FIRST-FIELD-TRANSFER-92',stage=124,items=critical,status='ACCEPTED_DERIVED_AND_CHECKED',claim='Prespecified fresh-geometry target comparisons 32 prefixes/96 exact frozen PMFs,262144 particle paths/4194304 draws. Replacing only first mark law reduces high-beta h4 bias -.081509 to -.018342 and logloss relative to empirical by1.179514; relative to frozen logloss worsens .205115. One of four finite gates, zero robust. Negative closure result retained.',limit='Field generated before native targets; forecasts computed from saved prefix and field after path acquisition, target isolated until scoring. Finite four-block and MC diagnostics, no universal transfer or causal native closure.',evidence=ev('FORECAST_RECEIPT124.json','FORECAST124.npz','VALIDATION124.csv','EVALUATION124.json','AUDIT124.json','THEORY.md'))]
assert not {x['id'] for x in claims}&{x['id'] for x in c['claims']}
c['claims']+=claims;assert sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==116 and sum(x['status'].startswith('OPEN') for x in c['claims'])==4
scope='R124 two-type sequential limits, independently measured first-discovery field, finite forecast comparison; first marks improve but free forecast robust gate not met. Wave-specific critical startup and native physical criticality unresolved.'
items=[dict(id=k,decision='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE',figures=[x['figure'] for x in pm['figures'] if k in x['items']],method=scope,original_science='NOT_CERTIFIED',evidence=ev('THEORY.md','SUMMARY124.json','EVALUATION124.json','AUDIT124.json')) for k in critical]
dump(S/'ITEM_RECONSTRUCTION124.json',dict(status='BLOCKER_DIRECTED_CONVERGENCE',items=items,prior_report_artifacts=old,new_corrected_artifacts=[],corrected_artifacts_total=109,original_scientific_certifications=0,atlas_supplement='ATLAS_SUPPLEMENT124.html',atlas_supplement_sha256=sha(S/'ATLAS_SUPPLEMENT124.html')))
c.update(status='SCOPED_CONVERGENCE_BLOCKER_DIRECTED',accepted_subclaims=116,new_accepted_subclaims=3,new_corrected_artifacts=0,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION124.json'),scope='109 corrected scoped reports;116 scoped claims;12 residual,4 original OPEN,2 prior negative dispositions; no final native physical certification.')
dump(S/'CONVERGENCE124.json',c)
r0=read(O/'SCIENCE_OBLIGATIONS123.json');assert len(r0['items'])==12
for x in r0['items']:
 k=x['id'];x['R124_disposition']='PARTIAL_FIRST_FIELD_SUCCESS_FREE_FORECAST_NOT_ROBUST' if k in critical else 'UNCHANGED';x['R124_evidence']=scope if k in critical else ''
 if k in critical:x['resume']='R125: derive bounded frozen-wave random startup law and critical/supercritical limits; test finite joint DP against wave-specific law. Preserve first-field positive result and free-forecast negative evidence; revisit closure only with independent new structure.'
r0.update(closed_corrected_items=[],scope='12 residual,4 original OPEN,2 prior negatives.6 critical items gain finite forecasting discriminator; original physical acceptance unchanged.')
dump(S/'SCIENCE_OBLIGATIONS124.json',r0)
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS123.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ee=[]
for x in rows:
 k=x['id'];x['R124_evidence']=scope if k in critical else '';x['R124_scope_status']='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE' if k in critical else ''
 if k in critical:
  y=cat[k];fs=[z['figure'] for z in pm['figures'] if k in z['items']]
  ee.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(fs),evidence_files='THEORY.md;SUMMARY124.json;EVALUATION124.json',source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R124_scope_status'],scope=scope))
assert len(rows)==121 and len(ee)==6 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows)
cw(S/'ORIGINAL_OUTPUT_PROGRESS124.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE124.csv',ee)
qm=cr(O/'QUALITY_MATRIX123.csv')
for x in qm:
 k=x['id'];x['R124_atlas']='ATLAS_SUPPLEMENT124.html' if k in critical else '';x['R124_convergence_subclaims']=';'.join(z['id'] for z in claims if k in z['items']);x['R124_scope']=scope if k in critical else ''
assert {x['id'] for x in qm if x['corrected_output_state'].startswith('ACCEPTED_CORRECTED')}|{'L31'}==set(old)
cw(S/'QUALITY_MATRIX124.csv',qm)
dump(S/'ITEM_CONVERGENCE124.json',dict(items=items,claims=claims,prior_negative_dispositions=negative,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX123.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE123.json'),artifact_reconstruction_sha256=sha(S/'ITEM_RECONSTRUCTION124.json')))
prev.update(figure_pairs=897,distinct_png_sha=897,files_paired=1794,current_pairs=4,prior_pairs=893,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY124.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE124.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS124.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX124.csv'),accepted_corrected_subclaims=116,final_scientific_certified=0,animation_scope='No new animation; immutable R109 and prior supplements retained.')
prev['stages'][S.name]=4;prev['original_output_evidence'].update(current=6,R55_R124_union=121,scope='121 mapped;109 corrected scoped;116 scoped claims;4 original OPEN,2 prior negative dispositions.')
prev['R124_supplement']=dict(counts=q['counts'],html_sha256=sha(S/'ATLAS_SUPPLEMENT124.html'),new_corrected_artifacts=[],remaining_original_items=12);dump(S/'PROGRESS124.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT124.md').write_text('# RESTORE124 original-output reconstruction supplement\n\n[Current overlay](ATLAS_SUPPLEMENT124.html) · [Theory](THEORY.md) · [Results](RESULTS_KO.md) · [Residuals](SCIENCE_OBLIGATIONS124.json).\n\n109/121 corrected scoped;116 scoped claims (+3),12 residual,4 OPEN,2 prior negatives,0 final physical certification. 897 scientific plot pairs (+4). Six critical items gain finite forecast discrimination; no robust gate passed.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
node=next(n for n in dag['nodes'] if n['id']=='REPLAN-04.C')
assert 'restore124_followup' not in node
node['restore124_followup']=dict(original_items=critical,supplement=S.name+'/ATLAS_SUPPLEMENT124.html',accepted_subclaims=[z['id'] for z in claims],acceptance_change=[],remaining='First-discovery field measured and improves conditional marks; free forecast not robust. Wave initialization and native critical limit unresolved.')
dag.update(revision='RESTORE124_20261130',scope='Two-type sequential limits and first-field finite improvement; robust free forecast and native physical criticality unresolved',previous_entry=dag['entry'],entry='REPLAN-04.C',supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE125-FROZEN-WAVE-INITIAL-LAW',mainline_priorities=['R125 derive frozen-wave random startup law; compare exact finite wave DP with its own critical/supercritical limits','Do not retune R124; revisit closure requires new pre-outcome branch structure','12 residual,4 original OPEN,2 prior negatives; no optimization drift'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX124.csv',convergence_ledger='CONVERGENCE124.json',current_atlas_overlay=S.name+'/ATLAS_SUPPLEMENT124.html')
rec=dict(status='PASS_SCOPED_FIRST_FIELD_PARTIAL_TRANSFER',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=16,cumulative_fixed_root_histories=96680,fresh_backups=1280,field_wrapper_searches=2540,compatibility_replays=0,compatibility_backups=0,figures=4,animations=0,retained_pairs=897,original_evidence_items=6,original_evidence_union_R55_R124=121,original_obligations=121,corrected_report_artifact_accepted=109,new_corrected_artifacts=0,accepted_corrected_subclaims=116,new_accepted_subclaims=3,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=12,final_scientific_certified=0,native_subagent='NOT_RUN',counts=q['counts'],remaining='First-mark field succeeds in finite sample; one finite gate, zero robust free forecast. Wave-specific limit, autonomous RG and physical criticality/thermal/action unresolved.')
for f in ['REGISTRATION.json','THEORY_REGISTERED124.md','ORIGINAL_SOURCE124.json','SUMMARY124.json','EXTRACT124.json','FIELD_RECEIPT124.json','ACQUISITION124.json','CONTROL124.json','FORECAST_RECEIPT124.json','FORECAST124.npz','EVALUATION124.json','AUDIT124.json','CONVERGENCE124.json','SCIENCE_OBLIGATIONS124.json','ITEM_RECONSTRUCTION124.json','ORIGINAL_OUTPUT_REPORT124.md','ITEM_CONVERGENCE124.json','QUALITY_MATRIX124.csv','PLOT_MANIFEST124.json','PLOT_INVENTORY124.csv','ORIGINAL_OUTPUT_EVIDENCE124.csv','ORIGINAL_OUTPUT_PROGRESS124.csv','PROGRESS124.json','THEORY.md','RESULTS_KO.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md','STAGE_LEDGER.md','ATLAS_SUPPLEMENT124.html']:rec[f+'_sha256']=sha(S/f)
dag['restore124']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore124']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=reg['source_hashes'],scientific_authority_hashes=reg['authority_hashes']);dump(S/'PROVENANCE.json',prov)
(S/'CHECKPOINT.md').write_text('# RESTORE124 closeout\nField frozen before new native paths. All registered science work and same-agent audit completed. Four structurally checked figure pairs. R1–R10/C1–C9 complete; C10 integration and post-commit receipts. R125 not executed.\n')
assert all((S/f).is_file() for f in re.findall(r'(?:href|src)="([^"]+)"',(S/'ATLAS_SUPPLEMENT124.html').read_text()))
excluded={'RUN_MANIFEST124.json','PRIOR_SNAPSHOT_VERIFY124.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json','publish124.log','backup124.log'}
files=[str(p.relative_to(S)) for p in sorted(S.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in excluded and not p.name.endswith(('.part','.tmp'))]
assert not any('git.bundle' in f for f in files)
manifest=dict(schema='mqft_restore124_heterogeneous_discovery_v1',parent=parent,status='completed_scoped_science',commands=['OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 acquire124.py','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 extract124.py','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 control124.py','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 forecast124.py','OPENBLAS_NUM_THREADS=1 python3 evaluate124.py','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 audit124.py','OPENBLAS_NUM_THREADS=1 python3 plot124.py'],files={f:sha(S/f) for f in files},inputs=reg['source_hashes'],prior_raw_receipts={},raw_receipts={r['path']:r['sha256'] for r in ac['native_receipts']},diagnostic_receipts={r['path']:r['sha256'] for r in field['rows']},software=dict(python=subprocess.check_output(['python3','--version'],text=True).strip()),limits=rec['remaining'],backup_policy='Dropbox only',operational_closeout='Post-commit receipts;16 new native histories;2540 query wrappers counted separately.')
dump(S/'RUN_MANIFEST124.json',manifest)
dst=P/'research/restore124';assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST124.json']:
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS124.csv','ORIGINAL_OUTPUT_EVIDENCE124.csv','PLOT_INVENTORY124.csv','PROGRESS124.json','QUALITY_MATRIX124.csv','CONVERGENCE124.json','ITEM_RECONSTRUCTION124.json','SCIENCE_OBLIGATIONS124.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE124_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE124_RESULTS.md')
(P/'docs/RESTORE124_ATLAS.md').write_text('# RESTORE124 current atlas\n\n[Immutable R109](../research/restore109/deliverable/index.html) · [R117 L44 canonical](../research/restore117/L44_CANONICAL117.html) · [R124 supplement](../research/restore124/ATLAS_SUPPLEMENT124.html).\n\n109/121 corrected scoped;116 claims;12 residual;0 final physical certifications.897 plot pairs.\n')
git('add','research/restore124','docs');assert all(x.startswith(('research/restore124/','docs/')) for x in git('diff','--cached','--name-only').splitlines())
assert all(sha(dst/f)==h for f,h in manifest['files'].items())
git('diff','--cached','--check','--',*[f'research/restore124/{f}' for f in files if f.endswith('.py')],'research/restore124/THEORY.md','research/restore124/RESULTS_KO.md','docs/DAG.json','docs/PROVENANCE.json')
git('commit','-m','RESTORE124: two-type discovery limits and independent first-mark field')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain')
print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
bundle=S/'MQFT_RESTORE124_INCREMENTAL.git.bundle';git('bundle','create',str(bundle),parent+'..main');git('bundle','verify',str(bundle))
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST124.json'),git_bundle_sha256=sha(bundle),git_bundle_scope='incremental from R123 parent; predecessor repo history required',progress_sha256=sha(S/'PROGRESS124.json'),fresh_paths=16,fresh_backups=1280,field_wrapper_searches=2540,figures=4,animations=0,cumulative_retained_pairs=897,original_union=121,accepted_corrected_subclaims=116,corrected_report_artifact_accepted=109,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=12,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',json.dumps(pub),flush=True)
