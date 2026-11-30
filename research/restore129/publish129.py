"""Integrate R129 direct original critical-panel reconstruction; preserve R69 acceptance."""
from pathlib import Path
import csv,json,hashlib,subprocess,shutil,re
S=Path(__file__).resolve().parent
B=S.parent;O=B/'mqft_restore128_20261130';P=B/'mqft_restore39_20261125/repo';A=B/'mqft_restore69_20261126'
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
reg=read(S/'REGISTRATION.json');q=read(S/'SUMMARY129.json');v=read(S/'AUDIT129.json');pm=read(S/'PLOT_MANIFEST129.json');w=read(S/'RECONSTRUCTION129.json');reports=read(S/'ITEM_REPORTS129.json')
parent=reg['parent'];assert parent=='83d9e5ba73a2ef8071ec9881ab57f965624aa7b9'
assert git('rev-parse','HEAD')==parent==git('ls-remote','origin','refs/heads/main').split()[0] and not git('status','--porcelain')
assert sha(O/'DAG.json')==reg['parent_dag_sha']==sha(P/'docs/DAG.json')
assert sha(S/'THEORY_REGISTERED129.md')==reg['contract_sha']
assert all(sha(A/f)==sha(O/f)==sha(S/f)==h for f,h in reg['authority_hashes'].items())
assert q['status']=='PASS_SCOPED_ORIGINAL_CRITICAL_RECONSTRUCTION' and v['status']=='PASS_SCOPED_SAME_AGENT_AUDIT'
assert (q['counts']['new_original_reports'],q['counts']['new_original_acceptances'],q['counts']['reused_native_histories'],q['counts']['reused_waves'])==(6,0,240,17040)
assert reports['count']==6 and reports['new_original_acceptances']==0
assert all(sha(S/k)==h for k,h in {**w['files'],**v['inputs'],**q['evidence'],**pm['sources']}.items())
assert all(sha(B/k)==h for k,h in reg['source_hashes'].items())
assert all(sha(S/r['report'])==r['report_sha'] for r in reports['items'])
assert pm['count']==6 and pm['status']=='GENERATED_STRUCTURALLY_CHECKED'
inv=cr(O/'PLOT_INVENTORY128.csv');prev=read(O/'PROGRESS128.json')
assert len(inv)==913 and sha(O/'PLOT_INVENTORY128.csv')==prev['inventory_sha256']
for f in pm['figures']:
 a=S/'plots'/(f['figure']+'.png');b=a.with_suffix('.pdf')
 assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==919;cw(S/'PLOT_INVENTORY129.csv',inv)
c=read(O/'CONVERGENCE128.json');old=list(c['corrected_report_artifacts_accepted']);assert len(old)==109 and c['accepted_subclaims']==128
negative=c['negative_dispositions'];assert set(negative)=={'Q-RECORD-03','STAT-TRANSFER-04'}
ev=lambda *f:[S.name+'/'+x for x in f]
critical=['L07','L17','L28','Q14','Q15','Q31']
claims=[
 dict(id='SCALE-COLLAPSE-OBJECTIVE-105',stage=129,items=['Q14','Q15'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Exact source Q15 lines447-459 within-size variance objective strictly increases with exponent for nonconstant curves L>1; arbitrary per-size offsets invisible, unequal constants zero loss. Lines479-489 impose hyperscaling residual |2-d|. Wolfram and Fraction controls, actual R76 illustrative curves reproduce monotonicity.',limit='Obstruction of this particular loss and circular test, not every possible collapse test. Illustrative actual curves not original plotted dataset; physical exponents unidentified.',evidence=ev('THEORY.md','SOURCE_CROSSWALK129.json','COLLAPSE_OBJECTIVE129.csv','reports/Q15.md','AUDIT129.json')),
 dict(id='SCALE-ORIGINAL-FINITE-RECONSTRUCTION-106',stage=129,items=critical,status='ACCEPTED_DERIVED_AND_CHECKED',claim='Six original-ID-specific scoped replacement reports/figures from40 manifest-matched inputs and six exact source spans. Exact iid uniform K/n mean and finite rho limit error bound exp(-rho)rho/[2(n-1)], 240 historical paths/17040 waves,1080 curve and60 selected-cut rows; L21 beta0 four-cut RMSE .00224348. R87 critical model wins0/8 and R99 12/48, no native critical admission; five claimed guide exponent intervals disjoint from primary 3D Ising reference ranges.',limit='Reused overlapping cohorts, finite descriptive operational estimands, parameter-free null not critical ansatz. No physical control, Tc, xi, gap, exponent or new original acceptance. Original guide uncertainties not verified statistical CI.',evidence=ev('THEORY.md','RECONSTRUCTION129.json','ITEM_REPORTS129.json','PANEL_DATA129.json','DISCOVERY_CUTS129.csv','MODEL_COMPARISON129.csv','ISING_REFERENCE129.csv','AUDIT129.json'))]
assert not {x['id'] for x in claims}&{x['id'] for x in c['claims']}
c['claims']+=claims;assert sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==130 and sum(x['status'].startswith('OPEN') for x in c['claims'])==4
scope='R129 six direct original-specific critical reconstruction reports, exact legacy objective obstruction and finite allocation null; original physical acceptance not met.'
reportmap={r['id']:r for r in reports['items']}
items=[dict(id=k,decision='RECONSTRUCTED_SCOPED_ORIGINAL_ACCEPTANCE_NOT_MET',figures=[x['figure'] for x in pm['figures'] if k in x['items']],report=reportmap[k]['report'],report_sha=reportmap[k]['report_sha'],original_acceptance=reportmap[k]['original_acceptance'],minimum_new_input=reportmap[k]['minimum_new_input'],method=scope,original_science='NOT_CERTIFIED',evidence=ev('THEORY.md','SUMMARY129.json','RECONSTRUCTION129.json',reportmap[k]['report'],'AUDIT129.json')) for k in critical]
dump(S/'ITEM_RECONSTRUCTION129.json',dict(status='DIRECT_REPLACEMENT_REPORTS_NO_ACCEPTANCE_CHANGE',items=items,prior_report_artifacts=old,new_corrected_artifacts=[],new_scoped_replacement_reports=6,replacement_reports_manifest_sha=sha(S/'ITEM_REPORTS129.json'),corrected_artifacts_total=109,original_scientific_certifications=0,atlas_supplement='ATLAS_SUPPLEMENT129.html',atlas_supplement_sha256=sha(S/'ATLAS_SUPPLEMENT129.html')))
c.update(status='SCOPED_CONVERGENCE_BLOCKER_DIRECTED',accepted_subclaims=130,new_accepted_subclaims=2,new_corrected_artifacts=0,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION129.json'),scope='109 corrected scoped reports;130 scoped claims;12 residual,4 original OPEN,2 prior negative dispositions; no final native physical certification.')
dump(S/'CONVERGENCE129.json',c)
r0=read(O/'SCIENCE_OBLIGATIONS128.json');assert len(r0['items'])==12
for x in r0['items']:
 k=x['id'];x['R129_disposition']='RECONSTRUCTED_SCOPED_PHYSICAL_ACCEPTANCE_NOT_MET' if k in critical else 'UNCHANGED';x['R129_evidence']=scope if k in critical else ''
 if k in critical:x['resume']=reportmap[k]['minimum_new_input'];x['R129_report']=reportmap[k]['report'];x['R129_report_sha']=reportmap[k]['report_sha']
r0.update(closed_corrected_items=[],scope='12 residual,4 original OPEN,2 prior negatives.6 direct scoped replacement reports delivered; original physical acceptance unchanged.')
dump(S/'SCIENCE_OBLIGATIONS129.json',r0)
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS128.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ee=[]
for x in rows:
 k=x['id'];x['R129_evidence']=scope if k in critical else '';x['R129_scope_status']='RECONSTRUCTED_SCOPED_ORIGINAL_ACCEPTANCE_NOT_MET' if k in critical else ''
 if k in critical:
  y=cat[k];fs=[z['figure'] for z in pm['figures'] if k in z['items']]
  ee.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(fs),evidence_files='THEORY.md;SUMMARY129.json;RECONSTRUCTION129.json;'+reportmap[k]['report'],source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R129_scope_status'],scope=scope))
assert len(rows)==121 and len(ee)==6 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows)
cw(S/'ORIGINAL_OUTPUT_PROGRESS129.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE129.csv',ee)
qm=cr(O/'QUALITY_MATRIX128.csv')
for x in qm:
 k=x['id'];x['R129_atlas']='ATLAS_SUPPLEMENT129.html' if k in critical else '';x['R129_convergence_subclaims']=';'.join(z['id'] for z in claims if k in z['items']);x['R129_scope']=scope if k in critical else ''
assert {x['id'] for x in qm if x['corrected_output_state'].startswith('ACCEPTED_CORRECTED')}|{'L31'}==set(old)
cw(S/'QUALITY_MATRIX129.csv',qm)
dump(S/'ITEM_CONVERGENCE129.json',dict(items=items,claims=claims,prior_negative_dispositions=negative,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX128.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE128.json'),artifact_reconstruction_sha256=sha(S/'ITEM_RECONSTRUCTION129.json')))
prev.update(figure_pairs=919,distinct_png_sha=919,files_paired=1838,current_pairs=6,prior_pairs=913,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY129.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE129.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS129.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX129.csv'),accepted_corrected_subclaims=130,final_scientific_certified=0,animation_scope='No new animation; immutable R109 and prior supplements retained.')
prev['stages'][S.name]=6;prev['original_output_evidence'].update(current=6,R55_R129_union=121,scope='121 mapped;109 corrected scoped;130 scoped claims;4 original OPEN,2 prior negative dispositions.')
prev['R129_supplement']=dict(counts=q['counts'],html_sha256=sha(S/'ATLAS_SUPPLEMENT129.html'),new_corrected_artifacts=[],new_scoped_replacement_reports=6,replacement_reports_manifest_sha=sha(S/'ITEM_REPORTS129.json'),remaining_original_items=12);dump(S/'PROGRESS129.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT129.md').write_text('# RESTORE129 original-output reconstruction supplement\n\n[Current overlay](ATLAS_SUPPLEMENT129.html) · [Theory](THEORY.md) · [Results](RESULTS_KO.md) · [Residuals](SCIENCE_OBLIGATIONS129.json).\n\n109/121 corrected scoped;130 scoped claims (+2),12 residual,4 OPEN,2 prior negatives,0 final physical certification. 919 scientific plot pairs (+6). Six original-specific replacement reports delivered; physical acceptance remains unmet.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
node=next(n for n in dag['nodes'] if n['id']=='REPLAN-04.C')
assert 'restore129_followup' not in node
node['restore129_followup']=dict(original_items=critical,supplement=S.name+'/ATLAS_SUPPLEMENT129.html',accepted_subclaims=[z['id'] for z in claims],acceptance_change=[],remaining='Six direct critical replacements delivered; original physical acceptance not met; no generic scan without new independent input.')
dag.update(revision='RESTORE129_20261130',scope='Direct six critical output reconstruction and exact collapse-objective obstruction; physical transition unidentified',previous_entry=dag['entry'],entry='REPLAN-04.C',supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE130-ORIGINAL-RG-PANEL-RECONSTRUCTION',mainline_priorities=['R130 direct original L37/Q10 RG reconstruction and autonomous-flow closure decision','Reopen critical route only with independently specified physical control/order and controlled limit','12 residual,4 original OPEN,2 prior negatives; no optimization drift'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX129.csv',convergence_ledger='CONVERGENCE129.json',current_atlas_overlay=S.name+'/ATLAS_SUPPLEMENT129.html')
rec=dict(status='PASS_SCOPED_ORIGINAL_CRITICAL_RECONSTRUCTION',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=0,cumulative_fixed_root_histories=96936,fresh_backups=0,field_wrapper_searches=0,compatibility_replays=0,compatibility_backups=0,figures=6,animations=0,retained_pairs=919,original_evidence_items=6,original_evidence_union_R55_R129=121,original_obligations=121,corrected_report_artifact_accepted=109,new_corrected_artifacts=0,accepted_corrected_subclaims=130,new_accepted_subclaims=2,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=12,final_scientific_certified=0,native_subagent='NOT_RUN',counts=q['counts'],remaining='Six original critical reports reconstructed; original physical acceptance not met. Autonomous RG, thermal and action calibration remain unresolved.')
for f in ['REGISTRATION.json','THEORY_REGISTERED129.md','ORIGINAL_SOURCE129.json','SOURCE_CROSSWALK129.json','INPUT_RECEIPTS129.json','SUMMARY129.json','RECONSTRUCTION129.json','PANEL_DATA129.json','COLLAPSE_OBJECTIVE129.csv','MODEL_COMPARISON129.csv','ISING_REFERENCE129.csv','DISCOVERY_CURVES129.csv','DISCOVERY_CUTS129.csv','ITEM_REPORTS129.json','AUDIT129.json','CONVERGENCE129.json','SCIENCE_OBLIGATIONS129.json','ITEM_RECONSTRUCTION129.json','ORIGINAL_OUTPUT_REPORT129.md','ITEM_CONVERGENCE129.json','QUALITY_MATRIX129.csv','PLOT_MANIFEST129.json','PLOT_INVENTORY129.csv','ORIGINAL_OUTPUT_EVIDENCE129.csv','ORIGINAL_OUTPUT_PROGRESS129.csv','PROGRESS129.json','THEORY.md','RESULTS_KO.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md','STAGE_LEDGER.md','ATLAS_SUPPLEMENT129.html']:rec[f+'_sha256']=sha(S/f)
dag['restore129']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore129']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=reg['source_hashes'],scientific_authority_hashes=reg['authority_hashes']);dump(S/'PROVENANCE.json',prov)
(S/'CHECKPOINT.md').write_text('# RESTORE129 closeout\nSix direct original critical reports and figures; exact objective obstruction and uniform null verified. C10 Git/backup receipts separate. R130 not executed.\n')
assert all((S/f).is_file() for f in re.findall(r'(?:href|src)="([^"]+)"',(S/'ATLAS_SUPPLEMENT129.html').read_text()))
excluded={'RUN_MANIFEST129.json','PRIOR_SNAPSHOT_VERIFY129.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json','publish129.log','backup129.log'}
files=[str(p.relative_to(S)) for p in sorted(S.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in excluded and not p.name.endswith(('.part','.tmp'))]
assert not any('git.bundle' in f for f in files)
manifest=dict(schema='mqft_restore129_original_critical_reconstruction_v1',parent=parent,status='completed_scoped_science',commands=['python3 register129.py','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 reconstruct129.py','PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 /usr/bin/python3 plot129.py','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 audit129.py','OPENBLAS_NUM_THREADS=1 python3 reports129.py'],files={f:sha(S/f) for f in files},inputs=reg['source_hashes'],prior_raw_receipts={},raw_receipts={},diagnostic_receipts={},software=dict(python=subprocess.check_output(['python3','--version'],text=True).strip(),plot_python=subprocess.check_output(['/usr/bin/python3','--version'],text=True).strip(),matplotlib=pm['matplotlib']),limits=rec['remaining'],backup_policy='Dropbox only',operational_closeout='Post-commit receipts; no new native paths, prior derived wave ledger reused.')
dump(S/'RUN_MANIFEST129.json',manifest)
dst=P/'research/restore129';assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST129.json']:
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS129.csv','ORIGINAL_OUTPUT_EVIDENCE129.csv','PLOT_INVENTORY129.csv','PROGRESS129.json','QUALITY_MATRIX129.csv','CONVERGENCE129.json','ITEM_RECONSTRUCTION129.json','SCIENCE_OBLIGATIONS129.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE129_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE129_RESULTS.md')
(P/'docs/RESTORE129_ATLAS.md').write_text('# RESTORE129 current atlas\n\n[Immutable R109](../research/restore109/deliverable/index.html) · [R117 L44 canonical](../research/restore117/L44_CANONICAL117.html) · [R129 supplement](../research/restore129/ATLAS_SUPPLEMENT129.html).\n\n109/121 corrected scoped;130 claims;12 residual;0 final physical certifications.919 plot pairs.\n')
git('add','research/restore129','docs');assert all(x.startswith(('research/restore129/','docs/')) for x in git('diff','--cached','--name-only').splitlines())
assert all(sha(dst/f)==h for f,h in manifest['files'].items())
git('diff','--cached','--check','--',*[f'research/restore129/{f}' for f in files if f.endswith('.py') and f!='reports129.py'],'research/restore129/THEORY.md','research/restore129/RESULTS_KO.md','docs/DAG.json','docs/PROVENANCE.json')
git('-c','core.whitespace=-blank-at-eol','diff','--cached','--check','--','research/restore129/reports129.py')
git('commit','-m','RESTORE129: reconstruct six original critical panels and exact collapse null')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain')
print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
bundle=S/'MQFT_RESTORE129_INCREMENTAL.git.bundle';git('bundle','create',str(bundle),parent+'..main');git('bundle','verify',str(bundle))
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST129.json'),git_bundle_sha256=sha(bundle),git_bundle_scope='incremental from R128 parent; predecessor repo history required',progress_sha256=sha(S/'PROGRESS129.json'),fresh_paths=0,fresh_backups=0,field_wrapper_searches=0,figures=6,animations=0,cumulative_retained_pairs=919,original_union=121,accepted_corrected_subclaims=130,corrected_report_artifact_accepted=109,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=12,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',json.dumps(pub),flush=True)
