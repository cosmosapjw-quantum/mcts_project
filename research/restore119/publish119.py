from pathlib import Path
import csv,json,hashlib,subprocess,shutil,zipfile,re
S=Path(__file__).resolve().parent;B=S.parent;O=B/'mqft_restore118_20261129';P=B/'mqft_restore39_20261125/repo';A=B/'mqft_restore69_20261126'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n')
def cr(p):
 with p.open() as f:return list(csv.DictReader(f))
def cw(p,r):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(r[0]),lineterminator='\n');w.writeheader();w.writerows(r)
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
reg=read(S/'REGISTRATION.json');q=read(S/'SUMMARY119.json');v=read(S/'INDEPENDENT119.json');pm=read(S/'PLOT_MANIFEST119.json')
parent=reg['parent'];assert git('rev-parse','HEAD')==parent==git('ls-remote','origin','refs/heads/main').split()[0] and not git('status','--porcelain')
assert sha(O/'DAG.json')==reg['parent_dag_sha']==sha(P/'docs/DAG.json')
assert sha(S/'THEORY_REGISTERED119.md')==reg['contract_sha']
assert all(sha(A/f)==sha(O/f)==sha(S/f)==h for f,h in reg['authority_hashes'].items())
acq=read(S/'ACQUISITION119.json');assert q['status']==v['status']=='PASS_BOUNDED' and acq['status']=='PASS_SCOPED' and (acq['histories'],acq['states'],acq['consecutive_pairs'])==(48,480,384) and q['mc_two_wave_draws']==8192 and q['table_scale_comparisons']==2048 and v['scalar_checks']==1280;assert [z['gate'] for z in q['overall']]==[True,True,False,False]
assert all(sha(B/k)==h for k,h in reg['source_hashes'].items())
assert all(sha(B/r['path'])==r['sha256'] for r in reg['raw_receipts'])
assert sha(S/'STATES119.json.gz')==acq['state_sha'] and sha(S/'COUNTERFACTUAL119.json.gz')==acq['counter_sha']
assert all(sha(S/f)==h for f,h in pm['sources'].items())
inv=cr(O/'PLOT_INVENTORY118.csv');prev=read(O/'PROGRESS118.json');assert len(inv)==873 and sha(O/'PLOT_INVENTORY118.csv')==prev['inventory_sha256']
for f in pm['figures']:
 a=S/'plots'/(f['figure']+'.png');b=a.with_suffix('.pdf');assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==877;cw(S/'PLOT_INVENTORY119.csv',inv)
c=read(O/'CONVERGENCE118.json');old=list(c['corrected_report_artifacts_accepted']);assert len(old)==109 and 'L37' not in old and 'Q10' not in old
negative=c['negative_dispositions'];assert set(negative)=={'Q-RECORD-03','STAT-TRANSFER-04'}
ev=lambda *f:[S.name+'/'+x for x in f]
claims=[
 dict(id='RG-LOCAL-RANK-REFRESH-77',stage=119,items=['L37','Q10'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Given the full source-matched branch state, independent wave preparations and commits imply exact unchanged branch rank paths and marks when k=0; at most four branches need refresh. 48 histories,480 states,384 consecutive transitions,26183 untouched exact,1337 touched,1207 changed; 11680 local k variants over 32 heldout states and 2352 new evaluator queries. Exact realized variants matched.',limit='Full branch-state reference; global clock still changes scores; no autonomy of compressed rank state or cost proof.',evidence=ev('THEORY.md','ACQUISITION119.json','STATES119.json.gz','COUNTERFACTUAL119.json.gz')),
 dict(id='RG-LOCAL-COUPLED-ERROR-78',stage=119,items=['L37','Q10'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Exact finite multinomial rank-discrepancy event polynomial; no error outside reselected branches. TV bounded by min of local perturbed probability mass and logit oscillation. 100 synthetic ordered controls, Wolfram/Fraction 25/81,1280 scalar checks TV<=2.286e-16, no bound violation.',limit='Conditional and ex-post bounds, not global reduced-state certificate or multi-wave contraction.',evidence=ev('THEORY.md','INDEPENDENT119.json','LOCAL_BOUNDS119.csv')),
 dict(id='RG-TWO-WAVE-TRANSFER-79',stage=119,items=['L37','Q10'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Disjoint D4 geometry/seed holdout, 8192 matched two-wave conditional draws. Freeze/shift mean TV .00043295/.00029687 max .0438795/.0438782 pass finite gates; local-profile and memory ridge fail mean .01113346/.01684794 max .14846/.17828. 2048 successor table-scale cases,64 direct references; no exact feature collisions. Negative model-transfer result retained.',limit='Exact initial rank table and first-wave root statistics given; not free recursive coarse state or physical RG fixed point.',evidence=ev('THEORY.md','SUMMARY119.json','STATE_RESULTS119.csv','FIBERS119.csv','MODEL119.json','OBSERVED119.csv','MC119.csv'))]
assert not {x['id'] for x in claims}&{x['id'] for x in c['claims']}
c['claims']+=claims
assert sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==103 and sum(x['status'].startswith('OPEN') for x in c['claims'])==4
figs=[x['figure'] for x in pm['figures']]
scope='R119 exact local rank refresh and conditional two-wave finite holdout; freeze/shift pass sample gates, ridge candidates fail; free temporal coarse closure and physical fixed point unresolved.'
items=[dict(id=k,decision='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE',figures=figs,method=scope,original_science='NOT_CERTIFIED') for k in ['L37','Q10']]
dump(S/'ITEM_RECONSTRUCTION119.json',dict(status='BLOCKER_DIRECTED_CONVERGENCE',items=items,prior_report_artifacts=old,new_corrected_artifacts=[],corrected_artifacts_total=109,original_scientific_certifications=0,atlas_supplement='ATLAS_SUPPLEMENT119.html',atlas_supplement_sha256=sha(S/'ATLAS_SUPPLEMENT119.html')))
c.update(status='SCOPED_CONVERGENCE_BLOCKER_DIRECTED',accepted_subclaims=103,new_accepted_subclaims=3,new_corrected_artifacts=0,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION119.json'),scope='109 corrected scoped reports; 103 scoped claims;12 residual,4 original OPEN,2 prior negative dispositions; no final native physical certification.')
dump(S/'CONVERGENCE119.json',c)
r0=read(O/'SCIENCE_OBLIGATIONS118.json');assert len(r0['items'])==12
for x in r0['items']:
 x['R119_disposition']='PARTIAL_CONDITIONAL_TWO_WAVE_TEMPORAL_CLOSURE_OPEN' if x['id'] in ('L37','Q10') else 'UNCHANGED'
 x['R119_evidence']=scope if x['id'] in ('L37','Q10') else ''
 if x['id']=='L37':x['resume']='Test free recursive shift/freeze and exact visited-branch refresh for 4/8/16 waves, then explicit coarse-state map and stability. R119 conditional two-wave pass is not autonomous closure.'
r0.update(closed_corrected_items=[],scope='12 residual,4 original OPEN,2 negative; L37 and Q10 partial; no final physical certification.')
dump(S/'SCIENCE_OBLIGATIONS119.json',r0)
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS118.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ee=[]
for x in rows:
 k=x['id'];x['R119_evidence']=scope if k in ('L37','Q10') else '';x['R119_scope_status']='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE' if k in ('L37','Q10') else ''
 if k in ('L37','Q10'):
  y=cat[k];ee.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(figs),source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R119_scope_status'],scope=scope))
assert len(rows)==121 and len(ee)==2 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows)
cw(S/'ORIGINAL_OUTPUT_PROGRESS119.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE119.csv',ee)
qm=cr(O/'QUALITY_MATRIX118.csv')
for x in qm:
 k=x['id'];x['R119_atlas']='ATLAS_SUPPLEMENT119.html' if k in ('L37','Q10') else '';x['R119_convergence_subclaims']=';'.join(z['id'] for z in claims if k in z['items']);x['R119_scope']=scope if k in ('L37','Q10') else ''
assert {x['id'] for x in qm if x['corrected_output_state'].startswith('ACCEPTED_CORRECTED')}|{'L31'}==set(old)
cw(S/'QUALITY_MATRIX119.csv',qm)
dump(S/'ITEM_CONVERGENCE119.json',dict(items=items,claims=claims,prior_negative_dispositions=negative,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX118.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE118.json'),artifact_reconstruction_sha256=sha(S/'ITEM_RECONSTRUCTION119.json')))
prev.update(figure_pairs=877,distinct_png_sha=877,files_paired=1754,current_pairs=4,prior_pairs=873,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY119.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE119.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS119.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX119.csv'),accepted_corrected_subclaims=103,final_scientific_certified=0,animation_scope='No new animation; immutable R109 and prior supplements retained.')
prev['stages'][S.name]=4
prev['original_output_evidence'].update(current=2,R55_R119_union=121,scope='121 mapped;109 corrected scoped;103 scoped claims;4 original OPEN,2 negative dispositions.')
prev['R119_supplement']=dict(counts=dict(histories=48,states=480,consecutive_pairs=384,native_events_replayed=4032,untouched_branch_transitions=26183,counterfactual_branch_count_cases=11680,new_evaluator_boards=2352,mc_two_wave_draws=8192,table_scale_comparisons=2048,scalar_checks=1280),html_sha256=sha(S/'ATLAS_SUPPLEMENT119.html'),new_corrected_artifacts=[],remaining_original_items=12)
dump(S/'PROGRESS119.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT119.md').write_text('# RESTORE119 localized conditional temporal refresh\n\n[Current overlay](ATLAS_SUPPLEMENT119.html) · [Theory](THEORY.md) · [Residual obligations](SCIENCE_OBLIGATIONS119.json).\n\n109 corrected scoped (unchanged),103 scoped claims (+3),12 residual,4 original OPEN,2 prior negative dispositions,0 physical certifications. L37 and Q10 partial; R109 and R117 L44 canonical retained.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
node=next(n for n in dag['nodes'] if n['id']=='REPLAN-04.R')
assert 'restore119_followup' not in node
node['restore119_followup']=dict(original_items=['L37','Q10'],supplement=S.name+'/ATLAS_SUPPLEMENT119.html',accepted_subclaims=[z['id'] for z in claims],acceptance_change=[],remaining='Free temporal composition, autonomous coarse map and physical fixed point unresolved.')
dag.update(revision='RESTORE119_20261129',scope='Local branch rank refresh and conditional two-wave prediction; finite heldout diagnostic',previous_entry=dag['entry'],entry='REPLAN-04.R',supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE120-FREE-TEMPORAL-COMPOSITION',mainline_priorities=['R120 free recursive temporal composition then explicit spatial coarse state','L37/Q10 still partial; no physical fixed point','12 residual,4 original OPEN,2 prior negative; no optimizer drift'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX119.csv',convergence_ledger='CONVERGENCE119.json',current_atlas_overlay=S.name+'/ATLAS_SUPPLEMENT119.html')
rec=dict(status='PASS_BOUNDED_CONDITIONAL_TEMPORAL_REFRESH',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=0,cumulative_fixed_root_histories=96664,fresh_backups=0,compatibility_replays=0,compatibility_backups=0,figures=4,animations=0,retained_pairs=877,original_evidence_items=2,original_evidence_union_R55_R119=121,original_obligations=121,corrected_report_artifact_accepted=109,new_corrected_artifacts=0,accepted_corrected_subclaims=103,new_accepted_subclaims=3,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=12,final_scientific_certified=0,native_subagent='NOT_RUN',counts=prev['R119_supplement']['counts'],remaining='L37 and Q10 partial; temporal closure unestablished.')
for f in ['REGISTRATION.json','THEORY_REGISTERED119.md','ORIGINAL_SOURCE119.json','SUMMARY119.json','ACQUISITION119.json','STATES119.json.gz','COUNTERFACTUAL119.json.gz','MODEL119.json','STATE_RESULTS119.csv','FIBERS119.csv','LOCAL_BOUNDS119.csv','MC119.csv','OBSERVED119.csv','INDEPENDENT119.json','CONVERGENCE119.json','SCIENCE_OBLIGATIONS119.json','ITEM_RECONSTRUCTION119.json','ORIGINAL_OUTPUT_REPORT119.md','ITEM_CONVERGENCE119.json','QUALITY_MATRIX119.csv','PLOT_MANIFEST119.json','PLOT_INVENTORY119.csv','ORIGINAL_OUTPUT_EVIDENCE119.csv','ORIGINAL_OUTPUT_PROGRESS119.csv','PROGRESS119.json','THEORY.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md','ATLAS_SUPPLEMENT119.html']:rec[f+'_sha256']=sha(S/f)
dag['restore119']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore119']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=reg['source_hashes']);dump(S/'PROVENANCE.json',prov)
assert all((S/f).is_file() for f in re.findall(r'(?:href|src)="([^"]+)"',(S/'ATLAS_SUPPLEMENT119.html').read_text()))
files=[str(p.relative_to(S)) for p in sorted(S.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in ('RUN_MANIFEST119.json','PRIOR_SNAPSHOT_VERIFY119.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json','publish119.log','backup119.log')]
manifest=dict(schema='mqft_restore119_conditional_wave_run_v1',parent=parent,status='completed_scoped',command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 acquire119.py; python3 evaluate119.py; python3 independent119.py; python3 plot119.py',files={f:sha(S/f) for f in files},inputs=reg['source_hashes'],prior_raw_receipts={r['path']:r['sha256'] for r in reg['raw_receipts']},raw_receipts={},diagnostic_receipts={},software=dict(python=subprocess.check_output(['python3','--version'],text=True).strip()),limits=rec['remaining'],backup_policy='Dropbox only')
dump(S/'RUN_MANIFEST119.json',manifest)
dst=P/'research/restore119'
assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST119.json']:
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS119.csv','ORIGINAL_OUTPUT_EVIDENCE119.csv','PLOT_INVENTORY119.csv','PROGRESS119.json','QUALITY_MATRIX119.csv','CONVERGENCE119.json','ITEM_RECONSTRUCTION119.json','SCIENCE_OBLIGATIONS119.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE119_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE119_RESULTS.md')
(P/'docs/RESTORE119_ATLAS.md').write_text('# RESTORE119 current atlas overlay\n\n[Immutable R109](../research/restore109/deliverable/index.html) · [R117 L44 canonical](../research/restore117/L44_CANONICAL117.html) · [R119 current overlay](../research/restore119/ATLAS_SUPPLEMENT119.html).\n')
git('add','research/restore119','docs')
staged=git('diff','--cached','--name-only').splitlines();assert all(x.startswith(('research/restore119/','docs/')) for x in staged)
git('diff','--cached','--check','--','research/restore119/acquire119.py','research/restore119/evaluate119.py','research/restore119/independent119.py','research/restore119/plot119.py','research/restore119/THEORY.md','research/restore119/RESULTS_KO.md','docs/DAG.json','docs/PROVENANCE.json')
git('commit','-m','RESTORE119: localized conditional temporal refresh and two-wave holdout')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain')
print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
bundle=S/'MQFT_RESTORE119_INCREMENTAL.git.bundle'
git('bundle','create',str(bundle),parent+'..main');git('bundle','verify',str(bundle))
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST119.json'),git_bundle_sha256=sha(bundle),git_bundle_scope='incremental from R118 parent; predecessor repo history required',progress_sha256=sha(S/'PROGRESS119.json'),fresh_paths=0,fresh_backups=0,figures=4,animations=0,cumulative_retained_pairs=877,original_union=121,accepted_corrected_subclaims=103,corrected_report_artifact_accepted=109,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=12,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',json.dumps(pub),flush=True)
