from pathlib import Path
import csv,json,hashlib,subprocess,shutil,zipfile,re
S=Path(__file__).resolve().parent;B=S.parent;O=B/'mqft_restore119_20261129';P=B/'mqft_restore39_20261125/repo';A=B/'mqft_restore69_20261126'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n')
def cr(p):
 with p.open() as f:return list(csv.DictReader(f))
def cw(p,r):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(r[0]),lineterminator='\n');w.writeheader();w.writerows(r)
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
reg=read(S/'REGISTRATION.json');q=read(S/'SUMMARY120.json');v=read(S/'AUDIT120.json');pm=read(S/'PLOT_MANIFEST120.json')
parent=reg['parent'];assert git('rev-parse','HEAD')==parent==git('ls-remote','origin','refs/heads/main').split()[0] and not git('status','--porcelain')
assert sha(O/'DAG.json')==reg['parent_dag_sha']==sha(P/'docs/DAG.json')
assert sha(S/'THEORY_REGISTERED120.md')==reg['contract_sha']
assert all(sha(A/f)==sha(O/f)==sha(S/f)==h for f,h in reg['authority_hashes'].items())
sp=read(S/'SPATIAL120.json');v=read(S/'AUDIT120.json')
assert q['status']==v['status']==sp['status']=='PASS_BOUNDED'
assert (q['historical_traces'],q['initial_states'],q['particles'],q['model_wave_rows'])==(8,16,512,32768)
assert (sp['states'],sp['lift_cases'],sp['quadratures'],sp['direct_enumerations'],sp['table_cases'])==(64,128,192,12,384)
assert (v['all_count_recurrences'],v['scalar_selector_checks'],v['grouped_shadow_tree_steps'])==(32768,2048,1024)
assert all(not z['gate'] for z in q['overall'] if z['horizon']==16 and z['model']!='exact')
assert all(sha(B/k)==h for k,h in reg['source_hashes'].items())
assert all(sha(B/r['path'])==r['sha256'] for r in reg['raw_receipts'])
assert sha(S/'TRAJECTORIES120.json.gz')==q['trajectory_sha'] and sha(S/'CHECKPOINTS120.json.gz')==q['checkpoint_sha']
assert all(sha(S/f)==h for f,h in pm['sources'].items())
inv=cr(O/'PLOT_INVENTORY119.csv');prev=read(O/'PROGRESS119.json');assert len(inv)==877 and sha(O/'PLOT_INVENTORY119.csv')==prev['inventory_sha256']
for f in pm['figures']:
 a=S/'plots'/(f['figure']+'.png');b=a.with_suffix('.pdf');assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==881;cw(S/'PLOT_INVENTORY120.csv',inv)
c=read(O/'CONVERGENCE119.json');old=list(c['corrected_report_artifacts_accepted']);assert len(old)==109 and 'L37' not in old and 'Q10' not in old
negative=c['negative_dispositions'];assert set(negative)=={'Q-RECORD-03','STAT-TRANSFER-04'}
ev=lambda *f:[S.name+'/'+x for x in f]
claims=[
 dict(id='RG-FREE-TEMPORAL-80',stage=120,items=['L37','Q10'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Free recursive simulation from source-matched native state, no later truth injection. 8 historical traces/16 states/512 paired particles, 32768 model-wave rows. At16 waves freeze/shift/H2 mean TV .10799175/.10014539/.00148274, max .386713/.438972/.171555. All fail registered joint mean/max gate; H2 requires shadow and45060 additional rank requests. Negative candidate result preserved.',limit='Sampled conditional trajectories, no universal no-go or actual game cost/speed improvement.',evidence=ev('THEORY.md','SUMMARY120.json','TRAJECTORIES120.json.gz','STATE_RESULTS120.csv','AUDIT120.json')),
 dict(id='RG-ORDERED-COUPLING-81',stage=120,items=['L37','Q10'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Exact common-uniform interval intersection c and ordered wave equality c^4; predictable first-action-disagreement compensator. Distinct from maximal coupling, rational control 1/16 versus81/256. All32768 count recurrences,2048 scalar selectors,1024 grouped exact/shadow replay steps,100 interval sweep checks; max scalar TV2.210e-16, zero W and hazard discrepancy.',limit='History-dependent sequence coupling, not identity of hidden states or temporal contraction.',evidence=ev('THEORY.md','AUDIT120.json','STATE_RESULTS120.csv')),
 dict(id='RG-FIXED-LIFT-COMMUTATOR-82',stage=120,items=['L37','Q10'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Fixed initial conditional lift preserves current coarse block masses; TV decomposition and postwave mean bound 1-(1-TV)^4. 64 exact checkpoints,128 lifts,192 coefficient quadratures,12 direct multiset checks maxTV1.716e-16. At16 mean next-block TV b2/b4 .01298588/.01101766 despite exact current block projection. 384 independently evolved moment-table comparisons.',limit='Specified fixed disaggregation fails exact temporal composition; not a universal obstruction to all autonomous coarse maps.',evidence=ev('THEORY.md','SPATIAL120.json','SPATIAL120.csv','TABLE_DIAGNOSTIC120.csv','CHECKPOINTS120.json.gz'))]
assert not {x['id'] for x in claims}&{x['id'] for x in c['claims']}
c['claims']+=claims
assert sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==106 and sum(x['status'].startswith('OPEN') for x in c['claims'])==4
figs=[x['figure'] for x in pm['figures']]
scope='R120 free recursive temporal closure: all tested candidates fail registered long-horizon joint gate; specified fixed spatial lift does not commute. L37/Q10 remain partial.'
items=[dict(id=k,decision='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE',figures=figs,method=scope,original_science='NOT_CERTIFIED') for k in ['L37','Q10']]
dump(S/'ITEM_RECONSTRUCTION120.json',dict(status='BLOCKER_DIRECTED_CONVERGENCE',items=items,prior_report_artifacts=old,new_corrected_artifacts=[],corrected_artifacts_total=109,original_scientific_certifications=0,atlas_supplement='ATLAS_SUPPLEMENT120.html',atlas_supplement_sha256=sha(S/'ATLAS_SUPPLEMENT120.html')))
c.update(status='SCOPED_CONVERGENCE_BLOCKER_DIRECTED',accepted_subclaims=106,new_accepted_subclaims=3,new_corrected_artifacts=0,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION120.json'),scope='109 corrected scoped reports; 106 scoped claims;12 residual,4 original OPEN,2 prior negative dispositions; no final native physical certification.')
dump(S/'CONVERGENCE120.json',c)
r0=read(O/'SCIENCE_OBLIGATIONS119.json');assert len(r0['items'])==12
for x in r0['items']:
 x['R120_disposition']='PARTIAL_FREE_TEMPORAL_CANDIDATES_FAILED' if x['id'] in ('L37','Q10') else 'UNCHANGED'
 x['R120_evidence']=scope if x['id'] in ('L37','Q10') else ''
 if x['id']=='L37':x['resume']='Tested free temporal candidates failed; resume only with new structural bounded state and independent validation. Next prioritize Q06/Q19/Q20 independent thermal protocol.'
r0.update(closed_corrected_items=[],scope='12 residual,4 original OPEN,2 negative; L37 and Q10 partial; no final physical certification.')
dump(S/'SCIENCE_OBLIGATIONS120.json',r0)
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS119.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ee=[]
for x in rows:
 k=x['id'];x['R120_evidence']=scope if k in ('L37','Q10') else '';x['R120_scope_status']='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE' if k in ('L37','Q10') else ''
 if k in ('L37','Q10'):
  y=cat[k];ee.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(figs),source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R120_scope_status'],scope=scope))
assert len(rows)==121 and len(ee)==2 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows)
cw(S/'ORIGINAL_OUTPUT_PROGRESS120.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE120.csv',ee)
qm=cr(O/'QUALITY_MATRIX119.csv')
for x in qm:
 k=x['id'];x['R120_atlas']='ATLAS_SUPPLEMENT120.html' if k in ('L37','Q10') else '';x['R120_convergence_subclaims']=';'.join(z['id'] for z in claims if k in z['items']);x['R120_scope']=scope if k in ('L37','Q10') else ''
assert {x['id'] for x in qm if x['corrected_output_state'].startswith('ACCEPTED_CORRECTED')}|{'L31'}==set(old)
cw(S/'QUALITY_MATRIX120.csv',qm)
dump(S/'ITEM_CONVERGENCE120.json',dict(items=items,claims=claims,prior_negative_dispositions=negative,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX119.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE119.json'),artifact_reconstruction_sha256=sha(S/'ITEM_RECONSTRUCTION120.json')))
prev.update(figure_pairs=881,distinct_png_sha=881,files_paired=1762,current_pairs=4,prior_pairs=877,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY120.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE120.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS120.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX120.csv'),accepted_corrected_subclaims=106,final_scientific_certified=0,animation_scope='No new animation; immutable R109 and prior supplements retained.')
prev['stages'][S.name]=4
prev['original_output_evidence'].update(current=2,R55_R120_union=121,scope='121 mapped;109 corrected scoped;106 scoped claims;4 original OPEN,2 negative dispositions.')
prev['R120_supplement']=dict(counts=dict(historical_traces=8,initial_states=16,particles=512,model_wave_rows=32768,reference_waves=8192,native_events_replayed=1024,new_evaluator_boards=1380,spatial_lifts=128,quadratures=192,direct_enumerations=12,table_cases=384,scalar_checks=2048,grouped_tree_steps=1024),html_sha256=sha(S/'ATLAS_SUPPLEMENT120.html'),new_corrected_artifacts=[],remaining_original_items=12)
dump(S/'PROGRESS120.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT120.md').write_text('# RESTORE120 free recursive temporal composition and fixed lift\n\n[Current overlay](ATLAS_SUPPLEMENT120.html) · [Theory](THEORY.md) · [Residual obligations](SCIENCE_OBLIGATIONS120.json).\n\n109 corrected scoped (unchanged),106 scoped claims (+3),12 residual,4 original OPEN,2 prior negative dispositions,0 physical certifications. L37 and Q10 partial; R109 and R117 L44 canonical retained.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
node=next(n for n in dag['nodes'] if n['id']=='REPLAN-04.R')
assert 'restore120_followup' not in node
node['restore120_followup']=dict(original_items=['L37','Q10'],supplement=S.name+'/ATLAS_SUPPLEMENT120.html',accepted_subclaims=[z['id'] for z in claims],acceptance_change=[],remaining='Tested free temporal candidates failed. New structural bounded state and physical RG fixed point unresolved.')
dag.update(revision='RESTORE120_20261129',scope='Free recursive temporal composition and specified spatial lift; long-horizon candidates fail',previous_entry=dag['entry'],entry='REPLAN-06',supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE121-INDEPENDENT-THERMODYNAMIC-PROTOCOL',mainline_priorities=['R121 Q06/Q19/Q20 independent thermodynamic calibration; preserve failed closure and resume only with new structure','L37/Q10 still partial; no physical fixed point','12 residual,4 original OPEN,2 prior negative; no optimizer drift'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX120.csv',convergence_ledger='CONVERGENCE120.json',current_atlas_overlay=S.name+'/ATLAS_SUPPLEMENT120.html')
rec=dict(status='PASS_BOUNDED_FREE_RECURSION_NEGATIVE_CLOSURE',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=0,cumulative_fixed_root_histories=96664,fresh_backups=0,compatibility_replays=0,compatibility_backups=0,figures=4,animations=0,retained_pairs=881,original_evidence_items=2,original_evidence_union_R55_R120=121,original_obligations=121,corrected_report_artifact_accepted=109,new_corrected_artifacts=0,accepted_corrected_subclaims=106,new_accepted_subclaims=3,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=12,final_scientific_certified=0,native_subagent='NOT_RUN',counts=prev['R120_supplement']['counts'],remaining='L37 and Q10 partial; tested recursive closure failed; next Q06/Q19/Q20 independently calibrated thermal protocol.')
for f in ['REGISTRATION.json','THEORY_REGISTERED120.md','ORIGINAL_SOURCE120.json','SUMMARY120.json','TRAJECTORIES120.json.gz','CHECKPOINTS120.json.gz','STATE_RESULTS120.csv','SPATIAL120.json','SPATIAL120.csv','TABLE_DIAGNOSTIC120.csv','AUDIT120.json','NEW_EVAL120_0.json.gz','NEW_EVAL120_1.json.gz','CONVERGENCE120.json','SCIENCE_OBLIGATIONS120.json','ITEM_RECONSTRUCTION120.json','ORIGINAL_OUTPUT_REPORT120.md','ITEM_CONVERGENCE120.json','QUALITY_MATRIX120.csv','PLOT_MANIFEST120.json','PLOT_INVENTORY120.csv','ORIGINAL_OUTPUT_EVIDENCE120.csv','ORIGINAL_OUTPUT_PROGRESS120.csv','PROGRESS120.json','THEORY.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md','ATLAS_SUPPLEMENT120.html']:rec[f+'_sha256']=sha(S/f)
dag['restore120']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore120']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=reg['source_hashes']);dump(S/'PROVENANCE.json',prov)
assert all((S/f).is_file() for f in re.findall(r'(?:href|src)="([^"]+)"',(S/'ATLAS_SUPPLEMENT120.html').read_text()))
files=[str(p.relative_to(S)) for p in sorted(S.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in ('RUN_MANIFEST120.json','PRIOR_SNAPSHOT_VERIFY120.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json','publish120.log','backup120.log')]
manifest=dict(schema='mqft_restore120_conditional_wave_run_v1',parent=parent,status='completed_scoped',command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 recursive120.py; python3 spatial120.py; python3 audit120.py; python3 plot120.py',files={f:sha(S/f) for f in files},inputs=reg['source_hashes'],prior_raw_receipts={r['path']:r['sha256'] for r in reg['raw_receipts']},raw_receipts={},diagnostic_receipts={},software=dict(python=subprocess.check_output(['python3','--version'],text=True).strip()),limits=rec['remaining'],backup_policy='Dropbox only')
dump(S/'RUN_MANIFEST120.json',manifest)
dst=P/'research/restore120'
assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST120.json']:
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS120.csv','ORIGINAL_OUTPUT_EVIDENCE120.csv','PLOT_INVENTORY120.csv','PROGRESS120.json','QUALITY_MATRIX120.csv','CONVERGENCE120.json','ITEM_RECONSTRUCTION120.json','SCIENCE_OBLIGATIONS120.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE120_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE120_RESULTS.md')
(P/'docs/RESTORE120_ATLAS.md').write_text('# RESTORE120 current atlas overlay\n\n[Immutable R109](../research/restore109/deliverable/index.html) · [R117 L44 canonical](../research/restore117/L44_CANONICAL117.html) · [R120 current overlay](../research/restore120/ATLAS_SUPPLEMENT120.html).\n')
git('add','research/restore120','docs')
staged=git('diff','--cached','--name-only').splitlines();assert all(x.startswith(('research/restore120/','docs/')) for x in staged)
git('diff','--cached','--check','--','research/restore120/recursive120.py','research/restore120/spatial120.py','research/restore120/audit120.py','research/restore120/plot120.py','research/restore120/THEORY.md','research/restore120/RESULTS_KO.md','docs/DAG.json','docs/PROVENANCE.json')
git('commit','-m','RESTORE120: free temporal composition and fixed lift convergence decision')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain')
print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
bundle=S/'MQFT_RESTORE120_INCREMENTAL.git.bundle'
git('bundle','create',str(bundle),parent+'..main');git('bundle','verify',str(bundle))
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST120.json'),git_bundle_sha256=sha(bundle),git_bundle_scope='incremental from R119 parent; predecessor repo history required',progress_sha256=sha(S/'PROGRESS120.json'),fresh_paths=0,fresh_backups=0,figures=4,animations=0,cumulative_retained_pairs=881,original_union=121,accepted_corrected_subclaims=106,corrected_report_artifact_accepted=109,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=12,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',json.dumps(pub),flush=True)
