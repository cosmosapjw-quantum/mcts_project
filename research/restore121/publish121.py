from pathlib import Path
import csv,json,hashlib,subprocess,shutil,zipfile,re
S=Path(__file__).resolve().parent;B=S.parent;O=B/'mqft_restore120_20261129';P=B/'mqft_restore39_20261125/repo';A=B/'mqft_restore69_20261126'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n')
def cr(p):
 with p.open() as f:return list(csv.DictReader(f))
def cw(p,r):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(r[0]),lineterminator='\n');w.writeheader();w.writerows(r)
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
reg=read(S/'REGISTRATION.json');q=read(S/'SUMMARY121.json');v=read(S/'AUDIT121.json');pm=read(S/'PLOT_MANIFEST121.json')
parent=reg['parent'];assert git('rev-parse','HEAD')==parent==git('ls-remote','origin','refs/heads/main').split()[0] and not git('status','--porcelain')
assert sha(O/'DAG.json')==reg['parent_dag_sha']==sha(P/'docs/DAG.json')
assert sha(S/'THEORY_REGISTERED121.md')==reg['contract_sha']
assert all(sha(A/f)==sha(O/f)==sha(S/f)==h for f,h in reg['authority_hashes'].items())
assert q['status']==v['status']=='PASS_BOUNDED'
assert (q['contexts'],q['protocols'],q['control_rows'],q['independent_samples_per_direction'])==(96,192,480,786432)
assert q['fixed_nonzero']==384 and q['calibrated_compatible']==480
assert all(x['min_hidden']>0 for x in q['groups']) and v['sample_paths_checked']==1572864
assert all(sha(B/k)==h for k,h in reg['source_hashes'].items())
assert all(sha(B/r['path'])==r['sha256'] for r in reg['raw_receipts'])
assert sha(S/'PATHS121.npz')==q['paths_sha']
assert all(sha(S/f)==h for f,h in pm['sources'].items())
inv=cr(O/'PLOT_INVENTORY120.csv');prev=read(O/'PROGRESS120.json');assert len(inv)==881 and sha(O/'PLOT_INVENTORY120.csv')==prev['inventory_sha256']
for f in pm['figures']:
 a=S/'plots'/(f['figure']+'.png');b=a.with_suffix('.pdf');assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==885;cw(S/'PLOT_INVENTORY121.csv',inv)
c=read(O/'CONVERGENCE120.json');old=list(c['corrected_report_artifacts_accepted']);assert len(old)==109 and not {'Q06','Q19','Q20'}&set(old)
negative=c['negative_dispositions'];assert set(negative)=={'Q-RECORD-03','STAT-TRANSFER-04'}
ev=lambda *f:[S.name+'/'+x for x in f]
claims=[
 dict(id='THERMO-CHANNEL-CALIBRATION-83',stage=121,items=['Q06','Q19'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Declared software energy meter and independent bath calibration (12288 energy samples,786432 fit and393216 heldout bath shots). 96 actual native frozen pair contexts; 480 declared intervention cases. Known two-channel architecture identifies mixture except zero gap, fixed mixture cannot match intermediate logistic on open interval; all384 nonzero-control fixed-mixture cases fail exact match. Calibrated mixture compatibility480/480; maximum inverse separation991.901.',limit='Software metrology only, declared native score-to-energy map not physically measured. No native physical calibration.',evidence=ev('THEORY.md','CALIBRATION121.json','ENERGY_METER121.npz','NATIVE121.json','CONTROLS121.csv','AUDIT121.json')),
 dict(id='THERMO-RESERVOIR-IDENTIFICATION-84',stage=121,items=['Q06','Q19','Q20'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Single bath and scheduled two-bath model have identical full visible F/R paths and work law for same declared Hamiltonian, but distinct reservoir heat and entropy. Exact marked path ratio and conditional KL decomposition. 192 protocols and98304 marked paths/direction; visible TV2.039e-16, hidden entropy mean open .419023, cyclic .525478 nat, strictly positive in tested cases. Exact stationary rational heat control 2/45.',limit='Externally prescribed scheduled mixture; not fixed passive bath or native physical engine. No universal strong no-go.',evidence=ev('THEORY.md','SUMMARY121.json','PATHS121.npz','PROTOCOLS121.csv','AUDIT121.json')),
 dict(id='THERMO-MARKED-OVERLAP-85',stage=121,items=['Q19','Q20'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Work-only and full entropy IFT estimators differ under identical visible work law: cyclic population ESS fraction .302702 vs .0172207, min full sample ESS9.484/4096. 1572864 independent F/R sample paths, all sampled first laws checked;8192 scalar paths/direction; finite rare-weight failures preserved.',limit='Declared finite software protocol, not actual native heat or asymptotic rate.',evidence=ev('THEORY.md','SUMMARY121.json','PATHS121.npz','PROTOCOLS121.csv','AUDIT121.json'))]
assert not {x['id'] for x in claims}&{x['id'] for x in c['claims']}
c['claims']+=claims
assert sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==109 and sum(x['status'].startswith('OPEN') for x in c['claims'])==4
figs=[x['figure'] for x in pm['figures']]
scope='R121 declared calibrated software controller: identical visible forward/reverse work law does not identify reservoir-resolved heat/entropy. Q06/Q19/Q20 partial; physical transducer and native reverse missing.'
items=[dict(id=k,decision='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE',figures=figs,method=scope,original_science='NOT_CERTIFIED') for k in ['Q06','Q19','Q20']]
dump(S/'ITEM_RECONSTRUCTION121.json',dict(status='BLOCKER_DIRECTED_CONVERGENCE',items=items,prior_report_artifacts=old,new_corrected_artifacts=[],corrected_artifacts_total=109,original_scientific_certifications=0,atlas_supplement='ATLAS_SUPPLEMENT121.html',atlas_supplement_sha256=sha(S/'ATLAS_SUPPLEMENT121.html')))
c.update(status='SCOPED_CONVERGENCE_BLOCKER_DIRECTED',accepted_subclaims=109,new_accepted_subclaims=3,new_corrected_artifacts=0,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION121.json'),scope='109 corrected scoped reports; 109 scoped claims;12 residual,4 original OPEN,2 prior negative dispositions; no final native physical certification.')
dump(S/'CONVERGENCE121.json',c)
r0=read(O/'SCIENCE_OBLIGATIONS120.json');assert len(r0['items'])==12
for x in r0['items']:
 x['R121_disposition']='PARTIAL_DECLARED_RESERVOIR_IDENTIFICATION_PHYSICAL_CALIBRATION_MISSING' if x['id'] in ('Q06','Q19','Q20') else 'UNCHANGED'
 x['R121_evidence']=scope if x['id'] in ('Q06','Q19','Q20') else ''
 if x['id'] in ('Q06','Q19','Q20'):x['resume']='Require independently observed native physical energy, bath labels or channel heat and implemented physical reversal; otherwise external measurement blocker, pivot to new critical control.'
r0.update(closed_corrected_items=[],scope='12 residual,4 original OPEN,2 negative; Q06/Q19/Q20 partial; no final physical certification.')
dump(S/'SCIENCE_OBLIGATIONS121.json',r0)
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS120.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ee=[]
for x in rows:
 k=x['id'];x['R121_evidence']=scope if k in ('Q06','Q19','Q20') else '';x['R121_scope_status']='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE' if k in ('Q06','Q19','Q20') else ''
 if k in ('Q06','Q19','Q20'):
  y=cat[k];ee.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(figs),source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R121_scope_status'],scope=scope))
assert len(rows)==121 and len(ee)==3 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows)
cw(S/'ORIGINAL_OUTPUT_PROGRESS121.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE121.csv',ee)
qm=cr(O/'QUALITY_MATRIX120.csv')
for x in qm:
 k=x['id'];x['R121_atlas']='ATLAS_SUPPLEMENT121.html' if k in ('Q06','Q19','Q20') else '';x['R121_convergence_subclaims']=';'.join(z['id'] for z in claims if k in z['items']);x['R121_scope']=scope if k in ('Q06','Q19','Q20') else ''
assert {x['id'] for x in qm if x['corrected_output_state'].startswith('ACCEPTED_CORRECTED')}|{'L31'}==set(old)
cw(S/'QUALITY_MATRIX121.csv',qm)
dump(S/'ITEM_CONVERGENCE121.json',dict(items=items,claims=claims,prior_negative_dispositions=negative,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX120.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE120.json'),artifact_reconstruction_sha256=sha(S/'ITEM_RECONSTRUCTION121.json')))
prev.update(figure_pairs=885,distinct_png_sha=885,files_paired=1770,current_pairs=4,prior_pairs=881,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY121.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE121.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS121.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX121.csv'),accepted_corrected_subclaims=109,final_scientific_certified=0,animation_scope='No new animation; immutable R109 and prior supplements retained.')
prev['stages'][S.name]=4
prev['original_output_evidence'].update(current=3,R55_R121_union=121,scope='121 mapped;109 corrected scoped;109 scoped claims;4 original OPEN,2 negative dispositions.')
prev['R121_supplement']=dict(counts=dict(native_histories=24,native_events_replayed=3072,contexts=96,control_rows=480,protocols=192,exact_marked_paths_per_direction=98304,independent_samples_per_direction=786432,software_energy_shots=12288,software_bath_fit_shots=786432,software_bath_heldout_shots=393216,scalar_paths_per_direction=8192),html_sha256=sha(S/'ATLAS_SUPPLEMENT121.html'),new_corrected_artifacts=[],remaining_original_items=12)
dump(S/'PROGRESS121.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT121.md').write_text('# RESTORE121 reservoir identification and independent software calibration\n\n[Current overlay](ATLAS_SUPPLEMENT121.html) · [Theory](THEORY.md) · [Residual obligations](SCIENCE_OBLIGATIONS121.json).\n\n109 corrected scoped (unchanged),109 scoped claims (+3),12 residual,4 original OPEN,2 prior negative dispositions,0 physical certifications. Q06/Q19/Q20 partial; R109 and R117 L44 canonical retained.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
node=next(n for n in dag['nodes'] if n['id']=='REPLAN-06')
assert 'restore121_followup' not in node
node['restore121_followup']=dict(original_items=['Q06','Q19','Q20'],supplement=S.name+'/ATLAS_SUPPLEMENT121.html',accepted_subclaims=[z['id'] for z in claims],acceptance_change=[],remaining='Independent native physical energy, reservoir channel heat and physical reversal unresolved.')
dag.update(revision='RESTORE121_20261130',scope='Declared two-bath observational equivalence with independent software calibration; physical native identification remains open',previous_entry=dag['entry'],entry='REPLAN-06',supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE122-RESERVOIR-DISCRIMINATOR-OR-CRITICAL-PIVOT',mainline_priorities=['R122 seek independent physical transducer, channel record and reverse; if absent preserve blocker and pivot to new critical control','Q06/Q19/Q20 still partial; no physical native thermal calibration','12 residual,4 original OPEN,2 prior negative; no optimizer drift'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX121.csv',convergence_ledger='CONVERGENCE121.json',current_atlas_overlay=S.name+'/ATLAS_SUPPLEMENT121.html')
rec=dict(status='PASS_BOUNDED_RESERVOIR_IDENTIFICATION',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=0,cumulative_fixed_root_histories=96664,fresh_backups=0,compatibility_replays=0,compatibility_backups=0,figures=4,animations=0,retained_pairs=885,original_evidence_items=3,original_evidence_union_R55_R121=121,original_obligations=121,corrected_report_artifact_accepted=109,new_corrected_artifacts=0,accepted_corrected_subclaims=109,new_accepted_subclaims=3,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=12,final_scientific_certified=0,native_subagent='NOT_RUN',counts=prev['R121_supplement']['counts'],remaining='Q06/Q19/Q20 partial; physical native energy, channel heat and reversal unestablished.')
for f in ['REGISTRATION.json','THEORY_REGISTERED121.md','ORIGINAL_SOURCE121.json','SUMMARY121.json','NATIVE121.json','CALIBRATION121.json','ENERGY_METER121.npz','PATHS121.npz','CONTROLS121.csv','PROTOCOLS121.csv','AUDIT121.json','CONVERGENCE121.json','SCIENCE_OBLIGATIONS121.json','ITEM_RECONSTRUCTION121.json','ORIGINAL_OUTPUT_REPORT121.md','ITEM_CONVERGENCE121.json','QUALITY_MATRIX121.csv','PLOT_MANIFEST121.json','PLOT_INVENTORY121.csv','ORIGINAL_OUTPUT_EVIDENCE121.csv','ORIGINAL_OUTPUT_PROGRESS121.csv','PROGRESS121.json','THEORY.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md','ATLAS_SUPPLEMENT121.html']:rec[f+'_sha256']=sha(S/f)
dag['restore121']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore121']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=reg['source_hashes']);dump(S/'PROVENANCE.json',prov)
assert all((S/f).is_file() for f in re.findall(r'(?:href|src)="([^"]+)"',(S/'ATLAS_SUPPLEMENT121.html').read_text()))
files=[str(p.relative_to(S)) for p in sorted(S.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in ('RUN_MANIFEST121.json','PRIOR_SNAPSHOT_VERIFY121.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json','publish121.log','backup121.log')]
manifest=dict(schema='mqft_restore121_conditional_wave_run_v1',parent=parent,status='completed_scoped',command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 thermo121.py; python3 audit121.py; python3 plot121.py',files={f:sha(S/f) for f in files},inputs=reg['source_hashes'],prior_raw_receipts={r['path']:r['sha256'] for r in reg['raw_receipts']},raw_receipts={},diagnostic_receipts={},software=dict(python=subprocess.check_output(['python3','--version'],text=True).strip()),limits=rec['remaining'],backup_policy='Dropbox only')
dump(S/'RUN_MANIFEST121.json',manifest)
dst=P/'research/restore121'
assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST121.json']:
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS121.csv','ORIGINAL_OUTPUT_EVIDENCE121.csv','PLOT_INVENTORY121.csv','PROGRESS121.json','QUALITY_MATRIX121.csv','CONVERGENCE121.json','ITEM_RECONSTRUCTION121.json','SCIENCE_OBLIGATIONS121.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE121_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE121_RESULTS.md')
(P/'docs/RESTORE121_ATLAS.md').write_text('# RESTORE121 current atlas overlay\n\n[Immutable R109](../research/restore109/deliverable/index.html) · [R117 L44 canonical](../research/restore117/L44_CANONICAL117.html) · [R121 current overlay](../research/restore121/ATLAS_SUPPLEMENT121.html).\n')
git('add','research/restore121','docs')
staged=git('diff','--cached','--name-only').splitlines();assert all(x.startswith(('research/restore121/','docs/')) for x in staged)
git('diff','--cached','--check','--','research/restore121/thermo121.py','research/restore121/audit121.py','research/restore121/plot121.py','research/restore121/THEORY.md','research/restore121/RESULTS_KO.md','docs/DAG.json','docs/PROVENANCE.json')
git('commit','-m','RESTORE121: independently calibrated software reservoir identifiability')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain')
print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
bundle=S/'MQFT_RESTORE121_INCREMENTAL.git.bundle'
git('bundle','create',str(bundle),parent+'..main');git('bundle','verify',str(bundle))
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST121.json'),git_bundle_sha256=sha(bundle),git_bundle_scope='incremental from R120 parent; predecessor repo history required',progress_sha256=sha(S/'PROGRESS121.json'),fresh_paths=0,fresh_backups=0,figures=4,animations=0,cumulative_retained_pairs=885,original_union=121,accepted_corrected_subclaims=109,corrected_report_artifact_accepted=109,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=12,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',json.dumps(pub),flush=True)
