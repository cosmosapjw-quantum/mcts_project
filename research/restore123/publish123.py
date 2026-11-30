"""Integrate R123 finite predictive discriminator; preserve R69 original acceptance."""
from pathlib import Path
import csv,json,hashlib,subprocess,shutil,re
S=Path(__file__).resolve().parent
B=S.parent;O=B/'mqft_restore122_20261130';P=B/'mqft_restore39_20261125/repo';A=B/'mqft_restore69_20261126'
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
reg=read(S/'REGISTRATION.json');q=read(S/'SUMMARY123.json');v=read(S/'AUDIT123.json');pm=read(S/'PLOT_MANIFEST123.json');e=read(S/'EVALUATION123.json');fr=read(S/'FORECAST_RECEIPT123.json')
parent=reg['parent'];assert parent=='3f7dca0ed678178c58995f14a7b840ab09179bb3'
assert git('rev-parse','HEAD')==parent==git('ls-remote','origin','refs/heads/main').split()[0] and not git('status','--porcelain')
assert sha(O/'DAG.json')==reg['parent_dag_sha']==sha(P/'docs/DAG.json')
assert sha(S/'THEORY_REGISTERED123.md')==reg['contract_sha']
assert all(sha(A/f)==sha(O/f)==sha(S/f)==h for f,h in reg['authority_hashes'].items())
assert q['status']=='PASS_SCOPED_NEGATIVE_TRANSFER' and v['status']=='PASS_SCOPED_SAME_AGENT_AUDIT'
assert e['finite_passes']==1 and e['robust_passes']==0 and fr['simulated_draws']==20971520 and fr['particle_paths']==1310720
assert all(sha(S/k)==h for k,h in {**v['inputs'],**fr['inputs'],**e['inputs'],**e['outputs'],**q['evidence'],**pm['sources']}.items())
assert sha(S/'FORECAST123.npz')==fr['output_sha']
assert all(sha(B/k)==h for k,h in reg['source_hashes'].items())
assert len(reg['raw_receipts'])==240 and all(sha(B/r['path'])==r['sha256'] for r in reg['raw_receipts'])
assert pm['count']==4 and pm['status']=='GENERATED_STRUCTURALLY_CHECKED'
inv=cr(O/'PLOT_INVENTORY122.csv');prev=read(O/'PROGRESS122.json')
assert len(inv)==889 and sha(O/'PLOT_INVENTORY122.csv')==prev['inventory_sha256']
for f in pm['figures']:
 a=S/'plots'/(f['figure']+'.png');b=a.with_suffix('.pdf')
 assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==893;cw(S/'PLOT_INVENTORY123.csv',inv)
c=read(O/'CONVERGENCE122.json');old=list(c['corrected_report_artifacts_accepted']);assert len(old)==109 and c['accepted_subclaims']==111
negative=c['negative_dispositions'];assert set(negative)=={'Q-RECORD-03','STAT-TRANSFER-04'}
ev=lambda *f:[S.name+'/'+x for x in f]
critical=['L07','L17','L28','Q14','Q15','Q31']
claims=[
 dict(id='SCALE-FROZEN-OCCUPANCY-88',stage=123,items=critical,status='ACCEPTED_DERIVED_AND_CHECKED',claim='Positive EGF coefficient recursion for arbitrary categorical frozen discovery law and exact beta0/one-wave reference. 1440 exact PMFs; max source one-wave moment error1.333e-14; independent Fraction 576 words,15 EGF convolution prefixes,480 uniform controls. Conditional softmax error transport and monotone unseen mass response to a visited score.',limit='Frozen baseline or exact conditional wave, not free adaptive full law; perturbation bound needs a valid conditional mark coupling, no native calibrated physical parameter.',evidence=ev('THEORY.md','THEORY_REGISTERED123.md','common123.py','FORECAST_RECEIPT123.json','FORECAST123.npz','AUDIT123.json')),
 dict(id='SCALE-HETEROGENEOUS-TRANSFER-89',stage=123,items=critical,status='ACCEPTED_DERIVED_AND_CHECKED',claim='Registered retrospective fit-heldout heterogeneous empirical mark kernel with exact native root update and prior, no future targets in forecast.240 reused histories/480 prefixes,120 dev histories/33120 marks;240 validation prefixes/720 comparisons,1310720 simulated paths/20971520 draws. One of four finite gates, zero robust; beta log n h4 bias-.0777422, logloss delta+.756319 vs frozen. All5 sizes worsen logloss. Teacher-forced unseen mark mean residual+.255072 with block SE.227557 at high beta. Negative finite transfer result retained.',limit='Four geometry blocks, retrospective split and MC diagnostics, not population or universal no-go. One tiny finite-cohort improvement inconclusive; teacher-forced association not causal attribution. No native search or physical-criticality admission.',evidence=ev('THEORY.md','SUMMARY123.json','FIT123.json','EVALUATION123.json','VALIDATION_ROWS123.csv','MARK_DIAGNOSTICS123.csv','AUDIT123.json'))]
assert not {x['id'] for x in claims}&{x['id'] for x in c['claims']}
c['claims']+=claims;assert sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==113 and sum(x['status'].startswith('OPEN') for x in c['claims'])==4
scope='R123 exact frozen occupancy PMF and registered heterogeneous-mark native forecast; one finite gate, no robust gate, high-beta transfer failure. Native criticality and independent action-specific return field unresolved.'
items=[dict(id=k,decision='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE',figures=[x['figure'] for x in pm['figures'] if k in x['items']],method=scope,original_science='NOT_CERTIFIED',evidence=ev('THEORY.md','SUMMARY123.json','EVALUATION123.json','AUDIT123.json')) for k in critical]
dump(S/'ITEM_RECONSTRUCTION123.json',dict(status='BLOCKER_DIRECTED_CONVERGENCE',items=items,prior_report_artifacts=old,new_corrected_artifacts=[],corrected_artifacts_total=109,original_scientific_certifications=0,atlas_supplement='ATLAS_SUPPLEMENT123.html',atlas_supplement_sha256=sha(S/'ATLAS_SUPPLEMENT123.html')))
c.update(status='SCOPED_CONVERGENCE_BLOCKER_DIRECTED',accepted_subclaims=113,new_accepted_subclaims=2,new_corrected_artifacts=0,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION123.json'),scope='109 corrected scoped reports;113 scoped claims;12 residual,4 original OPEN,2 prior negative dispositions; no final native physical certification.')
dump(S/'CONVERGENCE123.json',c)
r0=read(O/'SCIENCE_OBLIGATIONS122.json');assert len(r0['items'])==12
for x in r0['items']:
 k=x['id'];x['R123_disposition']='PARTIAL_HETEROGENEOUS_FORECAST_ROBUST_GATE_NOT_MET' if k in critical else 'UNCHANGED';x['R123_evidence']=scope if k in critical else ''
 if k in critical:x['resume']='R124: independently determined action-specific first-discovery mark field with source-matched operational queries and prospective small geometry/seed test; derive explicit heterogeneous control only where justified. Do not retune failed R123 candidate.'
r0.update(closed_corrected_items=[],scope='12 residual,4 original OPEN,2 prior negatives.6 critical items gain finite forecasting discriminator; original physical acceptance unchanged.')
dump(S/'SCIENCE_OBLIGATIONS123.json',r0)
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS122.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ee=[]
for x in rows:
 k=x['id'];x['R123_evidence']=scope if k in critical else '';x['R123_scope_status']='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE' if k in critical else ''
 if k in critical:
  y=cat[k];fs=[z['figure'] for z in pm['figures'] if k in z['items']]
  ee.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(fs),evidence_files='THEORY.md;SUMMARY123.json;EVALUATION123.json',source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R123_scope_status'],scope=scope))
assert len(rows)==121 and len(ee)==6 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows)
cw(S/'ORIGINAL_OUTPUT_PROGRESS123.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE123.csv',ee)
qm=cr(O/'QUALITY_MATRIX122.csv')
for x in qm:
 k=x['id'];x['R123_atlas']='ATLAS_SUPPLEMENT123.html' if k in critical else '';x['R123_convergence_subclaims']=';'.join(z['id'] for z in claims if k in z['items']);x['R123_scope']=scope if k in critical else ''
assert {x['id'] for x in qm if x['corrected_output_state'].startswith('ACCEPTED_CORRECTED')}|{'L31'}==set(old)
cw(S/'QUALITY_MATRIX123.csv',qm)
dump(S/'ITEM_CONVERGENCE123.json',dict(items=items,claims=claims,prior_negative_dispositions=negative,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX122.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE122.json'),artifact_reconstruction_sha256=sha(S/'ITEM_RECONSTRUCTION123.json')))
prev.update(figure_pairs=893,distinct_png_sha=893,files_paired=1786,current_pairs=4,prior_pairs=889,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY123.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE123.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS123.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX123.csv'),accepted_corrected_subclaims=113,final_scientific_certified=0,animation_scope='No new animation; immutable R109 and prior supplements retained.')
prev['stages'][S.name]=4;prev['original_output_evidence'].update(current=6,R55_R123_union=121,scope='121 mapped;109 corrected scoped;113 scoped claims;4 original OPEN,2 prior negative dispositions.')
prev['R123_supplement']=dict(counts=q['counts'],html_sha256=sha(S/'ATLAS_SUPPLEMENT123.html'),new_corrected_artifacts=[],remaining_original_items=12);dump(S/'PROGRESS123.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT123.md').write_text('# RESTORE123 original-output reconstruction supplement\n\n[Current overlay](ATLAS_SUPPLEMENT123.html) · [Theory](THEORY.md) · [Results](RESULTS_KO.md) · [Residuals](SCIENCE_OBLIGATIONS123.json).\n\n109/121 corrected scoped;113 scoped claims (+2),12 residual,4 OPEN,2 prior negatives,0 final physical certification. 893 scientific plot pairs (+4). Six critical items gain finite forecast discrimination; no robust gate passed.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
node=next(n for n in dag['nodes'] if n['id']=='REPLAN-04.C')
assert 'restore123_followup' not in node
node['restore123_followup']=dict(original_items=critical,supplement=S.name+'/ATLAS_SUPPLEMENT123.html',accepted_subclaims=[z['id'] for z in claims],acceptance_change=[],remaining='No robust finite prediction gain; independent first-discovery field and native critical limit unresolved.')
dag.update(revision='RESTORE123_20261130',scope='Exact frozen occupancy law and failed robust heterogeneous mark bridge, physical native criticality unresolved',previous_entry=dag['entry'],entry='REPLAN-04.C',supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE124-INDEPENDENT-FIRST-DISCOVERY-MARK-FIELD',mainline_priorities=['R124 independently determined action-specific first-discovery mark field, source-matched operational queries or explicit controlled model; prospective discriminator','Do not retune R123 on validation; preserve thermal/action measurement and RG blockers','12 residual,4 original OPEN,2 prior negative; no optimization drift'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX123.csv',convergence_ledger='CONVERGENCE123.json',current_atlas_overlay=S.name+'/ATLAS_SUPPLEMENT123.html')
rec=dict(status='PASS_SCOPED_NEGATIVE_TRANSFER',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=0,cumulative_fixed_root_histories=96664,fresh_backups=0,compatibility_replays=0,compatibility_backups=0,figures=4,animations=0,retained_pairs=893,original_evidence_items=6,original_evidence_union_R55_R123=121,original_obligations=121,corrected_report_artifact_accepted=109,new_corrected_artifacts=0,accepted_corrected_subclaims=113,new_accepted_subclaims=2,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=12,final_scientific_certified=0,native_subagent='NOT_RUN',counts=q['counts'],remaining='One finite gate and zero robust gates; high-beta prediction fails. Independent first-discovery return structure, autonomous RG, physical criticality/thermal/action unresolved.')
for f in ['REGISTRATION.json','THEORY_REGISTERED123.md','ORIGINAL_SOURCE123.json','SUMMARY123.json','EXTRACT123.json','FIT123.json','FORECAST_RECEIPT123.json','FORECAST123.npz','EVALUATION123.json','AUDIT123.json','CONVERGENCE123.json','SCIENCE_OBLIGATIONS123.json','ITEM_RECONSTRUCTION123.json','ORIGINAL_OUTPUT_REPORT123.md','ITEM_CONVERGENCE123.json','QUALITY_MATRIX123.csv','PLOT_MANIFEST123.json','PLOT_INVENTORY123.csv','ORIGINAL_OUTPUT_EVIDENCE123.csv','ORIGINAL_OUTPUT_PROGRESS123.csv','PROGRESS123.json','THEORY.md','RESULTS_KO.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md','STAGE_LEDGER.md','ATLAS_SUPPLEMENT123.html']:rec[f+'_sha256']=sha(S/f)
dag['restore123']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore123']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=reg['source_hashes'],scientific_authority_hashes=reg['authority_hashes']);dump(S/'PROVENANCE.json',prov)
(S/'CHECKPOINT.md').write_text('# RESTORE123 resumed closeout\nPre-interruption extraction, fit and forecast complete; resumed with immutable receipt hashes. Evaluation and separate algorithm verification complete; four structurally checked PNG/PDF pairs. R1–R10/C1–C9 done in registered scope; scientific C10 package integrated. Publication and verified backup/cleanup recorded separately. R124 not executed.\n')
assert all((S/f).is_file() for f in re.findall(r'(?:href|src)="([^"]+)"',(S/'ATLAS_SUPPLEMENT123.html').read_text()))
excluded={'RUN_MANIFEST123.json','PRIOR_SNAPSHOT_VERIFY123.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json','publish123.log','backup123.log'}
files=[str(p.relative_to(S)) for p in sorted(S.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in excluded and not p.name.endswith(('.part','.tmp'))]
assert not any('git.bundle' in f for f in files)
manifest=dict(schema='mqft_restore123_heterogeneous_discovery_v1',parent=parent,status='completed_scoped_science',commands=['OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 extract123.py','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 forecast123.py','OPENBLAS_NUM_THREADS=1 python3 evaluate123.py','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 audit123.py','OPENBLAS_NUM_THREADS=1 python3 plot123.py'],files={f:sha(S/f) for f in files},inputs=reg['source_hashes'],prior_raw_receipts={r['path']:r['sha256'] for r in reg['raw_receipts']},raw_receipts={},diagnostic_receipts={},software=dict(python=subprocess.check_output(['python3','--version'],text=True).strip()),limits=rec['remaining'],backup_policy='Dropbox only',operational_closeout='Post-commit receipts; no new native histories.')
dump(S/'RUN_MANIFEST123.json',manifest)
dst=P/'research/restore123';assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST123.json']:
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS123.csv','ORIGINAL_OUTPUT_EVIDENCE123.csv','PLOT_INVENTORY123.csv','PROGRESS123.json','QUALITY_MATRIX123.csv','CONVERGENCE123.json','ITEM_RECONSTRUCTION123.json','SCIENCE_OBLIGATIONS123.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE123_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE123_RESULTS.md')
(P/'docs/RESTORE123_ATLAS.md').write_text('# RESTORE123 current atlas\n\n[Immutable R109](../research/restore109/deliverable/index.html) · [R117 L44 canonical](../research/restore117/L44_CANONICAL117.html) · [R123 supplement](../research/restore123/ATLAS_SUPPLEMENT123.html).\n\n109/121 corrected scoped;113 claims;12 residual;0 final physical certifications.893 plot pairs.\n')
git('add','research/restore123','docs');assert all(x.startswith(('research/restore123/','docs/')) for x in git('diff','--cached','--name-only').splitlines())
assert all(sha(dst/f)==h for f,h in manifest['files'].items())
git('diff','--cached','--check','--',*[f'research/restore123/{f}' for f in files if f.endswith('.py')],'research/restore123/THEORY.md','research/restore123/RESULTS_KO.md','docs/DAG.json','docs/PROVENANCE.json')
git('commit','-m','RESTORE123: heterogeneous discovery forecast and negative robust transfer')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain')
print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
bundle=S/'MQFT_RESTORE123_INCREMENTAL.git.bundle';git('bundle','create',str(bundle),parent+'..main');git('bundle','verify',str(bundle))
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST123.json'),git_bundle_sha256=sha(bundle),git_bundle_scope='incremental from R122 parent; predecessor repo history required',progress_sha256=sha(S/'PROGRESS123.json'),fresh_paths=0,fresh_backups=0,figures=4,animations=0,cumulative_retained_pairs=893,original_union=121,accepted_corrected_subclaims=113,corrected_report_artifact_accepted=109,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=12,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',json.dumps(pub),flush=True)
