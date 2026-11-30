"""Integrate R125 finite predictive discriminator; preserve R69 original acceptance."""
from pathlib import Path
import csv,json,hashlib,subprocess,shutil,re
S=Path(__file__).resolve().parent
B=S.parent;O=B/'mqft_restore124_20261130';P=B/'mqft_restore39_20261125/repo';A=B/'mqft_restore69_20261126'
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
reg=read(S/'REGISTRATION.json');q=read(S/'SUMMARY125.json');v=read(S/'AUDIT125.json');pm=read(S/'PLOT_MANIFEST125.json');w=read(S/'WAVE125.json');co=read(S/'COROLLARY125.json')
parent=reg['parent'];assert parent=='4fa390c29425a39d2a01cb4592760902be8be592'
assert git('rev-parse','HEAD')==parent==git('ls-remote','origin','refs/heads/main').split()[0] and not git('status','--porcelain')
assert sha(O/'DAG.json')==reg['parent_dag_sha']==sha(P/'docs/DAG.json')
assert sha(S/'THEORY_REGISTERED125.md')==reg['contract_sha']
assert all(sha(A/f)==sha(O/f)==sha(S/f)==h for f,h in reg['authority_hashes'].items())
assert q['status']=='PASS_SCOPED_BOUNDED_WAVE_LIMIT' and v['status']=='PASS_SCOPED_SAME_AGENT_AUDIT'
assert w['cases']==64 and co['cases']==32 and q['counts']['correct_limit_closer']==48
assert all(sha(S/k)==h for k,h in {**v['inputs'],**w['files'],**q['evidence'],**pm['sources']}.items())
assert sha(S/'CRITICAL_DISCRIMINATOR125.csv')==co['file_sha']
assert all(sha(B/k)==h for k,h in reg['source_hashes'].items())
assert pm['count']==4 and pm['status']=='GENERATED_STRUCTURALLY_CHECKED'
inv=cr(O/'PLOT_INVENTORY124.csv');prev=read(O/'PROGRESS124.json')
assert len(inv)==897 and sha(O/'PLOT_INVENTORY124.csv')==prev['inventory_sha256']
for f in pm['figures']:
 a=S/'plots'/(f['figure']+'.png');b=a.with_suffix('.pdf')
 assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==901;cw(S/'PLOT_INVENTORY125.csv',inv)
c=read(O/'CONVERGENCE124.json');old=list(c['corrected_report_artifacts_accepted']);assert len(old)==109 and c['accepted_subclaims']==116
negative=c['negative_dispositions'];assert set(negative)=={'Q-RECORD-03','STAT-TRANSFER-04'}
ev=lambda *f:[S.name+'/'+x for x in f]
critical=['L07','L17','L28','Q14','Q15','Q31']
claims=[
 dict(id='SCALE-WAVE-STARTUP-93',stage=125,items=critical,status='ACCEPTED_DERIVED_AND_CHECKED',claim='Bounded deterministic frozen-wave two-type first-positive-refresh joint startup law, closed PGF, moments and exact startup TV from sequential; direct finite-n startup coupling. At omega .4 native1,1,2,4 mean2.915588, multiple positive probability .135741, TV .260735.24576 exact Bernoulli words and Wolfram exact moments.',limit='Declared fixed-weight type model, fixed bounded wave schedule; not actual native mark field, not spatial or physical criticality.',evidence=ev('THEORY.md','THEORY_REGISTERED125.md','STARTUP125.csv','AUDIT125.json')),
 dict(id='SCALE-WAVE-CRITICAL-TV-94',stage=125,items=critical,status='ACCEPTED_DERIVED_AND_CHECKED',claim='Joint endpoint TV convergence of bounded frozen-wave two-type critical law to wave-specific startup evolved by bounded-rate CTMC; supercritical joint law equals startup. Conservative full-law bound incl startup, Euler and tail.64 exact capped PMFs, all48 nonsequential closer to correct limit than sequential;59 nontrivial analytic bounds. f=.25 n2048 critical joint TV .00112330 vs wrong .15284440.14 separate uniformization and20 R124 full DP checks.',limit='Endpoint theorem under specified constant-weight, fixed type fractions and no PUCT bonus, not physical or native spatial exponent; no mesoscopic wave theorem.',evidence=ev('THEORY.md','WAVE125.json','WAVE_CASES125.csv','WAVE_PMFS125.npz','AUDIT125.json')),
 dict(id='SCALE-WAVE-LIMIT-DISCRIMINATOR-95',stage=125,items=critical,status='ACCEPTED_DERIVED_AND_CHECKED',claim='Positive-type marginal gives critical joint TV lower bound P(startup I>=2)*exp(-lambda*omega*rho), while total K=1 agrees for singleton-start sequential/native.32 finite critical corollary checks; growing-first-wave n^gamma 0<gamma<1/2 counterexample to tight bounded-start limit, exact expectation/collision controls.',limit='Defined two-type law; growing-first-wave example does not classify arbitrary growing post-start width; native transfer and physical acceptance unresolved.',evidence=ev('THEORY.md','COROLLARY125.json','CRITICAL_DISCRIMINATOR125.csv','GROWING_WIDTH125.csv','AUDIT125.json'))]
assert not {x['id'] for x in claims}&{x['id'] for x in c['claims']}
c['claims']+=claims;assert sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==119 and sum(x['status'].startswith('OPEN') for x in c['claims'])==4
scope='R125 bounded frozen-wave joint startup and critical/supercritical endpoint theorem; 64 exact finite distributions; wave-specific initial law resolves the declared control difference. Original spatial criticality and native transfer remain unresolved.'
items=[dict(id=k,decision='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE',figures=[x['figure'] for x in pm['figures'] if k in x['items']],method=scope,original_science='NOT_CERTIFIED',evidence=ev('THEORY.md','SUMMARY125.json','WAVE125.json','AUDIT125.json')) for k in critical]
dump(S/'ITEM_RECONSTRUCTION125.json',dict(status='BLOCKER_DIRECTED_CONVERGENCE',items=items,prior_report_artifacts=old,new_corrected_artifacts=[],corrected_artifacts_total=109,original_scientific_certifications=0,atlas_supplement='ATLAS_SUPPLEMENT125.html',atlas_supplement_sha256=sha(S/'ATLAS_SUPPLEMENT125.html')))
c.update(status='SCOPED_CONVERGENCE_BLOCKER_DIRECTED',accepted_subclaims=119,new_accepted_subclaims=3,new_corrected_artifacts=0,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION125.json'),scope='109 corrected scoped reports;119 scoped claims;12 residual,4 original OPEN,2 prior negative dispositions; no final native physical certification.')
dump(S/'CONVERGENCE125.json',c)
r0=read(O/'SCIENCE_OBLIGATIONS124.json');assert len(r0['items'])==12
for x in r0['items']:
 k=x['id'];x['R125_disposition']='PARTIAL_BOUNDED_WAVE_CONTROL_LIMIT_NATIVE_SPATIAL_UNRESOLVED' if k in critical else 'UNCHANGED';x['R125_evidence']=scope if k in critical else ''
 if k in critical:x['resume']='R126: original spatial response and allocation-null separation; inspect R76/R87/R116 and original acceptance first; new spatial falsifier only, no repeat nonspatial discovery scans. Native return closure requires independent new structure.'
r0.update(closed_corrected_items=[],scope='12 residual,4 original OPEN,2 prior negatives.6 critical items gain bounded-wave control limit and discriminator; original physical acceptance unchanged.')
dump(S/'SCIENCE_OBLIGATIONS125.json',r0)
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS124.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ee=[]
for x in rows:
 k=x['id'];x['R125_evidence']=scope if k in critical else '';x['R125_scope_status']='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE' if k in critical else ''
 if k in critical:
  y=cat[k];fs=[z['figure'] for z in pm['figures'] if k in z['items']]
  ee.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(fs),evidence_files='THEORY.md;SUMMARY125.json;WAVE125.json',source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R125_scope_status'],scope=scope))
assert len(rows)==121 and len(ee)==6 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows)
cw(S/'ORIGINAL_OUTPUT_PROGRESS125.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE125.csv',ee)
qm=cr(O/'QUALITY_MATRIX124.csv')
for x in qm:
 k=x['id'];x['R125_atlas']='ATLAS_SUPPLEMENT125.html' if k in critical else '';x['R125_convergence_subclaims']=';'.join(z['id'] for z in claims if k in z['items']);x['R125_scope']=scope if k in critical else ''
assert {x['id'] for x in qm if x['corrected_output_state'].startswith('ACCEPTED_CORRECTED')}|{'L31'}==set(old)
cw(S/'QUALITY_MATRIX125.csv',qm)
dump(S/'ITEM_CONVERGENCE125.json',dict(items=items,claims=claims,prior_negative_dispositions=negative,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX124.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE124.json'),artifact_reconstruction_sha256=sha(S/'ITEM_RECONSTRUCTION125.json')))
prev.update(figure_pairs=901,distinct_png_sha=901,files_paired=1802,current_pairs=4,prior_pairs=897,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY125.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE125.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS125.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX125.csv'),accepted_corrected_subclaims=119,final_scientific_certified=0,animation_scope='No new animation; immutable R109 and prior supplements retained.')
prev['stages'][S.name]=4;prev['original_output_evidence'].update(current=6,R55_R125_union=121,scope='121 mapped;109 corrected scoped;119 scoped claims;4 original OPEN,2 prior negative dispositions.')
prev['R125_supplement']=dict(counts=q['counts'],html_sha256=sha(S/'ATLAS_SUPPLEMENT125.html'),new_corrected_artifacts=[],remaining_original_items=12);dump(S/'PROGRESS125.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT125.md').write_text('# RESTORE125 original-output reconstruction supplement\n\n[Current overlay](ATLAS_SUPPLEMENT125.html) · [Theory](THEORY.md) · [Results](RESULTS_KO.md) · [Residuals](SCIENCE_OBLIGATIONS125.json).\n\n109/121 corrected scoped;119 scoped claims (+3),12 residual,4 OPEN,2 prior negatives,0 final physical certification. 901 scientific plot pairs (+4). Six critical items gain a bounded-wave control limit; native spatial identification remains unresolved.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
node=next(n for n in dag['nodes'] if n['id']=='REPLAN-04.C')
assert 'restore125_followup' not in node
node['restore125_followup']=dict(original_items=critical,supplement=S.name+'/ATLAS_SUPPLEMENT125.html',accepted_subclaims=[z['id'] for z in claims],acceptance_change=[],remaining='Bounded wave control limit resolved; native spatial criticality, order/response identification and autonomous native closure unresolved.')
dag.update(revision='RESTORE125_20261130',scope='Bounded frozen-wave startup and critical/supercritical endpoint law; native spatial criticality unresolved',previous_entry=dag['entry'],entry='REPLAN-04.C',supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE126-SPATIAL-ALLOCATION-NULL',mainline_priorities=['R126 inspect original spatial order and response, exact conditional allocation-null separation and a genuinely new spatial discriminator','Do not repeat nonspatial size scans; preserve R124 free-forecast negative evidence','12 residual,4 original OPEN,2 prior negatives; no optimization drift'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX125.csv',convergence_ledger='CONVERGENCE125.json',current_atlas_overlay=S.name+'/ATLAS_SUPPLEMENT125.html')
rec=dict(status='PASS_SCOPED_FIRST_FIELD_PARTIAL_TRANSFER',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=0,cumulative_fixed_root_histories=96680,fresh_backups=0,field_wrapper_searches=0,compatibility_replays=0,compatibility_backups=0,figures=4,animations=0,retained_pairs=901,original_evidence_items=6,original_evidence_union_R55_R125=121,original_obligations=121,corrected_report_artifact_accepted=109,new_corrected_artifacts=0,accepted_corrected_subclaims=119,new_accepted_subclaims=3,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=12,final_scientific_certified=0,native_subagent='NOT_RUN',counts=q['counts'],remaining='Declared bounded-wave limit resolved; actual spatial order and response identification, native closure, physical thermal and action calibration unresolved.')
for f in ['REGISTRATION.json','THEORY_REGISTERED125.md','ORIGINAL_SOURCE125.json','SUMMARY125.json','WAVE125.json','WAVE_CASES125.csv','WAVE_PMFS125.npz','STARTUP125.csv','GROWING_WIDTH125.csv','COROLLARY125.json','CRITICAL_DISCRIMINATOR125.csv','AUDIT125.json','CONVERGENCE125.json','SCIENCE_OBLIGATIONS125.json','ITEM_RECONSTRUCTION125.json','ORIGINAL_OUTPUT_REPORT125.md','ITEM_CONVERGENCE125.json','QUALITY_MATRIX125.csv','PLOT_MANIFEST125.json','PLOT_INVENTORY125.csv','ORIGINAL_OUTPUT_EVIDENCE125.csv','ORIGINAL_OUTPUT_PROGRESS125.csv','PROGRESS125.json','THEORY.md','RESULTS_KO.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md','STAGE_LEDGER.md','ATLAS_SUPPLEMENT125.html']:rec[f+'_sha256']=sha(S/f)
dag['restore125']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore125']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=reg['source_hashes'],scientific_authority_hashes=reg['authority_hashes']);dump(S/'PROVENANCE.json',prov)
(S/'CHECKPOINT.md').write_text('# RESTORE125 closeout\nRegistered theory and64 finite laws completed. Same-agent exact-word and independent algorithm checks, corollary32 and four structural plot pairs complete. C10 integration and post-commit receipts. R126 not executed.\n')
assert all((S/f).is_file() for f in re.findall(r'(?:href|src)="([^"]+)"',(S/'ATLAS_SUPPLEMENT125.html').read_text()))
excluded={'RUN_MANIFEST125.json','PRIOR_SNAPSHOT_VERIFY125.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json','publish125.log','backup125.log'}
files=[str(p.relative_to(S)) for p in sorted(S.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in excluded and not p.name.endswith(('.part','.tmp'))]
assert not any('git.bundle' in f for f in files)
manifest=dict(schema='mqft_restore125_frozen_wave_limit_v1',parent=parent,status='completed_scoped_science',commands=['OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 wave125.py','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 audit125.py','OPENBLAS_NUM_THREADS=1 python3 corollary125.py','OPENBLAS_NUM_THREADS=1 python3 plot125.py'],files={f:sha(S/f) for f in files},inputs=reg['source_hashes'],prior_raw_receipts={},raw_receipts={},diagnostic_receipts={},software=dict(python=subprocess.check_output(['python3','--version'],text=True).strip()),limits=rec['remaining'],backup_policy='Dropbox only',operational_closeout='Post-commit receipts; no new native history.')
dump(S/'RUN_MANIFEST125.json',manifest)
dst=P/'research/restore125';assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST125.json']:
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS125.csv','ORIGINAL_OUTPUT_EVIDENCE125.csv','PLOT_INVENTORY125.csv','PROGRESS125.json','QUALITY_MATRIX125.csv','CONVERGENCE125.json','ITEM_RECONSTRUCTION125.json','SCIENCE_OBLIGATIONS125.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE125_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE125_RESULTS.md')
(P/'docs/RESTORE125_ATLAS.md').write_text('# RESTORE125 current atlas\n\n[Immutable R109](../research/restore109/deliverable/index.html) · [R117 L44 canonical](../research/restore117/L44_CANONICAL117.html) · [R125 supplement](../research/restore125/ATLAS_SUPPLEMENT125.html).\n\n109/121 corrected scoped;119 claims;12 residual;0 final physical certifications.901 plot pairs.\n')
git('add','research/restore125','docs');assert all(x.startswith(('research/restore125/','docs/')) for x in git('diff','--cached','--name-only').splitlines())
assert all(sha(dst/f)==h for f,h in manifest['files'].items())
git('diff','--cached','--check','--',*[f'research/restore125/{f}' for f in files if f.endswith('.py')],'research/restore125/THEORY.md','research/restore125/RESULTS_KO.md','docs/DAG.json','docs/PROVENANCE.json')
git('commit','-m','RESTORE125: bounded frozen-wave startup and critical joint limit')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain')
print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
bundle=S/'MQFT_RESTORE125_INCREMENTAL.git.bundle';git('bundle','create',str(bundle),parent+'..main');git('bundle','verify',str(bundle))
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST125.json'),git_bundle_sha256=sha(bundle),git_bundle_scope='incremental from R124 parent; predecessor repo history required',progress_sha256=sha(S/'PROGRESS125.json'),fresh_paths=0,fresh_backups=0,field_wrapper_searches=0,figures=4,animations=0,cumulative_retained_pairs=901,original_union=121,accepted_corrected_subclaims=119,corrected_report_artifact_accepted=109,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=12,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',json.dumps(pub),flush=True)
