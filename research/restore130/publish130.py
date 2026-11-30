"""Publish R130; derive report acceptance delta from checked item decisions."""
from pathlib import Path
import csv,json,hashlib,subprocess,shutil
S=Path(__file__).resolve().parent;B=S.parent;O=B/'mqft_restore129_20261130';P=B/'mqft_restore39_20261125/repo';A=B/'mqft_restore69_20261126'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(8<<20),b''):h.update(x)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')
def cr(p):
 with p.open() as f:return list(csv.DictReader(f))
def cw(p,r):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(r[0]),lineterminator='\n');w.writeheader();w.writerows(r)
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
reg=read(S/'REGISTRATION.json');q=read(S/'SUMMARY130.json');v=read(S/'AUDIT130.json');pm=read(S/'PLOT_MANIFEST130.json');w=read(S/'COMPUTATION130.json');reports=read(S/'ITEM_REPORTS130.json');sup=read(S/'SUPPLEMENT130.json')
parent=reg['parent'];assert parent==git('rev-parse','HEAD')==git('ls-remote','origin','refs/heads/main').split()[0] and not git('status','--porcelain')
assert sha(O/'DAG.json')==reg['parent_dag_sha']==sha(P/'docs/DAG.json')
assert sha(S/'THEORY_REGISTERED130.md')==reg['contract_sha'] and sha(S/'HARNESS_CORRECTION.md')==reg['harness_sha']
assert all(sha(A/f)==sha(O/f)==sha(S/f)==h for f,h in reg['authority_hashes'].items())
assert all(sha(S/k)==h for k,h in {**w['files'],**v['files'],**v['inputs'],**q['evidence'],**pm['sources']}.items())
assert all(sha(B/k)==h for k,h in reg['source_hashes'].items())
assert sha(B/sup['calibration']['path'])==sup['calibration']['sha256']
assert w['status']=='PASS_SCOPED_REFERENCE_COMPLEMENT' and v['status']=='PASS_SCOPED_SAME_AGENT_AUDIT'
c=read(O/'CONVERGENCE129.json');old=list(c['corrected_report_artifacts_accepted']);prior=read(O/'PROGRESS129.json')
original=cr(S/'ORIGINAL_TARGET_CATALOG.csv');ids={r['id'] for r in original};assert len(ids)==121
assert set(old)==set(prior['corrected_report_artifact_accepted']) and len(old)==len(set(old))
physical=read(O/'SCIENCE_OBLIGATIONS129.json');physical_ids={z['id'] for z in physical['items']};assert physical_ids==ids-set(old)
items=reports['items'];assert len(items)==len({z['id'] for z in items}) and set(z['id'] for z in items)<=physical_ids
for z in items:
 assert sha(S/z['report'])==z['report_sha'] and z['original_science']=='NOT_CERTIFIED' and z['criteria']
 assert (z['decision'].startswith('ACCEPTED_CORRECTED'))==all(t['met'] for t in z['criteria'])
 f=z['figure_hashes'];assert sha(S/'plots'/(f['figure']+'.png'))==f['png_sha'] and sha(S/'plots'/(f['figure']+'.pdf'))==f['pdf_sha']
delta=[z['id'] for z in items if z['decision'].startswith('ACCEPTED_CORRECTED')]
assert delta==reports['new_corrected_artifacts']==q['new_corrected_artifacts'] and not set(old)&set(delta)
accepted=old+delta;remain=sorted(ids-set(accepted));N=len(accepted);M=len(remain);Pcount=len(physical_ids)
inv=cr(O/'PLOT_INVENTORY129.csv');assert len(inv)==prior['figure_pairs'] and sha(O/'PLOT_INVENTORY129.csv')==prior['inventory_sha256']
for f in pm['figures']:
 a=S/'plots'/(f['figure']+'.png');b=a.with_suffix('.pdf');assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
pairs=len(inv);assert pairs==len({x['png_sha'] for x in inv});cw(S/'PLOT_INVENTORY130.csv',inv)
ev=lambda *f:[S.name+'/'+x for x in f]
claims=[
 dict(id='SCALE-TRANSFER-SPECTRAL-107',stage=130,items=['Q31'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Explicit finite-width symmetric positive transfer operator, Perron row Markov action and entropy rate, coherent PF row state half-cut entropy, spectral gap and spin correlation length, uniform field response via odd-sector solve.18 cases,7 dense controls and18 independent Walsh residuals. Kc L12->14 effective gap exponent1.00506 and chi1.75594.',limit='Declared infinite cylinder, not native Hamiltonian, physical action, real time, entanglement identification, or independent asymptotic exponent. Gap and xi inverse in checked sector.',evidence=ev('THEORY.md','TRANSFER130.csv','TRANSFER_STATES130.npz','TRANSFER_SLOPES130.json','AUDIT130.json')),
 dict(id='SCALE-REFERENCE-DYNAMICS-108',stage=130,items=['L17','Q14'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Explicit reversible SW chain with stationary zero algorithmic entropy production.66 independently seeded chains,540672 recorded sweeps, finite truncated autocorrelation at windows32/64; Kc bond tau64 L8 2.55469 to L64 4.92374, finite power/log heldout diagnostics.706 exact bond patterns and132 direct ACF readbacks.',limit='Reference algorithmic clock, no exact IAT or certified asymptotic z, no native physical entropy production or time calibration.',evidence=ev('THEORY.md','DYNAMIC130.json','DYNAMIC_SERIES130.npz','DYNAMIC_COMPARISON130.json','SUPPLEMENT130.json','AUDIT130.json'))]
assert not {z['id'] for z in claims}&{z['id'] for z in c['claims']}
c['claims']+=claims;nc=sum(z['status'].startswith('ACCEPTED') for z in c['claims']);op=sum(z['status'].startswith('OPEN') for z in c['claims'])
negative=c['negative_dispositions'];assert op==4 and len(negative)==2
scope=f'{N}/121 corrected scoped reports, {M} remaining report obligations; {Pcount} original physical obligations retained; {nc} scoped claims, {op} OPEN, {len(negative)} prior negatives; zero final physical certifications.'
dump(S/'ITEM_RECONSTRUCTION130.json',dict(status='EVIDENCE_DERIVED_SCOPED_RECONSTRUCTION',items=items,prior_report_artifacts=old,new_corrected_artifacts=delta,new_scoped_replacement_reports=len(items),corrected_artifacts_total=N,remaining_artifact_ids=remain,original_physical_obligation_ids=sorted(physical_ids),original_scientific_certifications=0,atlas_supplement='ATLAS_SUPPLEMENT130.html',atlas_supplement_sha256=sha(S/'ATLAS_SUPPLEMENT130.html')))
c.update(status='SCOPED_CONVERGENCE_EVIDENCE_DERIVED',accepted_subclaims=nc,new_accepted_subclaims=len(claims),new_corrected_artifacts=len(delta),corrected_report_artifacts_accepted=accepted,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION130.json'),scope=scope)
dump(S/'CONVERGENCE130.json',c)
# Keep every original physical obligation; record report acceptance separately.
im={z['id']:z for z in items}
for x in physical['items']:
 k=x['id'];x['R130_artifact_decision']=im[k]['decision'] if k in im else 'UNCHANGED';x['R130_physical_disposition']='UNCHANGED_NOT_CERTIFIED';x['corrected_scoped_report_accepted']=k in accepted
 if k in im:x['R130_report']=im[k]['report'];x['R130_report_sha']=im[k]['report_sha']
physical.update(status='ARTIFACT_AND_PHYSICAL_RESIDUALS_SEPARATED',closed_corrected_items=delta,remaining_artifact_ids=remain,remaining_artifact_count=M,original_physical_obligation_count=Pcount,scope=scope)
dump(S/'SCIENCE_OBLIGATIONS130.json',physical)
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS129.csv');cat={z['id']:z for z in original};ee=[]
for x in rows:
 k=x['id'];z=im.get(k);x['R130_evidence']='' if z is None else 'R130 independent declared model and original negative/native report; '+z['report'];x['R130_scope_status']='' if z is None else z['decision']
 x['corrected_scoped_report_accepted']='YES' if k in accepted else 'NO'
 if z:ee.append(dict(id=k,primary_node=x['owner'],evidence_figures=z['figure'],evidence_files='THEORY.md;SUMMARY130.json;ITEM_REPORTS130.json;'+z['report'],source_member=cat[k]['member'],source_sha256=cat[k]['member_sha256'],legacy_status=cat[k]['status'],current_evidence=z['decision'],scope='Declared reference and prior native evidence; final original science NOT_CERTIFIED.'))
assert len(rows)==121 and all(z['final_completion']=='NOT_CERTIFIED' for z in rows)
cw(S/'ORIGINAL_OUTPUT_PROGRESS130.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE130.csv',ee)
qm=cr(O/'QUALITY_MATRIX129.csv')
for z in qm:
 k=z['id'];x=im.get(k);z['R130_atlas']='ATLAS_SUPPLEMENT130.html' if x else '';z['R130_scope']='' if not x else x['decision']+'; physical certification unchanged'
 z['R130_convergence_subclaims']=';'.join(a['id'] for a in claims if k in a['items'])
 if x and k in delta:z['corrected_output_state']=x['decision'];z['latest_scope']='Corrected declared reference and native limitation, see R130 report; final science not certified.';z['latest_stage']='130'
assert {z['id'] for z in qm if z['corrected_output_state'].startswith('ACCEPTED_CORRECTED')}|{'L31'}==set(accepted)
cw(S/'QUALITY_MATRIX130.csv',qm)
dump(S/'ITEM_CONVERGENCE130.json',dict(items=items,claims=claims,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX129.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE129.json'),artifact_reconstruction_sha256=sha(S/'ITEM_RECONSTRUCTION130.json')))
prior.update(figure_pairs=pairs,distinct_png_sha=pairs,files_paired=2*pairs,current_pairs=pm['count'],prior_pairs=pairs-pm['count'],current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY130.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE130.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS130.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX130.csv'),accepted_corrected_subclaims=nc,corrected_report_artifact_accepted=accepted,remaining_artifact_ids=remain,original_physical_obligation_count=Pcount,final_scientific_certified=0,animation_scope='No new animations; prior canonical reports preserved.')
prior['stages'][S.name]=pm['count'];prior['original_output_evidence'].update(current=len(items),R55_R130_union=121,scope=scope)
prior['R130_supplement']=dict(counts=q['counts'],html_sha256=sha(S/'ATLAS_SUPPLEMENT130.html'),new_corrected_artifacts=delta,remaining_artifact_count=M,original_physical_obligation_count=Pcount);dump(S/'PROGRESS130.json',prior)
(S/'ORIGINAL_OUTPUT_REPORT130.md').write_text('# RESTORE130 original-output convergence\n\n'+scope+'\n\n[Atlas](ATLAS_SUPPLEMENT130.html) · [Decisions](ITEM_REPORTS130.json) · [Physical obligations](SCIENCE_OBLIGATIONS130.json).\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==13
node=next(n for n in dag['nodes'] if n['id']=='REPLAN-04.C');node['restore130_followup']=dict(original_items=list(im),supplement=S.name+'/ATLAS_SUPPLEMENT130.html',accepted_subclaims=[z['id'] for z in claims],acceptance_change=delta,artifact_remaining=remain,physical_obligations=sorted(physical_ids),remaining='Native physical criticality and autonomous closure remain unresolved.')
dag.update(revision='RESTORE130_20261130',scope=scope,previous_entry=dag['entry'],entry='REPLAN-04.C',supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE131-ORIGINAL-RG-PANEL-RECONSTRUCTION',mainline_priorities=['R131 original L37/Q10 RG direct reconstruction and evidence-driven decision','Remaining artifact obligations Q06/Q19/Q20/Q43; physical claims separate','No generic critical scan without new independent mechanism'],research_phase='CONVERGENCE',convergence_ledger='CONVERGENCE130.json',quality_matrix='QUALITY_MATRIX130.csv',current_atlas_overlay=S.name+'/ATLAS_SUPPLEMENT130.html',harness_correction=S.name+'/HARNESS_CORRECTION.md',current_original_physical_obligations=dict(artifact=S.name+'/SCIENCE_OBLIGATIONS130.json',count=Pcount,sha256=sha(S/'SCIENCE_OBLIGATIONS130.json')),current_remaining_artifact_ids=remain)
rec=dict(status=q['status'],parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=0,cumulative_fixed_root_histories=read(O/'DAG.json')['restore129']['cumulative_fixed_root_histories'],fresh_backups=0,field_wrapper_searches=0,figures=pm['count'],animations=0,retained_pairs=pairs,original_evidence_items=len(items),original_evidence_union_R55_R130=121,original_obligations=121,corrected_report_artifact_accepted=N,new_corrected_artifacts=len(delta),new_corrected_artifact_ids=delta,accepted_corrected_subclaims=nc,new_accepted_subclaims=len(claims),prior_negative_dispositions=list(negative),open_claims=op,residual_original_items=M,original_physical_obligations=Pcount,final_scientific_certified=0,native_subagent='NOT_RUN',counts=q['counts'],remaining=scope)
for f in ['REGISTRATION.json','HARNESS_CORRECTION.md','THEORY_REGISTERED130.md','SUMMARY130.json','COMPUTATION130.json','REFERENCE130.json','TRANSFER130.csv','TRANSFER_SLOPES130.json','DYNAMIC130.json','SUPPLEMENT130.json','AUDIT130.json','ITEM_REPORTS130.json','CONVERGENCE130.json','SCIENCE_OBLIGATIONS130.json','ITEM_RECONSTRUCTION130.json','ITEM_CONVERGENCE130.json','QUALITY_MATRIX130.csv','PLOT_MANIFEST130.json','PLOT_INVENTORY130.csv','ORIGINAL_OUTPUT_EVIDENCE130.csv','ORIGINAL_OUTPUT_PROGRESS130.csv','PROGRESS130.json','THEORY.md','RESULTS_KO.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md','STAGE_LEDGER.md','ATLAS_SUPPLEMENT130.html']:
 rec[f+'_sha256']=sha(S/f)
dag['restore130']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore130']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=reg['source_hashes'],scientific_authority_hashes=reg['authority_hashes']);dump(S/'PROVENANCE.json',prov)
(S/'CHECKPOINT.md').write_text('# RESTORE130 closeout\n'+scope+'\nR131 not executed. Operational receipts follow.\n')
excluded={'RUN_MANIFEST130.json','PRIOR_SNAPSHOT_VERIFY130.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json','publish130.log','backup130.log'}
files=[str(p.relative_to(S)) for p in sorted(S.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in excluded and not p.name.endswith(('.part','.tmp'))]
assert not any('git.bundle' in f for f in files)
inputs=dict(reg['source_hashes']);inputs[sup['calibration']['path']]=sup['calibration']['sha256'];inputs['mqft_restore79_20261127/RUN_MANIFEST79.json']=sup['calibration']['manifest_sha']
manifest=dict(schema='mqft_restore130_convergence_v1',parent=parent,status='completed_scoped_science',commands=['python3 register130.py','g++ -O3 -std=c++17 -fopenmp -Wall -Wextra dynamic130.cpp -o dynamic130','OMP_NUM_THREADS=8 ./dynamic130 DYNAMIC_INPUT130.txt DYNAMIC_RAW130.bin','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 reference130.py','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 audit130.py','OPENBLAS_NUM_THREADS=1 python3 supplement130.py','PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 /usr/bin/python3 plot130.py','OPENBLAS_NUM_THREADS=1 python3 decide130.py'],files={f:sha(S/f) for f in files},inputs=inputs,prior_raw_receipts={},raw_receipts={},diagnostic_receipts={'DYNAMIC_RAW130.bin':sha(S/'DYNAMIC_RAW130.bin')},software=dict(python=subprocess.check_output(['python3','--version'],text=True).strip(),matplotlib=pm['matplotlib'],compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0]),limits=rec['remaining'],backup_policy='Dropbox only',operational_closeout='Postcommit receipts; native history unchanged; fresh reference dynamics only.')
dump(S/'RUN_MANIFEST130.json',manifest)
dst=P/'research/restore130';assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST130.json']:
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','HARNESS_CORRECTION.md','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS130.csv','ORIGINAL_OUTPUT_EVIDENCE130.csv','PLOT_INVENTORY130.csv','PROGRESS130.json','QUALITY_MATRIX130.csv','CONVERGENCE130.json','ITEM_RECONSTRUCTION130.json','SCIENCE_OBLIGATIONS130.json']:shutil.copy2(S/f,P/'docs'/f)
for f,n in [('THEORY.md','RESTORE130_THEORY.md'),('RESULTS_KO.md','RESTORE130_RESULTS.md')]:shutil.copy2(S/f,P/'docs'/n)
(P/'docs/RESTORE130_ATLAS.md').write_text('# RESTORE130 current atlas\n\n[Immutable R109](../research/restore109/deliverable/index.html) · [R117 L44 canonical](../research/restore117/L44_CANONICAL117.html) · [R129 supplement](../research/restore129/ATLAS_SUPPLEMENT129.html) · [R130 accepted scope](../research/restore130/ATLAS_SUPPLEMENT130.html)\n\n'+scope+'\n')
git('add','research/restore130','docs');assert all(x.startswith(('research/restore130/','docs/')) for x in git('diff','--cached','--name-only').splitlines())
assert all(sha(dst/f)==h for f,h in manifest['files'].items())
git('diff','--cached','--check','--',*[f'research/restore130/{f}' for f in files if f.endswith(('.py','.cpp'))],'research/restore130/THEORY.md','research/restore130/RESULTS_KO.md','docs/DAG.json','docs/PROVENANCE.json')
git('commit','-m','RESTORE130: evidence-driven scoped acceptance and critical reference complement')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain')
print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
bundle=S/'MQFT_RESTORE130_INCREMENTAL.git.bundle';git('bundle','create',str(bundle),parent+'..main');git('bundle','verify',str(bundle))
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST130.json'),git_bundle_sha256=sha(bundle),git_bundle_scope='incremental from R129 parent; predecessor history required',progress_sha256=sha(S/'PROGRESS130.json'),fresh_paths=0,fresh_backups=0,field_wrapper_searches=0,figures=pm['count'],animations=0,cumulative_retained_pairs=pairs,original_union=121,accepted_corrected_subclaims=nc,corrected_report_artifact_accepted=N,new_corrected_artifact_ids=delta,prior_negative_dispositions=list(negative),open_claims=op,residual_original_items=M,original_physical_obligations=Pcount,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',json.dumps(pub),flush=True)
