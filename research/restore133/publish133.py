"""Publish R133; derive report acceptance delta from checked item decisions."""
from pathlib import Path
import csv,json,hashlib,subprocess,shutil
S=Path(__file__).resolve().parent;B=S.parent;O=B/'mqft_restore132_20261130';P=B/'mqft_restore39_20261125/repo';A=B/'mqft_restore69_20261126'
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
reg=read(S/'REGISTRATION.json');q=read(S/'SUMMARY133.json');v=read(S/'AUDIT133.json');pm=read(S/'PLOT_MANIFEST133.json');w=read(S/'COMPUTATION133.json');reports=read(S/'ITEM_REPORTS133.json')
parent=reg['parent'];assert parent==git('rev-parse','HEAD')==git('ls-remote','origin','refs/heads/main').split()[0] and not git('status','--porcelain')
assert sha(O/'DAG.json')==reg['parent_dag_sha']==sha(P/'docs/DAG.json')
assert sha(S/'THEORY_REGISTERED133.md')==reg['contract_sha'] and sha(S/'HARNESS_CORRECTION.md')==reg['harness_sha']
assert all(sha(A/f)==sha(O/f)==sha(S/f)==h for f,h in reg['authority_hashes'].items())
assert all(sha(S/k)==h for k,h in {**w['files'],**v.get('files',{}),**v['inputs'],**q['evidence'],**pm['sources']}.items())
assert all(sha(B/k)==h for k,h in reg['source_hashes'].items())
assert sha(S/'HARNESS_CORRECTION.md')==sha(O/'HARNESS_CORRECTION.md')==sha(B/'mqft_restore130_20261130/HARNESS_CORRECTION.md')
assert all(sha(B/r['path'])==r['sha256'] for r in reg['raw_receipts'])
for a in pm['animations']:assert sha(S/a['file'])==a['sha256']
assert w['status']=='PASS_SCOPED_ACTION_REFERENCE' and v['status']=='PASS_SCOPED_SAME_AGENT_AUDIT'
c=read(O/'CONVERGENCE132.json');old=list(c['corrected_report_artifacts_accepted']);prior=read(O/'PROGRESS132.json')
original=cr(S/'ORIGINAL_TARGET_CATALOG.csv');ids={r['id'] for r in original};assert len(ids)==121
assert set(old)==set(prior['corrected_report_artifact_accepted']) and len(old)==len(set(old))
physical=read(O/'SCIENCE_OBLIGATIONS132.json');physical_ids={z['id'] for z in physical['items']};assert len(physical_ids)==12 and ids-set(old)==set(physical['remaining_artifact_ids']) and ids-set(old)<=physical_ids
items=reports['items'];assert len(items)==len({z['id'] for z in items}) and set(z['id'] for z in items)<=ids-set(old)
for z in items:
 assert sha(S/z['report'])==z['report_sha'] and z['original_science']=='NOT_CERTIFIED' and z['criteria']
 assert (z['decision'].startswith('ACCEPTED_CORRECTED'))==all(t['met'] for t in z['criteria'])
 for f in [z['figure_hashes'],*z.get('supplemental_figures',[])]:assert sha(S/'plots'/(f['figure']+'.png'))==f['png_sha'] and sha(S/'plots'/(f['figure']+'.pdf'))==f['pdf_sha']
delta=[z['id'] for z in items if z['decision'].startswith('ACCEPTED_CORRECTED')]
assert delta==reports['new_corrected_artifacts']==q['new_corrected_artifacts'] and not set(old)&set(delta)
accepted=old+delta;remain=sorted(ids-set(accepted));N=len(accepted);M=len(remain);Pcount=len(physical_ids)
inv=cr(O/'PLOT_INVENTORY132.csv');assert len(inv)==prior['figure_pairs'] and sha(O/'PLOT_INVENTORY132.csv')==prior['inventory_sha256']
for f in pm['figures']:
 a=S/'plots'/(f['figure']+'.png');b=a.with_suffix('.pdf');assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
pairs=len(inv);assert pairs==len({x['png_sha'] for x in inv});cw(S/'PLOT_INVENTORY133.csv',inv)
ev=lambda *f:[S.name+'/'+x for x in f]
claims=[
 dict(id='ACTION-FINITE-PHASE-LIMIT-113',stage=133,items=['Q43'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='144 authenticated frozen native phase instrument records,576 actual outcomes and11664 finite histories. Independent Bayesian Gram reconstruction and frozen R117 Ramsey model-ratio calibration. Actual signed coherent Hessians, 864 Gaussian jitter settings and3538944 simulated marginal readout shots. Deterministic small model-action ratio has distinct subsequences; common phase twirl retains equal-action coherences, independent per-step twirl fully dephases. Exact Gaussian trace bound, common-limit readout TV to full dephase min .00373533 and mean .0849492.',limit='Declared finite record dilation and software reference, ratio only. No native quantum coherence, hardware calibration, absolute physical hbar or universal classical-limit theorem. Finite score misses retained.',evidence=ev('THEORY.md','PATHS133.json','RECORD133.npz','CALIBRATION_READBACK133.json','HESSIAN133.json','NOISE133.json','NOISE_SHOTS133.npz','PHASE_GRID133.csv','SUPPLEMENT133.json','AUDIT133.json')),
 dict(id='ACTION-SCALAR-LAPLACE-114',stage=133,items=['Q43'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Actual finite-history scalar Euclidean reference V=x²/2-log E exp(xA)/32 has strong convexity and exact cumulant curvature. Derive next Laplace correction C=5V3²/(24V2³)-V4/(8V2²); 864 computed cases and36 independent quadratures. Mean one-loop/next error at lambda64 1.97149e-7/5.37655e-9, improvement143/144; finite nonimprovements retained. Legacy sample action chi-square19, exact population effective action 19h/2 log(1+2/h), no native evidence.',limit='Declared auxiliary scalar Euclidean integral, not native continuum effective action or physical loop expansion. Numerical comparisons finite and no novelty claim.',evidence=ev('THEORY.md','PATHS133.json','EUCLIDEAN133.csv','LEGACY133.json','SUPPLEMENT133.json','AUDIT133.json'))]
assert not {z['id'] for z in claims}&{z['id'] for z in c['claims']}
c['claims']+=claims;nc=sum(z['status'].startswith('ACCEPTED') for z in c['claims']);op=sum(z['status'].startswith('OPEN') for z in c['claims'])
negative=c['negative_dispositions'];assert op==4 and len(negative)==2
scope=f'{N}/121 corrected scoped reports, {M} remaining report obligations; {Pcount} original physical obligations retained; {nc} scoped claims, {op} OPEN, {len(negative)} prior negatives; zero final physical certifications.'
dump(S/'ITEM_RECONSTRUCTION133.json',dict(status='EVIDENCE_DERIVED_SCOPED_RECONSTRUCTION',items=items,prior_report_artifacts=old,new_corrected_artifacts=delta,new_scoped_replacement_reports=len(items),corrected_artifacts_total=N,remaining_artifact_ids=remain,original_physical_obligation_ids=sorted(physical_ids),original_scientific_certifications=0,atlas_supplement='ATLAS_SUPPLEMENT133.html',atlas_supplement_sha256=sha(S/'ATLAS_SUPPLEMENT133.html')))
c.update(status='SCOPED_CONVERGENCE_EVIDENCE_DERIVED',accepted_subclaims=nc,new_accepted_subclaims=len(claims),new_corrected_artifacts=len(delta),corrected_report_artifacts_accepted=accepted,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION133.json'),scope=scope)
dump(S/'CONVERGENCE133.json',c)
# Keep every original physical obligation; record report acceptance separately.
im={z['id']:z for z in items}
for x in physical['items']:
 k=x['id'];x['R133_artifact_decision']=im[k]['decision'] if k in im else 'UNCHANGED';x['R133_physical_disposition']='UNCHANGED_NOT_CERTIFIED';x['corrected_scoped_report_accepted']=k in accepted
 if k in im:x['R133_report']=im[k]['report'];x['R133_report_sha']=im[k]['report_sha'];x['resume']=im[k]['physical_remaining']
physical.update(status='ARTIFACT_AND_PHYSICAL_RESIDUALS_SEPARATED',closed_corrected_items=delta,remaining_artifact_ids=remain,remaining_artifact_count=M,original_physical_obligation_count=Pcount,scope=scope)
dump(S/'SCIENCE_OBLIGATIONS133.json',physical)
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS132.csv');cat={z['id']:z for z in original};ee=[]
for x in rows:
 k=x['id'];z=im.get(k);x['R133_evidence']='' if z is None else 'R133 actual finite path instrument and declared calibrated action/phase; physical metrology blocker; '+z['report'];x['R133_scope_status']='' if z is None else z['decision']
 x['corrected_scoped_report_accepted']='YES' if k in accepted else 'NO'
 if z:ee.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join([z['figure']]+[f['figure'] for f in z.get('supplemental_figures',[])]),evidence_files='THEORY.md;SUMMARY133.json;ITEM_REPORTS133.json;'+z['report'],source_member=cat[k]['member'],source_sha256=cat[k]['member_sha256'],legacy_status=cat[k]['status'],current_evidence=z['decision'],scope='Actual finite path instrument and declared phase/action model; original science NOT_CERTIFIED.'))
assert len(rows)==121 and all(z['final_completion']=='NOT_CERTIFIED' for z in rows)
cw(S/'ORIGINAL_OUTPUT_PROGRESS133.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE133.csv',ee)
qm=cr(O/'QUALITY_MATRIX132.csv')
for z in qm:
 k=z['id'];x=im.get(k);z['R133_atlas']='ATLAS_SUPPLEMENT133.html' if x else '';z['R133_scope']='' if not x else x['decision']+'; physical certification unchanged'
 z['R133_convergence_subclaims']=';'.join(a['id'] for a in claims if k in a['items'])
 if x and k in delta:z['corrected_output_state']=x['decision'];z['latest_scope']='Corrected actual finite path measure, independently calibrated model ratio, coherent and Euclidean reference; original science not certified.';z['latest_stage']='133'
assert {z['id'] for z in qm if z['corrected_output_state'].startswith('ACCEPTED_CORRECTED')}|{'L31'}==set(accepted)
cw(S/'QUALITY_MATRIX133.csv',qm)
dump(S/'ITEM_CONVERGENCE133.json',dict(items=items,claims=claims,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX132.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE132.json'),artifact_reconstruction_sha256=sha(S/'ITEM_RECONSTRUCTION133.json')))
prior.update(figure_pairs=pairs,distinct_png_sha=pairs,files_paired=2*pairs,current_pairs=pm['count'],prior_pairs=pairs-pm['count'],current_animations=pm['animation_count'],inventory_sha256=sha(S/'PLOT_INVENTORY133.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE133.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS133.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX133.csv'),accepted_corrected_subclaims=nc,corrected_report_artifact_accepted=accepted,remaining_artifact_ids=remain,original_physical_obligation_count=Pcount,final_scientific_certified=0,animation_scope='No new animations; R132 two Q06 reference GIFs and prior canonical animations preserved.',R133_animations=pm['animations'])
prior['stages'][S.name]=pm['count'];prior['original_output_evidence'].update(current=len(items),R55_R133_union=121,scope=scope)
prior['R133_supplement']=dict(counts=q['counts'],html_sha256=sha(S/'ATLAS_SUPPLEMENT133.html'),new_corrected_artifacts=delta,remaining_artifact_count=M,original_physical_obligation_count=Pcount);dump(S/'PROGRESS133.json',prior)
(S/'ORIGINAL_OUTPUT_REPORT133.md').write_text('# RESTORE133 original-output convergence\n\n'+scope+'\n\n[Atlas](ATLAS_SUPPLEMENT133.html) · [Decisions](ITEM_REPORTS133.json) · [Physical obligations](SCIENCE_OBLIGATIONS133.json).\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==13
node=next(n for n in dag['nodes'] if n['id']=='REPLAN-04.C');node['restore133_followup']=dict(original_items=list(im),supplement=S.name+'/ATLAS_SUPPLEMENT133.html',accepted_subclaims=[z['id'] for z in claims],acceptance_change=delta,artifact_remaining=remain,physical_obligations=sorted(physical_ids),remaining='Native physical action/phase remains unresolved; next consolidated atlas and restoration audit.')
dag.update(revision='RESTORE133_20261130',scope=scope,previous_entry=dag['entry'],entry='REPLAN-04.C',supersedes_next=dag['next_stage_id'],next_stage_id=('MQFT-RESTORE134-CANONICAL-ATLAS-AND-RESTORE-DRILL' if not remain else 'MQFT-RESTORE134-Q43-RESIDUAL-REPAIR'),mainline_priorities=['R134 consolidated original canonical atlas and reproducible scoped closure audit; safe restoration drill','Resolve only actual canonical links or remaining report criteria','Original physical obligations separate; no repeated generic experiments absent new evidence'],research_phase='CONVERGENCE',convergence_ledger='CONVERGENCE133.json',quality_matrix='QUALITY_MATRIX133.csv',current_atlas_overlay=S.name+'/ATLAS_SUPPLEMENT133.html',harness_correction='mqft_restore130_20261130/HARNESS_CORRECTION.md',current_original_physical_obligations=dict(artifact=S.name+'/SCIENCE_OBLIGATIONS133.json',count=Pcount,sha256=sha(S/'SCIENCE_OBLIGATIONS133.json')),current_remaining_artifact_ids=remain)
rec=dict(status=q['status'],parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=0,cumulative_fixed_root_histories=read(O/'DAG.json')['restore132']['cumulative_fixed_root_histories'],fresh_backups=0,field_wrapper_searches=0,figures=pm['count'],animations=pm['animation_count'],retained_pairs=pairs,original_evidence_items=len(items),original_evidence_union_R55_R133=121,original_obligations=121,corrected_report_artifact_accepted=N,new_corrected_artifacts=len(delta),new_corrected_artifact_ids=delta,accepted_corrected_subclaims=nc,new_accepted_subclaims=len(claims),prior_negative_dispositions=list(negative),open_claims=op,residual_original_items=M,original_physical_obligations=Pcount,final_scientific_certified=0,native_subagent='NOT_RUN',counts=q['counts'],remaining=scope)
for f in ['REGISTRATION.json','HARNESS_CORRECTION.md','THEORY_REGISTERED133.md','SOURCE_CROSSWALK133.json','SUMMARY133.json','COMPUTATION133.json','PATHS133.json','RECORD133.npz','CALIBRATION_READBACK133.json','HESSIAN133.json','NOISE133.json','NOISE_SHOTS133.npz','PHASE_GRID133.csv','EUCLIDEAN133.csv','LEGACY133.json','SUPPLEMENT133.json','AUDIT133.json','ITEM_REPORTS133.json','CONVERGENCE133.json','SCIENCE_OBLIGATIONS133.json','ITEM_RECONSTRUCTION133.json','ITEM_CONVERGENCE133.json','QUALITY_MATRIX133.csv','PLOT_MANIFEST133.json','PLOT_INVENTORY133.csv','ORIGINAL_OUTPUT_EVIDENCE133.csv','ORIGINAL_OUTPUT_PROGRESS133.csv','PROGRESS133.json','THEORY.md','RESULTS_KO.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md','STAGE_LEDGER.md','ATLAS_SUPPLEMENT133.html']:
 rec[f+'_sha256']=sha(S/f)
dag['restore133']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore133']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=reg['source_hashes'],scientific_authority_hashes=reg['authority_hashes']);dump(S/'PROVENANCE.json',prov)
(S/'CHECKPOINT.md').write_text('# RESTORE133 closeout\n'+scope+'\nR134 not executed. Operational receipts follow.\n')
excluded={'RUN_MANIFEST133.json','PRIOR_SNAPSHOT_VERIFY133.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json','publish133.log','backup133.log'}
files=[str(p.relative_to(S)) for p in sorted(S.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in excluded and not p.name.endswith(('.part','.tmp'))]
assert not any('git.bundle' in f for f in files)
inputs=dict(reg['source_hashes'])
manifest=dict(schema='mqft_restore133_original_action_reconstruction_v1',parent=parent,status='completed_scoped_science',commands=['python3 register133.py','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 phase133.py','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 audit133.py','OPENBLAS_NUM_THREADS=1 python3 summarize133.py','PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 /usr/bin/python3 plot133.py','OPENBLAS_NUM_THREADS=1 python3 decide133.py'],files={f:sha(S/f) for f in files},inputs=inputs,prior_raw_receipts={r['path']:r['sha256'] for r in reg['raw_receipts']},raw_receipts={},diagnostic_receipts={k:sha(S/k) for k in ['RECORD133.npz','NOISE_SHOTS133.npz']},software=dict(python=subprocess.check_output(['python3','--version'],text=True).strip(),matplotlib=pm['matplotlib']),limits=rec['remaining'],backup_policy='Dropbox only',operational_closeout='Postcommit receipts; native history unchanged; actual declared finite reference and independently simulated readout only.')
dump(S/'RUN_MANIFEST133.json',manifest)
dst=P/'research/restore133';assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST133.json']:
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','HARNESS_CORRECTION.md','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS133.csv','ORIGINAL_OUTPUT_EVIDENCE133.csv','PLOT_INVENTORY133.csv','PROGRESS133.json','QUALITY_MATRIX133.csv','CONVERGENCE133.json','ITEM_RECONSTRUCTION133.json','SCIENCE_OBLIGATIONS133.json']:shutil.copy2(S/f,P/'docs'/f)
for f,n in [('THEORY.md','RESTORE133_THEORY.md'),('RESULTS_KO.md','RESTORE133_RESULTS.md')]:shutil.copy2(S/f,P/'docs'/n)
(P/'docs/RESTORE133_ATLAS.md').write_text('# RESTORE133 current atlas\n\n[Immutable R109](../research/restore109/deliverable/index.html) · [R117 L44 canonical](../research/restore117/L44_CANONICAL117.html) · [R129 diagnostic](../research/restore129/ATLAS_SUPPLEMENT129.html) · [R130 critical](../research/restore130/ATLAS_SUPPLEMENT130.html) · [R131 RG](../research/restore131/ATLAS_SUPPLEMENT131.html) · [R132 thermal](../research/restore132/ATLAS_SUPPLEMENT132.html) · [R133 Q43](../research/restore133/ATLAS_SUPPLEMENT133.html)\n\n'+scope+'\nR134 will consolidate these and other canonical item links; physical certification remains separate.\n')
git('add','research/restore133','docs');assert all(x.startswith(('research/restore133/','docs/')) for x in git('diff','--cached','--name-only').splitlines())
assert all(sha(dst/f)==h for f,h in manifest['files'].items())
git('diff','--cached','--check','--',*[f'research/restore133/{f}' for f in files if f.endswith(('.py','.cpp'))],'research/restore133/THEORY.md','research/restore133/RESULTS_KO.md','docs/DAG.json','docs/PROVENANCE.json')
git('commit','-m','RESTORE133: calibrated finite action and coherent path limit reconstruction')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain')
print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
bundle=S/'MQFT_RESTORE133_INCREMENTAL.git.bundle';git('bundle','create',str(bundle),parent+'..main');git('bundle','verify',str(bundle))
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST133.json'),git_bundle_sha256=sha(bundle),git_bundle_scope='incremental from R132 parent; predecessor history required',progress_sha256=sha(S/'PROGRESS133.json'),fresh_paths=0,fresh_backups=0,field_wrapper_searches=0,figures=pm['count'],animations=pm['animation_count'],cumulative_retained_pairs=pairs,original_union=121,accepted_corrected_subclaims=nc,corrected_report_artifact_accepted=N,new_corrected_artifact_ids=delta,prior_negative_dispositions=list(negative),open_claims=op,residual_original_items=M,original_physical_obligations=Pcount,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',json.dumps(pub),flush=True)
