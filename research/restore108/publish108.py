from base61 import *
import csv,shutil,subprocess
from PIL import Image
O=B/'mqft_restore107_20261129';A69=B/'mqft_restore69_20261126';P=B/'mqft_restore39_20261125/repo';n=108
parent='024f87db09fe78b1b2264b32a1542ec5cfe51818'
def cr(p):
 with p.open() as f:return list(csv.DictReader(f))
def cw(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
assert git('rev-parse','HEAD')==parent and not git('status','--porcelain') and git('ls-remote','origin','refs/heads/main').split()[0]==parent
r=read(S/'REGISTRATION.json');assert r['contract_sha']==sha(S/'THEORY_REGISTERED108.md') and r['parent_dag_sha']==sha(O/'DAG.json') and r['parent']==parent
for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(O/f)==sha(A69/f)
v=read(S/'INDEPENDENT108.json');u=read(S/'TRAINING108.json');q=read(S/'SUMMARY108.json');pm=read(S/'PLOT_MANIFEST108.json');src=read(S/'ORIGINAL_SOURCE108.json')
assert v['status']==u['status']=='PASS_SCOPED' and v['counts']['archived_games']==1592 and v['counts']['orientation_evaluations']==35968 and v['counts']['new_optimizer_updates']==0 and v['counts']['residual_physical_items']==16 and v['counts']['exact_relaxation_cases']==4 and len(pm['figures'])==6 and len(pm['animations'])==0
assert all(sha(S/k)==h for k,h in pm['sources'].items())
scopes={'L46': 'Actual R60 metric export with 1400 recorded updates, 15 dataset-specific evaluation cuts, four exact checkpoints, actual loss and measured historical wall cost; independent raw tensor and fixed validation reconstruction. Missing Elo/GPU/timestamps/physical heads not fabricated.', 'L47': 'Actual archived three-generation CPU BoardNet curves, four checkpoints on three fixed validation cohorts, D4 orientation diagnostic, color-paired actual arena/cost and384 matched initial searches. Original ResNet/GPU/general Elo not recovered, no optimizer or new games.', 'L44': 'Partial: exact positive relaxation mixtures match finite lag moments but integrated time unbounded without spectral restrictions; R102 empirical clock/lag evidence retained, separate physical relaxation clocks not identified.'}
partial=['L44'];acc=[k for k in scopes if k not in partial]
fmap={k:[f for f in pm['figures'] if k in f['ids']] for k in scopes};assert all(fmap.values());sm={f['id']:f for f in src['items']}
prev=read(O/'PROGRESS107.json');inv=cr(O/'PLOT_INVENTORY107.csv');assert len(inv)==823 and sha(O/'PLOT_INVENTORY107.csv')==prev['inventory_sha256']
for f in pm['figures']:
 p=S/'plots'/f['figure'];a=Path(str(p)+'.png');b=Path(str(p)+'.pdf');assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True)
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==829;cw(S/'PLOT_INVENTORY108.csv',inv)
ans=pm['animations'];assert sorted(a['frames'] for a in ans)==[]
for an in ans:
 assert sha(S/an['path'])==an['sha256']
 with Image.open(S/an['path']) as im:
  assert im.n_frames==an['frames'];hs=[]
  for i in range(im.n_frames):im.seek(i);hs.append(hashlib.sha256(im.convert('RGB').tobytes()).hexdigest())
  assert hs==an['frame_rgb_sha256'] and len(set(hs))==im.n_frames
c=read(O/'CONVERGENCE107.json');old=c['corrected_report_artifacts_accepted'];assert len(old)==103 and not set(scopes)&set(old)
newclaims=[
 dict(id='TRAIN-FIXED-44',stage=n,items=['L46','L47'],claim='Reconstructed R60 actual1592 complete games,11956 searches,1132064 backups and1400 archived updates with exact target tensors and checkpoint lineage. All1124 retained validation positions disjoint from the R60 training orbit union; 4x3 fixed-cohort evaluation decomposes CE=H(target)+KL. Dataset3 g3 versus g0 total gain1.246842, dataset1 g3 worse in point estimate. Actual384 unique matched root summaries independently reproduced.',status='ACCEPTED_DERIVED_AND_CHECKED',evidence=[S.name+'/'+p for p in ['THEORY.md','TRAINING108.json','TRAINING_METRICS_ORIGINAL_FORMAT108.json','EVALUATION108.json','SUMMARY108.json','INDEPENDENT108.json']],limit='Archived CPU BoardNet, existing R60 holdout, R23 overlap unknown, no new optimizer or game, no original architecture or physical heads claim.'),
 dict(id='TRAIN-ORIENT-45',stage=n,items=['L46','L47'],claim='D4 arithmetic prediction mixture improves mean orientation CE by Jensen; value MSE gap is orientation variance, squared target error gap coordinate variance. 35968 actual orientation inputs and192 independent NumPy forward checks. Relative to single orientation total loss worsens for all4 models on dataset1 and improves on datasets2/3; no monotonic all-distribution improvement.',status='ACCEPTED_DERIVED_AND_CHECKED',evidence=[S.name+'/'+p for p in ['THEORY.md','EVALUATION108.json','EVALUATION108.npz','INDEPENDENT108.json']],limit='Fixed target archived diagnostic, not deployed optimizer or generalization theorem; game block uncertainty, no independent future population.'),
 dict(id='MEM-MOMENT-46',stage=n,items=['L44'],claim='Constructed positive stationary relaxation spectra with x_j=j/6 j=0..4 and fixed added weight1/1000 at r in (2/3,1), subtract epsilon Lagrange basis from original weights. Old weights >=31/200, moments C(0..4) unchanged, tau_plus diverges as r approaches1. Four exact rational instances and Wolfram independent symbolic check.',status='ACCEPTED_DERIVED_AND_CHECKED',evidence=[S.name+'/'+p for p in ['THEORY.md','RELAXATION108.json','SCIENCE_OBLIGATIONS108.json','INDEPENDENT108.json']],limit='Constructed finite-moment ambiguity in admissible covariance class, not fit to MQFT, no claim against identifiable parametric models or actual separate physical clocks.')
 ]
assert not set(x['id'] for x in newclaims)&set(x['id'] for x in c['claims']);c['claims']+=newclaims
items=[]
for k,s in scopes.items():
 ff=fmap[k];items.append(dict(id=k,decision='PARTIAL_CORRECTED_DIAGNOSTIC' if k in partial else 'ACCEPTED_CORRECTED_SCOPED_ARTIFACT',original_source=sm[k],acceptance_contract=sm[k]['acceptance'],method=s,figures=[f['figure'] for f in ff],png_sha=ff[0]['png_sha'],pdf_sha=ff[0]['pdf_sha'],figure_hashes=ff,original_science='NOT_CERTIFIED',remaining_limit='Original ResNet/Elo/GPU and native physical clocks/critical/thermal identifications not certified.'))
for an in ans:next(x for x in items if x['id']==an['id'])['animations']=[an]
dump(S/'ITEM_RECONSTRUCTION108.json',dict(status='SCOPED_CONVERGENCE',items=items,prior_report_artifacts=old,corrected_artifacts_total=105,original_scientific_certifications=0))
c.update(status='SCOPED_CONVERGENCE',accepted_subclaims=70,new_accepted_subclaims=3,new_corrected_artifacts=2,corrected_report_artifacts_accepted=old+acc,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION108.json'),scope='Two corrected scoped archived training reports; L44 partial with exact finite moment ambiguity; all16 remaining physical obligations audited, six open claims unchanged.')
assert sum(x['status'].startswith('OPEN') for x in c['claims'])==6 and sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==70
dump(S/'CONVERGENCE108.json',c)
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS107.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ev=[]
for x in rows:
 k=x['id'];x['R108_evidence']=scopes.get(k,'');x['R108_scope_status']=next((i['decision'] for i in items if i['id']==k),'')
 if k in scopes:
  y=cat[k];ev.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(f['figure'] for f in fmap[k])+(';'+';'.join(a['path'] for a in ans if a['id']==k) if False else ''),source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R108_scope_status'],scope=scopes[k]))
assert len(rows)==121 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows);cw(S/'ORIGINAL_OUTPUT_PROGRESS108.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE108.csv',ev)
qm=cr(O/'QUALITY_MATRIX107.csv');sa=read(S/'SCIENCE_OBLIGATIONS108.json');remain_map={v['id']:v for v in sa['items']};assert len(remain_map)==16
for x in qm:
 k=x['id'];x['R108_residual_audit_status']=remain_map.get(k,{}).get('status','');x['R108_residual_resume']=remain_map.get(k,{}).get('resume','');x['R108_convergence_subclaims']=';'.join(z['id'] for z in newclaims if k in z['items']);x['R108_open_subclaims']='MEM-CLOSURE-04' if k=='L44' else '';x['R108_scope']=scopes.get(k,'')
 if k in scopes:x['latest_stage']='108';x['latest_scope']=scopes[k];x['corrected_output_state']=next(i['decision'] for i in items if i['id']==k)+'_R108'
cw(S/'QUALITY_MATRIX108.csv',qm)
dump(S/'ITEM_CONVERGENCE108.json',dict(items=[dict(id=x['id'],accepted=x['R108_convergence_subclaims'],scope=x['R108_scope'],remaining_final_acceptance=x['final_acceptance']) for x in qm if x['R108_scope']],claims=newclaims,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX107.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE107.json'),artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION108.json')))
prev.update(figure_pairs=829,distinct_png_sha=829,files_paired=1658,current_pairs=6,prior_pairs=823,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY108.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE108.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS108.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX108.csv'),corrected_report_artifact_accepted=old+acc,accepted_corrected_subclaims=70,final_scientific_certified=0,animation_scope='R108 no new animation; training and L44 diagnostic static; prior animations retained')
prev['stages'][S.name]=6;prev['original_output_evidence'].update(current=3,R55_R108_union=121,scope='121 scoped coverage; 105 corrected artifact acceptances,70 scoped claims; six open claims.')
dump(S/'PROGRESS108.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT108.md').write_text('# RESTORE108 original output crosswalk\n\n'+ '\n'.join(f"- {k}: {scopes[k]} ({'; '.join(f['figure'] for f in fmap[k])})" for k in scopes)+'\n\nFull scientific certification remains 0/121.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
owners={x['owner'] for x in rows if x['id'] in scopes};print('OWNERS',owners,flush=True)
for node in dag['nodes']:
 if node['id'] in owners:
  ks=[k for k in scopes if any(x['id']==k and x['owner']==node['id'] for x in rows)]
  node['restore108_followup']=dict(evidence='1592 archived games,1132064 backups,1400 recorded updates,35968 orientation inputs,384 matched roots; exact finite-lag ambiguity and16 residual science dispositions',accepted_subclaims=[z['id'] for z in newclaims if set(ks)&set(z['items'])],corrected_artifacts=[k for k in acc if k in ks],partial=[k for k in partial if k in ks],remaining='Physical clocks, critical/thermal and native quantum identifications unresolved.',artifact=S.name+'/{ORIGINAL_OUTPUT_REPORT108.md,ITEM_RECONSTRUCTION108.json,CONVERGENCE108.json}')
dag.update(revision='RESTORE108_20261129',scope='Convergence: archived training reconstruction and exact relaxation-spectrum ambiguity',previous_entry=dag['entry'],entry=sorted(owners)[0],supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE109-INTEGRATED-ORIGINAL-DELIVERABLE',mainline_priorities=['R109 integrated original121 deliverable; 105 corrected,16 residual; no repeat of unchanged finite grids','Direct original reconstruction; no optimizer drift','Six open science claims, Q10 Q36 Q19/Q20 partial'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX108.csv',convergence_ledger='CONVERGENCE108.json')
rec=dict(status='two_corrected_artifacts_one_partial_three_new_scoped_claims',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=0,cumulative_fixed_root_histories=93336,fresh_backups=0,raw_receipts=1592,archived_games=1592,archived_backups=1132064,archived_optimizer_updates=1400,new_optimizer_updates=0,orientation_evaluations=35968,matched_roots=384,exact_relaxation_cases=4,residual_physical_items=16,figures=6,animations=0,retained_pairs=829,original_evidence_items=3,original_evidence_union_R55_R108=121,original_obligations=121,corrected_report_artifact_accepted=105,new_corrected_artifacts=2,accepted_corrected_subclaims=70,new_accepted_subclaims=3,final_scientific_certified=0,native_subagent='NOT_RUN',remaining='16 residual physical obligations; six open science claims; integrated original deliverable next.')
for f in ['REGISTRATION.json','THEORY_REGISTERED108.md','TRAINING108.json','TRAINING_METRICS_ORIGINAL_FORMAT108.json','EVALUATION108.json','EVALUATION108.npz','RELAXATION108.json','SCIENCE_OBLIGATIONS108.json','SUMMARY108.json','INDEPENDENT108.json','ORIGINAL_SOURCE108.json','CONVERGENCE108.json','ITEM_RECONSTRUCTION108.json','ORIGINAL_OUTPUT_REPORT108.md','ITEM_CONVERGENCE108.json','QUALITY_MATRIX108.csv','PLOT_MANIFEST108.json','PLOT_INVENTORY108.csv','ORIGINAL_OUTPUT_EVIDENCE108.csv','ORIGINAL_OUTPUT_PROGRESS108.csv','PROGRESS108.json','THEORY.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md']:rec[f+'_sha256']=sha(S/f)
dag['restore108']=rec;dag['residual_physical_obligations108']=dict(count=16,status=sa['status'],artifact=S.name+'/SCIENCE_OBLIGATIONS108.json',sha256=sha(S/'SCIENCE_OBLIGATIONS108.json'));dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore108']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=v['source_hashes']);dump(S/'PROVENANCE.json',prov)
files=[str(x.relative_to(S)) for x in S.rglob('*') if x.is_file() and '__pycache__' not in x.parts and not x.name.endswith('.part') and x.name not in ('publish108.log','backup108.log','RUN_MANIFEST108.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json')]
raw=v['raw_receipts'];assert len(raw)==1592
manifest=dict(schema='mqft_restore108_convergence_run_v1',parent=parent,status='completed_scoped',command='bash execute108.sh',files={f:sha(S/f) for f in sorted(files)},inputs=v['source_hashes'],prior_raw_receipts=raw,software=v['software'],limits='Same-agent independent raw game/tensor and matched root reconstruction, NumPy convolution, exact rational moments; no native physical identification.',backup_policy='Dropbox only')
dump(S/'RUN_MANIFEST108.json',manifest)
dst=P/'research/restore108';assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST108.json']:
 if f=='CURRENT_RESEARCH_PLAN_before.md':continue
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS108.csv','ORIGINAL_OUTPUT_EVIDENCE108.csv','PLOT_INVENTORY108.csv','PROGRESS108.json','QUALITY_MATRIX108.csv','CONVERGENCE108.json','ITEM_RECONSTRUCTION108.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE108_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE108_RESULTS.md')
for f in ['CORE_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md']:assert sha(S/f)==sha(A69/f)==sha(dst/f)
git('add','research/restore108','docs')
# Verify byte-locked preregistration.
assert sha(S/'THEORY_REGISTERED108.md')==r['contract_sha']==sha(dst/'THEORY_REGISTERED108.md')
git('diff','--cached','--check','--','.',':(exclude)research/restore108/logs',':(exclude)research/restore108/CORE_POLICY.md',':(exclude)research/restore108/QUANTUM_REPRESENTATION_POLICY.md')
git('commit','-m','RESTORE108: archived training reconstruction and relaxation moment ambiguity')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain');print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
git('bundle','create',str(S/'MQFT_RESTORE108.git.bundle'),'--all');git('bundle','verify',str(S/'MQFT_RESTORE108.git.bundle'))
git('archive','--format=zip','--output='+str(S/'MQFT_RESTORE108_SOURCE.zip'),'HEAD')
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST108.json'),source_zip_sha256=sha(S/'MQFT_RESTORE108_SOURCE.zip'),git_bundle_sha256=sha(S/'MQFT_RESTORE108.git.bundle'),progress_sha256=sha(S/'PROGRESS108.json'),fresh_paths=0,fresh_backups=0,figures=6,animations=0,cumulative_retained_pairs=829,original_union=121,accepted_corrected_subclaims=70,corrected_report_artifact_accepted=105,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',pub,flush=True)
