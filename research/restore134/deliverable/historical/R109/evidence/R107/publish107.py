from base61 import *
import csv,shutil,subprocess
from PIL import Image
O=B/'mqft_restore106_20261129';A69=B/'mqft_restore69_20261126';P=B/'mqft_restore39_20261125/repo';n=107
parent='01973d97962756da9aeb851760bcbe4862693122'
def cr(p):
 with p.open() as f:return list(csv.DictReader(f))
def cw(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
assert git('rev-parse','HEAD')==parent and not git('status','--porcelain') and git('ls-remote','origin','refs/heads/main').split()[0]==parent
r=read(S/'REGISTRATION.json');assert r['contract_sha']==sha(S/'THEORY_REGISTERED107.md') and r['parent_dag_sha']==sha(O/'DAG.json') and r['parent']==parent
for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(O/f)==sha(A69/f)
v=read(S/'INDEPENDENT107.json');u=read(S/'RECORD107.json');q=read(S/'SUMMARY107.json');pm=read(S/'PLOT_MANIFEST107.json');src=read(S/'ORIGINAL_SOURCE107.json')
assert v['status']==u['status']=='PASS_SCOPED' and v['counts']['record_states']==5184 and v['counts']['fragment_cases']==25920 and v['counts']['schmidt_cases']==10368 and v['counts']['sequence_TV_checks']==10368 and v['counts']['archived_games']==80 and len(pm['figures'])==11 and len(pm['animations'])==0
assert all(sha(S/k)==h for k,h in pm['sources'].items())
scopes={'L02': 'Original ten-panel numerical and typed ensemble report with pinned actual source results and companion reports; every critical or physical identification gap explicit, no aggregate success flag.', 'L12': 'Authentic archived R68 same pretrained evaluator family and distinct search comparison; all80 raw game hashes, legality, terminal outcomes,853 native searches and471 external moves independently checked; two failures retained, actual typed thermal, barrier and critical evidence, not same-wall-cost or causal utility.', 'L15': 'Declared R95 complex record states at actual-conditioned prefixes, R96 accessible information and exact disjoint packing retained, SBS lower/constructive upper, simultaneous local readout and full conditional correlation, actual history-conditioned coherence; no physical native objectivity.', 'L19': 'Actual visited tree paths truncated at three, shorter paths and independent disjoint windows, heldout repetition modal mass and depth support; exact cumulative TV dilution, declared purification Schmidt swap/phase control separate, no native physical envariance or universal sequence emergence.', 'L30': 'Explicit record fragment fractions, prior accessible bounds and disjoint packing, fixed-basis SBS distance and simultaneous readout with conditional correlations, success weights and negative redundancy evidence; not native physical objectivity.'}
partial=[];acc=[k for k in scopes if k not in partial]
fmap={k:[f for f in pm['figures'] if k in f['ids']] for k in scopes};assert all(fmap.values());sm={f['id']:f for f in src['items']}
prev=read(O/'PROGRESS106.json');inv=cr(O/'PLOT_INVENTORY106.csv');assert len(inv)==812 and sha(O/'PLOT_INVENTORY106.csv')==prev['inventory_sha256']
for f in pm['figures']:
 p=S/'plots'/f['figure'];a=Path(str(p)+'.png');b=Path(str(p)+'.pdf');assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True)
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==823;cw(S/'PLOT_INVENTORY107.csv',inv)
ans=pm['animations'];assert sorted(a['frames'] for a in ans)==[]
for an in ans:
 assert sha(S/an['path'])==an['sha256']
 with Image.open(S/an['path']) as im:
  assert im.n_frames==an['frames'];hs=[]
  for i in range(im.n_frames):im.seek(i);hs.append(hashlib.sha256(im.convert('RGB').tobytes()).hexdigest())
  assert hs==an['frame_rgb_sha256'] and len(set(hs))==im.n_frames
c=read(O/'CONVERGENCE106.json');old=c['corrected_report_artifacts_accepted'];assert len(old)==98 and not set(scopes)&set(old)
newclaims=[
 dict(id='Q-SBS-41',stage=n,items=['L15','L30','L02'],claim='Any fixed binary pointer SBS has distance at least max(pointer dephasing TD, individual optimal Bayes errors); explicit orthogonal local product candidate provides upper bound. All5184 declared states and25920 fragment cases;3456 independent full-fragment checks; GHZ and conditional XOR controls. Plus depth3 xi1 system-Z mean bounds .496117/.825309 native-repeat and .488107/.884402 pair diagnostic, all72 each lower>.1. Actual joint readout differs from conditional product approximation.',status='ACCEPTED_DERIVED_AND_CHECKED',evidence=[S.name+'/'+p for p in ['THEORY.md','RECORD107.json','SUMMARY107.json','INDEPENDENT107.json']],limit='Fixed-basis finite declared conditional density states and specified product readout; not physical native objectivity or optimized SBS distance.'),
 dict(id='Q-SCHMIDT-42',stage=n,items=['L19','L15'],claim='Explicit purified mixed record states and Schmidt bipartition of system or first record vs remaining records+ancilla: compensated swap residual sqrt(2)|sqrt(lambda0)-sqrt(lambda1)|; compensated phase cancels. 10368 cases with independent reduced eigenvalue and amplitude checks. Pointer basis distinct from Schmidt basis.',status='ACCEPTED_DERIVED_AND_CHECKED',evidence=[S.name+'/'+p for p in ['THEORY.md','ENVARIANCE_EXTENSION107.md','ENVARIANCE107.json','INDEPENDENT107.json']],limit='Post-main extension of auxiliary purification; no native physical envariance or generic pointer selection.'),
 dict(id='SEQ-ROBUST-43',stage=n,items=['L19','L12','L02'],claim='Actual cumulative visited-path empirical TV change equals new-window fraction times TV of earlier cumulative law and new window. All3456 R81 histories/442368 backups,26076 depth>=3,10368 adjacent checks,432 independent-repeat train/late modal comparisons. Plus arm disjoint final adjacent TV .995443/.980632/.992839, heldout modal mass .000651/.000326/0. Archive cross-validation independently rehashed80 games with78 complete and2 failures; typed panel crosswalk.',status='ACCEPTED_DERIVED_AND_CHECKED',evidence=[S.name+'/'+p for p in ['THEORY.md','SEQUENCE107.json','SEQUENCE107.npz','COMPREHENSIVE107.json','SUMMARY107.json','INDEPENDENT107.json']],limit='Finite actual visited path distribution not exact original tree snapshots, independent repetitions on same roots, no population or physical convergence. Existing game evidence, no new search or matched cost.')
 ]
assert not set(x['id'] for x in newclaims)&set(x['id'] for x in c['claims']);c['claims']+=newclaims
items=[]
for k,s in scopes.items():
 ff=fmap[k];items.append(dict(id=k,decision='PARTIAL_CORRECTED_DIAGNOSTIC' if k in partial else 'ACCEPTED_CORRECTED_SCOPED_ARTIFACT',original_source=sm[k],acceptance_contract=sm[k]['acceptance'],method=s,figures=[f['figure'] for f in ff],png_sha=ff[0]['png_sha'],pdf_sha=ff[0]['pdf_sha'],figure_hashes=ff,original_science='NOT_CERTIFIED',remaining_limit='Native physical objectivity/envariance, physical thermal and critical identifications remain open.'))
for an in ans:next(x for x in items if x['id']==an['id'])['animations']=[an]
dump(S/'ITEM_RECONSTRUCTION107.json',dict(status='SCOPED_CONVERGENCE',items=items,prior_report_artifacts=old,corrected_artifacts_total=103,original_scientific_certifications=0))
c.update(status='SCOPED_CONVERGENCE',accepted_subclaims=67,new_accepted_subclaims=3,new_corrected_artifacts=5,corrected_report_artifacts_accepted=old+acc,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION107.json'),scope='Five corrected scoped record/ensemble reports; native physical objectivity and prior partial science unresolved; six open claims unchanged.')
assert sum(x['status'].startswith('OPEN') for x in c['claims'])==6 and sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==67
dump(S/'CONVERGENCE107.json',c)
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS106.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ev=[]
for x in rows:
 k=x['id'];x['R107_evidence']=scopes.get(k,'');x['R107_scope_status']=next((i['decision'] for i in items if i['id']==k),'')
 if k in scopes:
  y=cat[k];ev.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(f['figure'] for f in fmap[k])+(';'+';'.join(a['path'] for a in ans if a['id']==k) if False else ''),source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R107_scope_status'],scope=scopes[k]))
assert len(rows)==121 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows);cw(S/'ORIGINAL_OUTPUT_PROGRESS107.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE107.csv',ev)
qm=cr(O/'QUALITY_MATRIX106.csv')
for x in qm:
 k=x['id'];x['R107_convergence_subclaims']=';'.join(z['id'] for z in newclaims if k in z['items']);x['R107_open_subclaims']='Q-RECORD-03;STAT-TRANSFER-04;THERMO-PHYSICAL-04' if k in scopes else '';x['R107_scope']=scopes.get(k,'')
 if k in scopes:x['latest_stage']='107';x['latest_scope']=scopes[k];x['corrected_output_state']=next(i['decision'] for i in items if i['id']==k)+'_R107'
cw(S/'QUALITY_MATRIX107.csv',qm)
dump(S/'ITEM_CONVERGENCE107.json',dict(items=[dict(id=x['id'],accepted=x['R107_convergence_subclaims'],scope=x['R107_scope'],remaining_final_acceptance=x['final_acceptance']) for x in qm if x['R107_scope']],claims=newclaims,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX106.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE106.json'),artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION107.json')))
prev.update(figure_pairs=823,distinct_png_sha=823,files_paired=1646,current_pairs=11,prior_pairs=812,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY107.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE107.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS107.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX107.csv'),corrected_report_artifact_accepted=old+acc,accepted_corrected_subclaims=67,final_scientific_certified=0,animation_scope='R107 no new animation; original record reports static; prior animations retained')
prev['stages'][S.name]=11;prev['original_output_evidence'].update(current=5,R55_R107_union=121,scope='121 scoped coverage; 103 corrected artifact acceptances,67 scoped claims; six open claims.')
dump(S/'PROGRESS107.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT107.md').write_text('# RESTORE107 original output crosswalk\n\n'+ '\n'.join(f"- {k}: {scopes[k]} ({'; '.join(f['figure'] for f in fmap[k])})" for k in scopes)+'\n\nFull scientific certification remains 0/121.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
owners={x['owner'] for x in rows if x['id'] in scopes};print('OWNERS',owners,flush=True)
for node in dag['nodes']:
 if node['id'] in owners:
  ks=[k for k in scopes if any(x['id']==k and x['owner']==node['id'] for x in rows)]
  node['restore107_followup']=dict(evidence='4184 raw receipts,3456 native paths,442368 backups,25920 record fragment cases,10368 Schmidt and sequence TV checks;80 archived games',accepted_subclaims=[z['id'] for z in newclaims if set(ks)&set(z['items'])],corrected_artifacts=[k for k in acc if k in ks],partial=[k for k in partial if k in ks],remaining='Native physical objectivity/envariance and prior physical identifications unresolved.',artifact=S.name+'/{ORIGINAL_OUTPUT_REPORT107.md,ITEM_RECONSTRUCTION107.json,CONVERGENCE107.json}')
dag.update(revision='RESTORE107_20261129',scope='Convergence: fixed-pointer SBS bounds, actual sequence stability and comprehensive reconstruction',previous_entry=dag['entry'],entry=sorted(owners)[0],supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE108-LEGACY-TRAINING-FINAL-SCIENCE',mainline_priorities=['R108 L46/L47 authentic archived training and final science obligation assessment; inspect exact remaining acceptance','Direct original reconstruction; no optimizer drift','Six open science claims, Q10 Q36 Q19/Q20 partial'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX107.csv',convergence_ledger='CONVERGENCE107.json')
rec=dict(status='five_corrected_artifacts_three_new_scoped_claims',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=0,cumulative_fixed_root_histories=93336,fresh_backups=0,reused_native_paths=3456,raw_receipts=4184,native_backups=442368,record_states=5184,fragment_cases=25920,schmidt_cases=10368,sequence_TV_checks=10368,heldout_root_arm_conditions=432,archived_games=80,complete_games=78,figures=11,animations=0,retained_pairs=823,original_evidence_items=5,original_evidence_union_R55_R107=121,original_obligations=121,corrected_report_artifact_accepted=103,new_corrected_artifacts=5,accepted_corrected_subclaims=67,new_accepted_subclaims=3,final_scientific_certified=0,native_subagent='NOT_RUN',remaining='18 corrected artifact obligations; six open science claims; authentic archived training and final science audit next.')
for f in ['REGISTRATION.json','THEORY_REGISTERED107.md','RECORD107.json','SEQUENCE107.json','SEQUENCE107.npz','COMPREHENSIVE107.json','ENVARIANCE107.json','ENVARIANCE_EXTENSION107.md','SUMMARY107.json','INDEPENDENT107.json','ORIGINAL_SOURCE107.json','CONVERGENCE107.json','ITEM_RECONSTRUCTION107.json','ORIGINAL_OUTPUT_REPORT107.md','ITEM_CONVERGENCE107.json','QUALITY_MATRIX107.csv','PLOT_MANIFEST107.json','PLOT_INVENTORY107.csv','ORIGINAL_OUTPUT_EVIDENCE107.csv','ORIGINAL_OUTPUT_PROGRESS107.csv','PROGRESS107.json','THEORY.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md']:rec[f+'_sha256']=sha(S/f)
dag['restore107']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore107']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=v['source_hashes']);dump(S/'PROVENANCE.json',prov)
files=[str(x.relative_to(S)) for x in S.rglob('*') if x.is_file() and '__pycache__' not in x.parts and not x.name.endswith('.part') and x.name not in ('publish107.log','backup107.log','RUN_MANIFEST107.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json')]
raw=v['raw_receipts'];assert len(raw)==4184
manifest=dict(schema='mqft_restore107_convergence_run_v1',parent=parent,status='completed_scoped',command='bash execute107.sh',files={f:sha(S/f) for f in sorted(files)},inputs=v['source_hashes'],prior_raw_receipts=raw,software=v['software'],limits='Same-agent independent partial trace, Born/SVD, Schmidt, cumulative TV and archived game terminal checks; no native physical objectivity.',backup_policy='Dropbox only')
dump(S/'RUN_MANIFEST107.json',manifest)
dst=P/'research/restore107';assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST107.json']:
 if f=='CURRENT_RESEARCH_PLAN_before.md':continue
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS107.csv','ORIGINAL_OUTPUT_EVIDENCE107.csv','PLOT_INVENTORY107.csv','PROGRESS107.json','QUALITY_MATRIX107.csv','CONVERGENCE107.json','ITEM_RECONSTRUCTION107.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE107_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE107_RESULTS.md')
for f in ['CORE_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md']:assert sha(S/f)==sha(A69/f)==sha(dst/f)
git('add','research/restore107','docs')
# Verify byte-locked preregistration.
assert sha(S/'THEORY_REGISTERED107.md')==r['contract_sha']==sha(dst/'THEORY_REGISTERED107.md')
git('diff','--cached','--check','--','.',':(exclude)research/restore107/logs',':(exclude)research/restore107/CORE_POLICY.md',':(exclude)research/restore107/QUANTUM_REPRESENTATION_POLICY.md')
git('commit','-m','RESTORE107: fixed-pointer SBS bounds and actual visited-path stability')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain');print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
git('bundle','create',str(S/'MQFT_RESTORE107.git.bundle'),'--all');git('bundle','verify',str(S/'MQFT_RESTORE107.git.bundle'))
git('archive','--format=zip','--output='+str(S/'MQFT_RESTORE107_SOURCE.zip'),'HEAD')
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST107.json'),source_zip_sha256=sha(S/'MQFT_RESTORE107_SOURCE.zip'),git_bundle_sha256=sha(S/'MQFT_RESTORE107.git.bundle'),progress_sha256=sha(S/'PROGRESS107.json'),fresh_paths=0,fresh_backups=0,figures=11,animations=0,cumulative_retained_pairs=823,original_union=121,accepted_corrected_subclaims=67,corrected_report_artifact_accepted=103,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',pub,flush=True)
