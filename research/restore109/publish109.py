from base61 import *
import csv,shutil,subprocess
from PIL import Image
O=B/'mqft_restore108_20261129';A69=B/'mqft_restore69_20261126';P=B/'mqft_restore39_20261125/repo'
parent='847f622d7d65dba3a492897f7ae15831f132b112'
def cr(p):
 with p.open() as f:return list(csv.DictReader(f))
def cw(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
assert git('rev-parse','HEAD')==parent and not git('status','--porcelain') and git('ls-remote','origin','refs/heads/main').split()[0]==parent
r=read(S/'REGISTRATION.json');assert r['contract_sha']==sha(S/'THEORY_REGISTERED109.md') and r['parent_dag_sha']==sha(O/'DAG.json') and r['parent']==parent
for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(O/f)==sha(A69/f)
v=read(S/'INDEPENDENT109.json');q=read(S/'INTEGRATION109.json');pm=read(S/'PLOT_MANIFEST109.json');rel=read(S/'RELEASE_PACKAGE109.json')
assert v['status']==q['status']=='PASS_SCOPED' and len(pm['figures'])==2 and not pm['animations'] and sha(S/rel['archive'])==rel['sha256']
assert all(sha(S/k)==h for k,h in pm['sources'].items())
prev=read(O/'PROGRESS108.json');inv=cr(O/'PLOT_INVENTORY108.csv');assert len(inv)==829 and sha(O/'PLOT_INVENTORY108.csv')==prev['inventory_sha256']
for f in pm['figures']:
 p=S/'plots'/f['figure'];a=Path(str(p)+'.png');b=Path(str(p)+'.pdf');assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True)
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==831;cw(S/'PLOT_INVENTORY109.csv',inv)
c=read(O/'CONVERGENCE108.json');old=c['corrected_report_artifacts_accepted'];assert len(old)==105
newclaims=read(S/'deliverable/tables/CLAIMS109.json')['new_claims']
for x in newclaims:
 x['evidence']=[S.name+'/'+p for p in ['THEORY.md','BRIDGE109.json','BRIDGE109.npz','INDEPENDENT109.json']]
assert len(newclaims)==2 and not set(x['id'] for x in newclaims)&set(x['id'] for x in c['claims']);c['claims']+=newclaims
assert sum(x['status'].startswith('OPEN') for x in c['claims'])==6 and sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==72
atlas={x['id']:x for x in read(S/'deliverable/tables/ITEMS109.json')['items']};assert len(atlas)==121
fmap={k:[f for f in pm['figures'] if k in f['ids']] for k in ('G23','Q35','Q37','Q40')}
items=[dict(id=k,decision='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE',figures=[f['figure'] for f in ff],png_sha=ff[0]['png_sha'],pdf_sha=ff[0]['pdf_sha'],figure_hashes=ff,method='Declared finite-state relative entropy coherence accounting and conditioning dephasing CMI; original acceptance unchanged.',original_science='NOT_CERTIFIED') for k,ff in fmap.items()]
dump(S/'ITEM_RECONSTRUCTION109.json',dict(status='SCOPED_INTEGRATED_DELIVERABLE',items=items,prior_report_artifacts=old,corrected_artifacts_total=105,original_scientific_certifications=0,integrated_original_items=121,atlas='deliverable/index.html',item_table_sha256=sha(S/'deliverable/tables/ITEMS109.json'),release=rel))
c.update(status='SCOPED_CONVERGENCE',accepted_subclaims=72,new_accepted_subclaims=2,new_corrected_artifacts=0,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION109.json'),scope='Integrated original 121-item deliverable; 105 corrected scoped artifacts unchanged; 16 physical residual; two supplemental finite-state coherence claims; six open claims unchanged.')
dump(S/'CONVERGENCE109.json',c)
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS108.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ev=[]
for x in rows:
 k=x['id'];a=atlas[k];x['R109_evidence']='Integrated atlas: original source, canonical figures, claims and residual scope; '+str(a['stage'])+' canonical stage.';x['R109_scope_status']='INTEGRATED_LINKED_NO_ACCEPTANCE_CHANGE'
 if k in fmap:
  y=cat[k];ev.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(f['figure'] for f in fmap[k]),source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE',scope='Declared finite record state coherence accounting; no native physical identification.'))
assert len(rows)==121 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows);cw(S/'ORIGINAL_OUTPUT_PROGRESS109.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE109.csv',ev)
qm=cr(O/'QUALITY_MATRIX108.csv')
for x in qm:
 k=x['id'];x['R109_atlas']='deliverable/items/'+k+'.html';x['R109_convergence_subclaims']=';'.join(z['id'] for z in newclaims if k in z['items']);x['R109_scope']='Integrated canonical original evidence and scoped residual; '+('supplementary finite record coherence calculation; ' if k in fmap else '')+'no change to acceptance.'
cw(S/'QUALITY_MATRIX109.csv',qm)
dump(S/'ITEM_CONVERGENCE109.json',dict(items=items,claims=newclaims,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX108.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE108.json'),artifact_reconstruction_sha256=sha(S/'ITEM_RECONSTRUCTION109.json')))
prev.update(figure_pairs=831,distinct_png_sha=831,files_paired=1662,current_pairs=2,prior_pairs=829,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY109.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE109.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS109.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX109.csv'),accepted_corrected_subclaims=72,final_scientific_certified=0,animation_scope='No new animation; nine verified animations included in portable atlas without recounting.')
prev['stages'][S.name]=2;prev['original_output_evidence'].update(current=4,R55_R109_union=121,scope='121 integrated original item coverage; 105 prior corrected artifact acceptances,72 scoped claims; six open claims; no new artifact acceptance.')
prev['integrated_release']=dict(q['counts'],archive_sha256=rel['sha256'],archive_bytes=rel['bytes'])
dump(S/'PROGRESS109.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT109.md').write_text('# RESTORE109 integrated original output atlas\n\nOpen [the offline atlas](deliverable/index.html) or read [the revised study](deliverable/study/REVISED_MQFT_STUDY.md).\n\nAll 121 original items mapped; 105 corrected scoped artifacts unchanged, 16 physical residual; 72 accepted scoped claims and 6 open. 161 selected plot pairs and 9 animations.\n\nSee [item table](deliverable/tables/ITEMS109.json), [claim ledger](deliverable/tables/CLAIMS109.json), [revised study](STUDY_SYNTHESIS109.md) and [release receipt](RELEASE_PACKAGE109.json).\n\nNew supplementary coherence/CMI plots: G23, Q35, Q37, Q40. Full original scientific certification remains 0/121.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
for node in dag['nodes']:
 ks=[x['id'] for x in rows if x['owner']==node['id']]
 node['restore109_integration']=dict(original_items=ks,atlas=S.name+'/deliverable/index.html',supplementary_claims=[z['id'] for z in newclaims if set(z['items'])&set(ks)],acceptance_change=False)
dag.update(revision='RESTORE109_20261129',scope='Convergence: integrated original research atlas; finite declared record coherence bridge',previous_entry=dag['entry'],entry='REPLAN-05',supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE110-CONTROLLED-MARKED-STATE-CLOSURE',mainline_priorities=['R110 controlled marked-state finite-memory closure with explicit candidate sufficient state and heldout falsification','Use R109 atlas as integrated research deliverable; do not repeat administrative counts or unchanged finite grids','Six open scientific claims and 16 residual physical obligations; no optimizer drift'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX109.csv',convergence_ledger='CONVERGENCE109.json')
rec=dict(status='integrated_scoped_deliverable_two_new_claims_no_acceptance_change',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=0,cumulative_fixed_root_histories=93336,fresh_backups=0,figures=2,animations=0,retained_pairs=831,original_evidence_items=4,original_evidence_union_R55_R109=121,original_obligations=121,corrected_report_artifact_accepted=105,new_corrected_artifacts=0,accepted_corrected_subclaims=72,new_accepted_subclaims=2,final_scientific_certified=0,native_subagent='NOT_RUN',counts=v['counts'],remaining='16 physical residual obligations; six open scientific claims. New constructive marked-state closure route next.',portable_release=rel)
for f in ['REGISTRATION.json','THEORY_REGISTERED109.md','BRIDGE109.json','BRIDGE109.npz','INTEGRATION109.json','RELEASE_PACKAGE109.json','OFFLINE_VERIFY109.json','EXTERNAL_REF_VERIFY109.json','INDEPENDENT109.json','BROWSER_QA109.json','CONVERGENCE109.json','ITEM_RECONSTRUCTION109.json','ORIGINAL_OUTPUT_REPORT109.md','ITEM_CONVERGENCE109.json','QUALITY_MATRIX109.csv','PLOT_MANIFEST109.json','PLOT_INVENTORY109.csv','ORIGINAL_OUTPUT_EVIDENCE109.csv','ORIGINAL_OUTPUT_PROGRESS109.csv','PROGRESS109.json','THEORY.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md','STUDY_SYNTHESIS109.md']:rec[f+'_sha256']=sha(S/f)
dag['restore109']=rec;dag['integrated_original_deliverable109']=dict(artifact=S.name+'/deliverable/index.html',receipt=S.name+'/RELEASE_PACKAGE109.json',sha256=rel['sha256'],counts=q['counts']);dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore109']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=v['source_hashes']);dump(S/'PROVENANCE.json',prov)
files=[str(x.relative_to(S)) for x in S.rglob('*') if x.is_file() and '__pycache__' not in x.parts and 'chrome_profile' not in x.parts and not x.name.endswith('.part') and x.name not in ('publish109.log','backup109.log','RUN_MANIFEST109.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json',rel['archive'])]
raw=v['raw_receipts'];assert len(raw)==4184
manifest=dict(schema='mqft_restore109_convergence_run_v1',parent=parent,status='completed_scoped',command='bash execute109.sh (fresh scratch stage)',files={f:sha(S/f) for f in sorted(files)},inputs=v['source_hashes'],prior_raw_receipts=raw,software=v['software'],portable_release=rel,limits='Declared finite record bridge and verified integrated offline artifact; no full historical native replay or physical certification; same-agent independent algorithms.',backup_policy='Dropbox only')
dump(S/'RUN_MANIFEST109.json',manifest)
dst=P/'research/restore109';assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST109.json']:
 if f=='CURRENT_RESEARCH_PLAN_before.md':continue
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS109.csv','ORIGINAL_OUTPUT_EVIDENCE109.csv','PLOT_INVENTORY109.csv','PROGRESS109.json','QUALITY_MATRIX109.csv','CONVERGENCE109.json','ITEM_RECONSTRUCTION109.json','RELEASE_PACKAGE109.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE109_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE109_RESULTS.md');shutil.copy2(S/'STUDY_SYNTHESIS109.md',P/'docs/RESTORE109_STUDY_SYNTHESIS.md')
git('add','research/restore109','docs')
assert sha(S/'THEORY_REGISTERED109.md')==r['contract_sha']==sha(dst/'THEORY_REGISTERED109.md')
# Historical byte-preserved evidence and logs are excluded from formatting-only checks.
git('diff','--cached','--check','--','.',':(exclude)research/restore109/deliverable',':(exclude)research/restore109/logs',':(exclude)research/restore109/CORE_POLICY.md',':(exclude)research/restore109/QUANTUM_REPRESENTATION_POLICY.md',':(exclude)research/restore109/THEORY.md',':(exclude)research/restore109/RESULTS_KO.md',':(exclude)research/restore109/DRIFT_WATCHDOG.md',':(exclude)research/restore109/NEXT_DYNAMICS.md',':(exclude)docs/RESTORE109_THEORY.md',':(exclude)docs/RESTORE109_RESULTS.md',':(exclude)docs/DRIFT_WATCHDOG.md',':(exclude)docs/NEXT_DYNAMICS.md')
git('commit','-m','RESTORE109: integrate original research atlas and declared coherence bridge')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain');print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
print('REMOTE VERIFIED',remote,flush=True)
git('bundle','create',str(S/'MQFT_RESTORE109.git.bundle'),'--all');git('bundle','verify',str(S/'MQFT_RESTORE109.git.bundle'))
git('archive','--format=zip','--output='+str(S/'MQFT_RESTORE109_SOURCE.zip'),'HEAD')
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST109.json'),source_zip_sha256=sha(S/'MQFT_RESTORE109_SOURCE.zip'),git_bundle_sha256=sha(S/'MQFT_RESTORE109.git.bundle'),progress_sha256=sha(S/'PROGRESS109.json'),portable_release_sha256=rel['sha256'],fresh_paths=0,fresh_backups=0,figures=2,animations=0,cumulative_retained_pairs=831,original_union=121,accepted_corrected_subclaims=72,corrected_report_artifact_accepted=105,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',pub,flush=True)
