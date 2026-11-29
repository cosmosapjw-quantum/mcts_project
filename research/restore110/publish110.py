from base61 import *
import csv,shutil,subprocess
from PIL import Image
O=B/'mqft_restore109_20261129';A69=B/'mqft_restore69_20261126';P=B/'mqft_restore39_20261125/repo'
parent='fecfb0033d3423639420fef5f1660b84420a6010'
def cr(p):
 with p.open() as f:return list(csv.DictReader(f))
def cw(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
assert git('rev-parse','HEAD')==parent and not git('status','--porcelain') and git('ls-remote','origin','refs/heads/main').split()[0]==parent
r=read(S/'REGISTRATION.json');assert r['contract_sha']==sha(S/'THEORY_REGISTERED110.md') and r['parent_dag_sha']==sha(O/'DAG.json') and r['parent']==parent
for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(O/f)==sha(A69/f)
v=read(S/'INDEPENDENT110.json');q=read(S/'SUMMARY110.json');pm=read(S/'PLOT_MANIFEST110.json');ac=read(S/'ACQUISITION110.json');sup=read(S/'ATLAS_SUPPLEMENT110.json')
assert v['status']==q['status']=='PASS_SCOPED' and len(pm['figures'])==5 and not pm['animations']
assert ac['fresh_paths']==1152 and ac['fresh_backups']==110592 and v['counts']['raw_receipts']==8652
assert read(S/'ATLAS_SUPPLEMENT_VERIFY110.json')['status']=='PASS_LOCAL_LINKS' and len(sup['items'])==11
assert all(sha(S/k)==h for k,h in pm['sources'].items())
prev=read(O/'PROGRESS109.json');inv=cr(O/'PLOT_INVENTORY109.csv');assert len(inv)==829+2 and sha(O/'PLOT_INVENTORY109.csv')==prev['inventory_sha256']
for f in pm['figures']:
 p=S/'plots'/f['figure'];a=Path(str(p)+'.png');b=Path(str(p)+'.pdf');assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True)
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==836;cw(S/'PLOT_INVENTORY110.csv',inv)
c=read(O/'CONVERGENCE109.json');old=c['corrected_report_artifacts_accepted'];assert len(old)==105
def ev(*fs):return [S.name+'/'+f for f in fs]
newclaims=[
 dict(id='MEM-MIXTURE-49',stage=110,items=['L41','L42','L43','L38'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Frozen width-4 conditional count law under ideal independent uniforms is Bin(4,p); deterministic compressed state gives a mixture, variance 4*pbar*(1-pbar)+12 Var(p|S). Exact conditional KL projection identity separates within-cell information and model mismatch. 59904 heldout wave cases (11520 prospective); exact Fraction/Wolfram controls and direct PMF/variance/KL checks.',limit='Finite conditional count law, empirical mixture decomposition not unbiased population CMI; downstream marked law not determined by p alone; not physical fluctuations.',evidence=ev('THEORY.md','CONTROLS110.json','CLOSURE110.json','SUMMARY110.json','INDEPENDENT110.json')),
 dict(id='MEM-MARKED-PREDICT-50',stage=110,items=['L40','L41','L43','L48','L49','L38'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Prospectively frozen development-only clock, lag2, P, V, PV kernels on 24 new D4-disjoint geometries, independently acquired B64/B128,1152 paths and110592 backups. 33984 prospective endpoint cases. PV autonomous NLL better than clock and lag2 in21/21 point comparisons, pointwise positive intervals21 and17 respectively. PV vs P15/21 point,0/21 intervals; direct endpoint forecasts can outperform autonomous composition. Joint count-mark PV vs clock NLL positive all6 intervals. R102 baseline and independent fits exactly reproduced.',limit='Finite heldout Y endpoint and joint wave predictions, geometry-block pointwise uncertainty, not exact Markov closure, independent trials across all paths, or stationary physical timescales.',evidence=ev('THEORY.md','MODEL_FREEZE110.json','ACQUISITION110.json','CLOSURE110.json','BUDGET110.json','SUMMARY110.json','INDEPENDENT110.json')),
 dict(id='MEM-COARSE-COLLISION-51',stage=110,items=['L40','L41','L43','L44','L37'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='20887 prospective same-root/clock/PV-state pairs with unequal exact sector probabilities; g3 B64 core22 h16 state51 witness p=.365856766668/.749256244576, Bin(4,p) TV=.594892522052. This refutes exact one-wave count sufficiency for the tested binned state. Exact abstract same-p different-mark counterexample distinguishes conditional count sufficiency from marked sufficiency.',limit='Finite same-state collision in declared coarse bins, not exact full-NW or exact-p native collision, no universal impossibility; physical relaxation and autonomous corrected coupling flow remain open.',evidence=ev('THEORY.md','CLOSURE110.json','CONTROLS110.json','SUMMARY110.json','INDEPENDENT110.json'))]
assert not {x['id'] for x in newclaims}&{x['id'] for x in c['claims']};c['claims']+=newclaims
assert sum(x['status'].startswith('OPEN') for x in c['claims'])==6 and sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==75
fmap={x['id']:[f for f in pm['figures'] if x['id'] in f['ids']] for x in sup['items']}
items=[dict(id=k,decision='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE',figures=[f['figure'] for f in ff],figure_hashes=ff,method='Prospective finite marked-state closure and count-mixture diagnostics, exact count insufficiency for binned PV; original acceptance unchanged.',original_science='NOT_CERTIFIED') for k,ff in fmap.items()]
dump(S/'ITEM_RECONSTRUCTION110.json',dict(status='SCOPED_PROSPECTIVE_CLOSURE',items=items,prior_report_artifacts=old,corrected_artifacts_total=105,original_scientific_certifications=0,atlas_supplement='ATLAS_SUPPLEMENT110.html',atlas_supplement_sha256=sha(S/'ATLAS_SUPPLEMENT110.html')))
c.update(status='SCOPED_CONVERGENCE',accepted_subclaims=75,new_accepted_subclaims=3,new_corrected_artifacts=0,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION110.json'),scope='Prospective finite-horizon closure and exact count-mixture diagnostics; original 105 corrected scoped artifacts unchanged, 16 residual, six open claims unchanged.')
dump(S/'CONVERGENCE110.json',c)
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS109.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ee=[]
for x in rows:
 k=x['id'];x['R110_evidence']='Prospective marked-state closure; see atlas supplement and scoped evidence.' if k in fmap else '';x['R110_scope_status']='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE' if k in fmap else ''
 if k in fmap:
  y=cat[k];ee.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(f['figure'] for f in fmap[k]),source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R110_scope_status'],scope='Finite-horizon marked-state prediction; exact binned closure not established.'))
assert len(rows)==121 and len(ee)==11 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows);cw(S/'ORIGINAL_OUTPUT_PROGRESS110.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE110.csv',ee)
qm=cr(O/'QUALITY_MATRIX109.csv')
for x in qm:
 k=x['id'];x['R110_atlas']='ATLAS_SUPPLEMENT110.html' if k in fmap else '';x['R110_convergence_subclaims']=';'.join(z['id'] for z in newclaims if k in z['items']);x['R110_scope']='Finite-horizon marked-state supplementary result; no acceptance change.' if k in fmap else ''
cw(S/'QUALITY_MATRIX110.csv',qm)
dump(S/'ITEM_CONVERGENCE110.json',dict(items=items,claims=newclaims,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX109.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE109.json'),artifact_reconstruction_sha256=sha(S/'ITEM_RECONSTRUCTION110.json')))
prev.update(figure_pairs=836,distinct_png_sha=836,files_paired=1672,current_pairs=5,prior_pairs=831,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY110.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE110.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS110.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX110.csv'),accepted_corrected_subclaims=75,final_scientific_certified=0,animation_scope='No new animation; original R109 portable atlas and all prior plots retained.')
prev['stages'][S.name]=5;prev['original_output_evidence'].update(current=11,R55_R110_union=121,scope='121 mapped items; 105 corrected scoped artifacts unchanged,75 scoped claims, six open claims.')
prev['R110_supplement']=dict(counts=v['counts'],html_sha256=sha(S/'ATLAS_SUPPLEMENT110.html'),original_item_acceptances_unchanged=True)
dump(S/'PROGRESS110.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT110.md').write_text('# RESTORE110 original research atlas supplement\n\n[New supplementary report](ATLAS_SUPPLEMENT110.html) · [Theory](THEORY.md) · [Results](RESULTS_KO.md)\n\nOriginal 121 mapped; 105 corrected scoped artifacts unchanged; 16 physical residual; 75 scoped claims and six open. Five substantive plot pairs; R109 immutable.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
for node in dag['nodes']:
 ks=[x['id'] for x in rows if x['owner']==node['id'] and x['id'] in fmap]
 if ks:node['restore110_followup']=dict(original_items=ks,supplement=S.name+'/ATLAS_SUPPLEMENT110.html',accepted_subclaims=[z['id'] for z in newclaims if set(z['items'])&set(ks)],acceptance_change=False,remaining='Exact marked closure and physical clocks not established.')
dag.update(revision='RESTORE110_20261129',scope='Convergence: prospective marked-state finite-horizon closure and exact conditional count mixture',previous_entry=dag['entry'],entry='X-MEMORY',supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE111-CONTINUOUS-SELECTOR-MARKED-CLOSURE',mainline_priorities=['R111 continuous selector p and downstream marked law, new conditional state and falsifier','Keep R109 original atlas and R110 additive supplement; no repetition of unchanged finite bins','Six open claims,16 residual; no optimizer drift'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX110.csv',convergence_ledger='CONVERGENCE110.json')
rec=dict(status='prospective_scoped_closure_three_new_claims_no_acceptance_change',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=1152,cumulative_fixed_root_histories=94488,fresh_backups=110592,compatibility_replays=12,compatibility_backups=1536,figures=5,animations=0,retained_pairs=836,original_evidence_items=11,original_evidence_union_R55_R110=121,original_obligations=121,corrected_report_artifact_accepted=105,new_corrected_artifacts=0,accepted_corrected_subclaims=75,new_accepted_subclaims=3,final_scientific_certified=0,native_subagent='NOT_RUN',counts=v['counts'],remaining='MEM-CLOSURE-04 open; six open claims,16 physical residual. Next continuous selector and marked transition model.')
for f in ['REGISTRATION.json','THEORY_REGISTERED110.md','MODEL_FREEZE110.json','ACQUISITION110.json','CLOSURE110.json','BUDGET110.json','SUMMARY110.json','INDEPENDENT110.json','ORIGINAL_SOURCE110.json','CONVERGENCE110.json','ITEM_RECONSTRUCTION110.json','ORIGINAL_OUTPUT_REPORT110.md','ITEM_CONVERGENCE110.json','QUALITY_MATRIX110.csv','PLOT_MANIFEST110.json','PLOT_INVENTORY110.csv','ORIGINAL_OUTPUT_EVIDENCE110.csv','ORIGINAL_OUTPUT_PROGRESS110.csv','PROGRESS110.json','THEORY.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md','ATLAS_SUPPLEMENT110.html','ATLAS_SUPPLEMENT110.json','ATLAS_SUPPLEMENT_VERIFY110.json']:rec[f+'_sha256']=sha(S/f)
dag['restore110']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore110']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=v['source_hashes']);dump(S/'PROVENANCE.json',prov)
# Raw traces reside in the verified stage delta, not Git. Their exact hashes are in separate receipt maps.
files=[str(x.relative_to(S)) for x in S.rglob('*') if x.is_file() and '__pycache__' not in x.parts and 'data' not in x.relative_to(S).parts and not x.name.endswith('.part') and x.name not in ('publish110.log','backup110.log','RUN_MANIFEST110.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json')]
raw={r['path']:r['sha256'] for r in read(S/'FRESH110_AUDIT.json')['raw_receipts']};diag={r['path']:r['sha256'] for r in read(S/'COMPAT110_AUDIT.json')['raw_receipts']};prior={r['path']:r['sha256'] for r in read(S/'HISTORY110_AUDIT.json')['raw_receipts']}
assert len(raw)==1152 and len(diag)==12 and len(prior)==7488 and prior|raw|diag==v['raw_receipts']
assert all(sha(B/k)==h for k,h in (prior|raw|diag).items())
manifest=dict(schema='mqft_restore110_convergence_run_v1',parent=parent,status='completed_scoped',command='bash execute110.sh (fresh scratch stage, exact historical data required)',files={f:sha(S/f) for f in sorted(files)},inputs=v['source_hashes'],prior_raw_receipts=prior,raw_receipts=raw,diagnostic_receipts=diag,software=v['software'],limits='Prospective finite-horizon marked state and exact conditional count mixture; no exact closure or physical relaxation. Same-agent independent algorithms.',backup_policy='Dropbox only')
dump(S/'RUN_MANIFEST110.json',manifest)
dst=P/'research/restore110';assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST110.json']:
 if f=='CURRENT_RESEARCH_PLAN_before.md':continue
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS110.csv','ORIGINAL_OUTPUT_EVIDENCE110.csv','PLOT_INVENTORY110.csv','PROGRESS110.json','QUALITY_MATRIX110.csv','CONVERGENCE110.json','ITEM_RECONSTRUCTION110.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE110_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE110_RESULTS.md')
(P/'docs/RESTORE110_ATLAS.md').write_text('# RESTORE110 supplemental atlas\n\n[Original immutable R109 atlas](../research/restore109/deliverable/index.html) · [R110 supplemental results](../research/restore110/ATLAS_SUPPLEMENT110.html) · [R110 theory](RESTORE110_THEORY.md).\n')
git('add','research/restore110','docs')
assert sha(S/'THEORY_REGISTERED110.md')==r['contract_sha']==sha(dst/'THEORY_REGISTERED110.md')
git('diff','--cached','--check','--','.',':(exclude)research/restore110/logs',':(exclude)research/restore110/CORE_POLICY.md',':(exclude)research/restore110/QUANTUM_REPRESENTATION_POLICY.md',':(exclude)research/restore110/fit110.py')
git('commit','-m','RESTORE110: prospective marked-state closure and count-mixture diagnostics')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain');print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
print('REMOTE VERIFIED',remote,flush=True)
git('bundle','create',str(S/'MQFT_RESTORE110.git.bundle'),'--all');git('bundle','verify',str(S/'MQFT_RESTORE110.git.bundle'))
git('archive','--format=zip','--output='+str(S/'MQFT_RESTORE110_SOURCE.zip'),'HEAD')
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST110.json'),source_zip_sha256=sha(S/'MQFT_RESTORE110_SOURCE.zip'),git_bundle_sha256=sha(S/'MQFT_RESTORE110.git.bundle'),progress_sha256=sha(S/'PROGRESS110.json'),fresh_paths=1152,fresh_backups=110592,compatibility_replays=12,figures=5,animations=0,cumulative_retained_pairs=836,original_union=121,accepted_corrected_subclaims=75,corrected_report_artifact_accepted=105,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',pub,flush=True)
