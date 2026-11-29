from base61 import *
import csv,shutil,subprocess
from PIL import Image
O=B/'mqft_restore110_20261129';A69=B/'mqft_restore69_20261126';P=B/'mqft_restore39_20261125/repo'
parent='be275fd00594b3a7ec2d53e8b32ca5e60f8daf61'
def cr(p):
 with p.open() as f:return list(csv.DictReader(f))
def cw(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
assert git('rev-parse','HEAD')==parent and not git('status','--porcelain') and git('ls-remote','origin','refs/heads/main').split()[0]==parent
r=read(S/'REGISTRATION.json');assert r['contract_sha']==sha(S/'THEORY_REGISTERED111.md') and r['parent_dag_sha']==sha(O/'DAG.json') and r['parent']==parent
for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(O/f)==sha(A69/f)
v=read(S/'INDEPENDENT111.json');q=read(S/'SUMMARY111.json');pm=read(S/'PLOT_MANIFEST111.json');ac=read(S/'ACQUISITION111.json');sup=read(S/'ATLAS_SUPPLEMENT111.json')
assert v['status']==q['status']=='PASS_SCOPED' and len(pm['figures'])==5 and not pm['animations']
assert ac['fresh_paths']==768 and ac['fresh_backups']==73728 and v['counts']['raw_receipts']==9408
assert read(S/'ATLAS_SUPPLEMENT_VERIFY111.json')['status']=='PASS_LOCAL_LINKS' and len(sup['items'])==11
assert all(sha(S/k)==h for k,h in pm['sources'].items())
prev=read(O/'PROGRESS110.json');inv=cr(O/'PLOT_INVENTORY110.csv');assert len(inv)==836 and sha(O/'PLOT_INVENTORY110.csv')==prev['inventory_sha256']
for f in pm['figures']:
 p=S/'plots'/f['figure'];a=Path(str(p)+'.png');b=Path(str(p)+'.pdf');assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True)
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==841;cw(S/'PLOT_INVENTORY111.csv',inv)
c=read(O/'CONVERGENCE110.json');old=c['corrected_report_artifacts_accepted'];assert len(old)==105
def ev(*fs):return [S.name+'/'+f for f in fs]
newclaims=[
 dict(id='MEM-SELECTOR-BOUND-52',stage=111,items=['L16','L38','L41','L42','L43'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Exact initial legal root selector and sector count law from native N,W,prior and clock. Same-action projected history with mark grid .1 yields score error <=.05 in real arithmetic and selector KL <=1/72 per selection or1/18 per width4 wave by Hoeffding. Conditional mixture convexity bounds the selector part of compatible projected path KL. New768 actual paths and73728 backups; max fresh score error .049999997, selector KL .005260347 and count KL .012966604; initial selector and count law difference zero. Wolfram and independent numeric checks.',limit='Same action history, fixed initial state, ideal conditional root law; actual float32 tolerance checked. No bound for unknown mark component or autonomous divergent trajectories.',evidence=ev('THEORY.md','CONTROLS111.json','PATH111.json','SUMMARY111.json','INDEPENDENT111.json')),
 dict(id='MEM-PROJECTED-PATH-53',stage=111,items=['L40','L41','L43','L48','L49'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Normalized projected action-mark-depth path law with three positive hierarchical conditional emission models C/M/D frozen on4032 old development paths. 58752 observed path/start/horizon cases incl6912 new. Fresh54 conditions M vs C37 point31 positive CI; D vs M worse all54,36 negative CI. Independent scalar fit and path likelihood verified. First-unvisited no earlier same-action draw: 564960 actual eligible events across prior and fresh, zero depth>1; C/M/D positive model off-support mass and simulated555/23/1 first-wave violations in fresh retained.',limit='Finite same-alphabet projected path cross-entropy, not true joint KL or strong native Markov sufficiency. Support regularity observed, source mechanism not yet certified; no refit or posthoc constrained rollout.',evidence=ev('THEORY.md','MODEL_FREEZE111.json','PATH111.json','SUPPORT111.json','SUMMARY111.json','INDEPENDENT111.json')),
 dict(id='MEM-AUTONOMOUS-54',stage=111,items=['L37','L39','L40','L43','L44','L48','L49'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Autonomous marked-wave simulation from exact observed initial state with continuous recomputed selector, quantized marks and depth updates, no future observations; 9504 endpoint cases incl6912 fresh,64 particles/start/model. M vs R110 PV NLL48/54 point30 positive CI1 negative CI; D vs PV50/54 point27 positive CI1 negative; D vs M29/54 point0 positive/negative CI. Independent scalar rollout agrees. Continuous endpoint moments and first-wave joint negative cases preserved.',limit='Approximate generative model, finite same-target prediction, MC smoothing and half-bank uncertainty; simulated particle waves are not native histories. No exact marked closure or physical clock.',evidence=ev('THEORY.md','ROLLOUT111.json','ROLLOUT111.npz','SUMMARY111.json','INDEPENDENT111.json','SUPPORT111.json'))]
assert not {x['id'] for x in newclaims}&{x['id'] for x in c['claims']};c['claims']+=newclaims
assert sum(x['status'].startswith('OPEN') for x in c['claims'])==6 and sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==78
fmap={x['id']:[f for f in pm['figures'] if x['id'] in f['ids']] for x in sup['items']}
items=[dict(id=k,decision='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE',figures=[f['figure'] for f in ff],figure_hashes=ff,method='Continuous selector, projected marked path and autonomous prediction with downstream approximation; original acceptance unchanged.',original_science='NOT_CERTIFIED') for k,ff in fmap.items()]
dump(S/'ITEM_RECONSTRUCTION111.json',dict(status='SCOPED_PROSPECTIVE_CLOSURE',items=items,prior_report_artifacts=old,corrected_artifacts_total=105,original_scientific_certifications=0,atlas_supplement='ATLAS_SUPPLEMENT111.html',atlas_supplement_sha256=sha(S/'ATLAS_SUPPLEMENT111.html')))
c.update(status='SCOPED_CONVERGENCE',accepted_subclaims=78,new_accepted_subclaims=3,new_corrected_artifacts=0,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION111.json'),scope='Continuous-selector bound and prospective marked-path/rollout diagnostics; original 105 corrected scoped artifacts unchanged, 16 residual, six open claims unchanged.')
dump(S/'CONVERGENCE111.json',c)
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS110.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ee=[]
for x in rows:
 k=x['id'];x['R111_evidence']='Continuous selector and marked-path closure; see atlas supplement and scoped evidence.' if k in fmap else '';x['R111_scope_status']='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE' if k in fmap else ''
 if k in fmap:
  y=cat[k];ee.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(f['figure'] for f in fmap[k]),source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R111_scope_status'],scope='Continuous selector and approximate marked-law prediction; exact downstream closure unresolved.'))
assert len(rows)==121 and len(ee)==11 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows);cw(S/'ORIGINAL_OUTPUT_PROGRESS111.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE111.csv',ee)
qm=cr(O/'QUALITY_MATRIX110.csv')
for x in qm:
 k=x['id'];x['R111_atlas']='ATLAS_SUPPLEMENT111.html' if k in fmap else '';x['R111_convergence_subclaims']=';'.join(z['id'] for z in newclaims if k in z['items']);x['R111_scope']='Continuous selector and marked-path supplementary result; no acceptance change.' if k in fmap else ''
cw(S/'QUALITY_MATRIX111.csv',qm)
dump(S/'ITEM_CONVERGENCE111.json',dict(items=items,claims=newclaims,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX110.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE110.json'),artifact_reconstruction_sha256=sha(S/'ITEM_RECONSTRUCTION111.json')))
prev.update(figure_pairs=841,distinct_png_sha=841,files_paired=1682,current_pairs=5,prior_pairs=836,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY111.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE111.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS111.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX111.csv'),accepted_corrected_subclaims=78,final_scientific_certified=0,animation_scope='No new animation; original R110 portable atlas and all prior plots retained.')
prev['stages'][S.name]=5;prev['original_output_evidence'].update(current=11,R55_R111_union=121,scope='121 mapped items; 105 corrected scoped artifacts unchanged,78 scoped claims, six open claims.')
prev['R111_supplement']=dict(counts=v['counts'],html_sha256=sha(S/'ATLAS_SUPPLEMENT111.html'),original_item_acceptances_unchanged=True)
dump(S/'PROGRESS111.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT111.md').write_text('# RESTORE111 original research atlas supplement\n\n[New supplementary report](ATLAS_SUPPLEMENT111.html) · [Theory](THEORY.md) · [Results](RESULTS_KO.md)\n\nOriginal 121 mapped; 105 corrected scoped artifacts unchanged; 16 physical residual; 78 scoped claims and six open. Five substantive plot pairs; R110 immutable.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
for node in dag['nodes']:
 ks=[x['id'] for x in rows if x['owner']==node['id'] and x['id'] in fmap]
 if ks:node['restore111_followup']=dict(original_items=ks,supplement=S.name+'/ATLAS_SUPPLEMENT111.html',accepted_subclaims=[z['id'] for z in newclaims if set(z['items'])&set(ks)],acceptance_change=False,remaining='Exact marked closure and physical clocks not established.')
dag.update(revision='RESTORE111_20261129',scope='Convergence: continuous selector and prospective projected marked-wave dynamics',previous_entry=dag['entry'],entry='X-MEMORY',supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE112-SUPPORT-AWARE-MARKED-CLOSURE',mainline_priorities=['R112 structurally justified support and within-wave downstream marked dependence','Keep R109 original atlas and R110/R111 additive supplements; no repetition of unchanged finite bins','Six open claims,16 residual; no optimizer drift'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX111.csv',convergence_ledger='CONVERGENCE111.json')
rec=dict(status='prospective_scoped_closure_three_new_claims_no_acceptance_change',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=768,cumulative_fixed_root_histories=95256,fresh_backups=73728,compatibility_replays=0,compatibility_backups=0,figures=5,animations=0,retained_pairs=841,original_evidence_items=11,original_evidence_union_R55_R111=121,original_obligations=121,corrected_report_artifact_accepted=105,new_corrected_artifacts=0,accepted_corrected_subclaims=78,new_accepted_subclaims=3,final_scientific_certified=0,native_subagent='NOT_RUN',counts=v['counts'],remaining='MEM-CLOSURE-04 open; six open claims,16 physical residual. Next structurally justified support and dependency-aware marked transition.')
for f in ['REGISTRATION.json','THEORY_REGISTERED111.md','MODEL_FREEZE111.json','ACQUISITION111.json','PATH111.json','ROLLOUT111.json','SUPPORT111.json','CONTROLS111.json','SUMMARY111.json','INDEPENDENT111.json','ORIGINAL_SOURCE111.json','CONVERGENCE111.json','ITEM_RECONSTRUCTION111.json','ORIGINAL_OUTPUT_REPORT111.md','ITEM_CONVERGENCE111.json','QUALITY_MATRIX111.csv','PLOT_MANIFEST111.json','PLOT_INVENTORY111.csv','ORIGINAL_OUTPUT_EVIDENCE111.csv','ORIGINAL_OUTPUT_PROGRESS111.csv','PROGRESS111.json','THEORY.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md','ATLAS_SUPPLEMENT111.html','ATLAS_SUPPLEMENT111.json','ATLAS_SUPPLEMENT_VERIFY111.json']:rec[f+'_sha256']=sha(S/f)
dag['restore111']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore111']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=v['source_hashes']);dump(S/'PROVENANCE.json',prov)
# Raw traces reside in the verified stage delta, not Git. Their exact hashes are in separate receipt maps.
files=[str(x.relative_to(S)) for x in S.rglob('*') if x.is_file() and '__pycache__' not in x.parts and 'data' not in x.relative_to(S).parts and not x.name.endswith('.part') and x.name not in ('publish111.log','backup111.log','priorverify111.log','PRIOR_SNAPSHOT_VERIFY111.json','RUN_MANIFEST111.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json')]
raw={r['path']:r['sha256'] for r in read(S/'EXTRACT_fresh111.json')['raw_receipts']};diag={};prior={r['path']:r['sha256'] for role in ['old','external'] for r in read(S/f'EXTRACT_{role}111.json')['raw_receipts']}
assert len(raw)==768 and len(prior)==8640 and prior|raw==v['raw_receipts']
assert all(sha(B/k)==h for k,h in (prior|raw|diag).items())
manifest=dict(schema='mqft_restore111_convergence_run_v1',parent=parent,status='completed_scoped',command='bash execute111.sh (fresh scratch stage, exact historical data required)',files={f:sha(S/f) for f in sorted(files)},inputs=v['source_hashes'],prior_raw_receipts=prior,raw_receipts=raw,diagnostic_receipts=diag,software=v['software'],limits='Continuous-selector bound and prospective projected marked law; no exact downstream closure or physical relaxation. Same-agent independent algorithms.',backup_policy='Dropbox only')
dump(S/'RUN_MANIFEST111.json',manifest)
dst=P/'research/restore111';assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST111.json']:
 if f=='CURRENT_RESEARCH_PLAN_before.md':continue
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS111.csv','ORIGINAL_OUTPUT_EVIDENCE111.csv','PLOT_INVENTORY111.csv','PROGRESS111.json','QUALITY_MATRIX111.csv','CONVERGENCE111.json','ITEM_RECONSTRUCTION111.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE111_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE111_RESULTS.md')
(P/'docs/RESTORE111_ATLAS.md').write_text('# RESTORE111 supplemental atlas\n\n[Original immutable R109 atlas](../research/restore109/deliverable/index.html) · [R111 supplemental results](../research/restore111/ATLAS_SUPPLEMENT111.html) · [R111 theory](RESTORE111_THEORY.md).\n')
git('add','research/restore111','docs')
assert sha(S/'THEORY_REGISTERED111.md')==r['contract_sha']==sha(dst/'THEORY_REGISTERED111.md')
git('diff','--cached','--check','--','.',':(exclude)research/restore111/logs',':(exclude)research/restore111/CORE_POLICY.md',':(exclude)research/restore111/QUANTUM_REPRESENTATION_POLICY.md',':(exclude)research/restore111/rawaudit111.py')
git('commit','-m','RESTORE111: continuous selector and projected marked-wave dynamics')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain');print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
print('REMOTE VERIFIED',remote,flush=True)
git('bundle','create',str(S/'MQFT_RESTORE111.git.bundle'),'--all');git('bundle','verify',str(S/'MQFT_RESTORE111.git.bundle'))
git('archive','--format=zip','--output='+str(S/'MQFT_RESTORE111_SOURCE.zip'),'HEAD')
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST111.json'),source_zip_sha256=sha(S/'MQFT_RESTORE111_SOURCE.zip'),git_bundle_sha256=sha(S/'MQFT_RESTORE111.git.bundle'),progress_sha256=sha(S/'PROGRESS111.json'),fresh_paths=768,fresh_backups=73728,compatibility_replays=0,figures=5,animations=0,cumulative_retained_pairs=841,original_union=121,accepted_corrected_subclaims=78,corrected_report_artifact_accepted=105,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',pub,flush=True)
