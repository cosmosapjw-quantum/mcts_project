from base61 import *
import csv,shutil,subprocess
from PIL import Image
O=B/'mqft_restore111_20261129';A69=B/'mqft_restore69_20261126';P=B/'mqft_restore39_20261125/repo'
parent='6d9e9340090346342ad6519a0a60ada69eb10996'
def cr(p):
 with p.open() as f:return list(csv.DictReader(f))
def cw(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
assert git('rev-parse','HEAD')==parent and not git('status','--porcelain') and git('ls-remote','origin','refs/heads/main').split()[0]==parent
r=read(S/'REGISTRATION.json');assert r['contract_sha']==sha(S/'THEORY_REGISTERED112.md') and r['parent_dag_sha']==sha(O/'DAG.json') and r['parent']==parent
for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(O/f)==sha(A69/f)
v=read(S/'INDEPENDENT112.json');q=read(S/'SUMMARY112.json');pm=read(S/'PLOT_MANIFEST112.json');ac=read(S/'ACQUISITION112.json');sup=read(S/'ATLAS_SUPPLEMENT112.json')
assert v['status']==q['status']=='PASS_SCOPED' and len(pm['figures'])==4 and not pm['animations']
assert ac['fresh_paths']==576 and ac['fresh_backups']==55296 and v['counts']['raw_receipts']==9984
assert read(S/'ATLAS_SUPPLEMENT_VERIFY112.json')['status']=='PASS_LOCAL_LINKS' and len(sup['items'])==11
assert all(sha(S/k)==h for k,h in pm['sources'].items())
prev=read(O/'PROGRESS111.json');inv=cr(O/'PLOT_INVENTORY111.csv');assert len(inv)==841 and sha(O/'PLOT_INVENTORY111.csv')==prev['inventory_sha256']
for f in pm['figures']:
 p=S/'plots'/f['figure'];a=Path(str(p)+'.png');b=Path(str(p)+'.pdf');assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True)
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==845;cw(S/'PLOT_INVENTORY112.csv',inv)
c=read(O/'CONVERGENCE111.json');old=c['corrected_report_artifacts_accepted'];assert len(old)==105
def ev(*fs):return [S.name+'/'+f for f in fs]
newclaims=[
 dict(id='MEM-FRONTIER-55',stage=112,items=['L39','L40','L41','L42','L43','L44'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Pinned isolated R74 source: clean width4, TT/PW/caps off, all selections before expansion. Every proper selected path prefix expanded before wave, leaf terminal/unexpanded, distinct leaves antichain. All unvisited root selections depth1, repeated same unvisited child same mark under deterministic evaluator; visited nonterminal depth2..1+prior max, terminal root fixed mark. 9984 actual histories,1198080 events,299520 waves checked;607584 unvisited,19309 unvisited repeats,21233 duplicate leaf occurrences with equal marks,93874 visited repeat with40 same previous leaf. New576 histories and55296 backups,6499 terminal root events. Independent chronological check all fresh.',limit='Exact necessary frontier support for specified source/config and deterministic clean evaluator; not a generic asynchronous MCTS theorem, complete joint support or physical closure.',evidence=ev('THEORY.md','SOURCE_CONTRACT112.json','TOPOLOGY_old112.json','TOPOLOGY_fresh112.json','SUMMARY112.json','INDEPENDENT112.json')),
 dict(id='MEM-SUPPORT-PATH-56',stage=112,items=['L16','L38','L40','L41','L43','L48','L49'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Support-projected M (S) and exact unvisited duplicate copy (T) normalized on same projected path alphabet. NLL gain -log q(S) plus exact copy gain; shared symbol vs product same marginals KL=(m-1)H. 63936 actual path/start/horizon cases incl5184 fresh. T vs M improves54/54 fresh point and pointwise intervals, average1.351669 nat/event; random eight .042097 (34 intervals), tactical four3.970813 (54 intervals). 99.5796% full-budget S gain from immediate-terminal support. J visited-copy mixture fit old only, effect negligible.',limit='New known board/max-depth input, deliberately mixed geometry design; projected path cross entropy and exact support, not absolute joint path KL or universal full marked closure.',evidence=ev('THEORY.md','CONTROLS112.json','MODEL_FREEZE112.json','EVALUATION112.json','STRATA112.json','SUPPORT_GAIN112.json','INDEPENDENT112.json')),
 dict(id='MEM-STRUCTURED-ROLLOUT-57',stage=112,items=['L37','L39','L40','L41','L43','L44','L48','L49'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Autonomous C/M/D/S/T/J with frozen selector and projected state from actual start,64 particles/model. 6912 endpoints incl5184 fresh. Fresh per variant5013504 particle events; source necessary support violations M610682 vs S/T/J0, unvisited-repeat disagreement M22002 vs S21582 vs T/J0. T vs R110 PV improves54/54 endpoint NLL points43 positive CI; T vs M21/54 point0 positive/negative CI, mean-.001830 nat; J negligible. Independent scalar likelihood and simulation match.',limit='Necessary support satisfied by construction, no exact downstream law, simulation not native. Endpoint score improvement over coarser PV does not establish improvement over M or physical time.',evidence=ev('THEORY.md','EVALUATION112.json','STRATA112.json','SUMMARY112.json','INDEPENDENT112.json'))]
assert not {x['id'] for x in newclaims}&{x['id'] for x in c['claims']};c['claims']+=newclaims
assert sum(x['status'].startswith('OPEN') for x in c['claims'])==6 and sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==81
fmap={x['id']:[f for f in pm['figures'] if x['id'] in f['ids']] for x in sup['items']}
items=[dict(id=k,decision='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE',figures=[f['figure'] for f in ff],figure_hashes=ff,method='Source-derived necessary frontier support and exact unvisited copy, approximate marked law; original acceptance unchanged.',original_science='NOT_CERTIFIED') for k,ff in fmap.items()]
dump(S/'ITEM_RECONSTRUCTION112.json',dict(status='SCOPED_PROSPECTIVE_CLOSURE',items=items,prior_report_artifacts=old,corrected_artifacts_total=105,original_scientific_certifications=0,atlas_supplement='ATLAS_SUPPLEMENT112.html',atlas_supplement_sha256=sha(S/'ATLAS_SUPPLEMENT112.html')))
c.update(status='SCOPED_CONVERGENCE',accepted_subclaims=81,new_accepted_subclaims=3,new_corrected_artifacts=0,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION112.json'),scope='Source-derived frontier and prospective support-aware marked path/rollout; original 105 corrected scoped artifacts unchanged, 16 residual, six open claims unchanged.')
dump(S/'CONVERGENCE112.json',c)
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS111.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ee=[]
for x in rows:
 k=x['id'];x['R112_evidence']='Source-derived frontier and support-aware marked closure; see atlas supplement.' if k in fmap else '';x['R112_scope_status']='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE' if k in fmap else ''
 if k in fmap:
  y=cat[k];ee.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(f['figure'] for f in fmap[k]),source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R112_scope_status'],scope='Source-derived necessary support and approximate marked law; exact downstream closure unresolved.'))
assert len(rows)==121 and len(ee)==11 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows);cw(S/'ORIGINAL_OUTPUT_PROGRESS112.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE112.csv',ee)
qm=cr(O/'QUALITY_MATRIX111.csv')
for x in qm:
 k=x['id'];x['R112_atlas']='ATLAS_SUPPLEMENT112.html' if k in fmap else '';x['R112_convergence_subclaims']=';'.join(z['id'] for z in newclaims if k in z['items']);x['R112_scope']='Source-derived frontier and support-aware supplementary result; no acceptance change.' if k in fmap else ''
cw(S/'QUALITY_MATRIX112.csv',qm)
dump(S/'ITEM_CONVERGENCE112.json',dict(items=items,claims=newclaims,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX111.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE111.json'),artifact_reconstruction_sha256=sha(S/'ITEM_RECONSTRUCTION112.json')))
prev.update(figure_pairs=845,distinct_png_sha=845,files_paired=1690,current_pairs=4,prior_pairs=841,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY112.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE112.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS112.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX112.csv'),accepted_corrected_subclaims=81,final_scientific_certified=0,animation_scope='No new animation; original R109 portable atlas and all prior plots retained.')
prev['stages'][S.name]=4;prev['original_output_evidence'].update(current=11,R55_R112_union=121,scope='121 mapped items; 105 corrected scoped artifacts unchanged,81 scoped claims, six open claims.')
prev['R112_supplement']=dict(counts=v['counts'],html_sha256=sha(S/'ATLAS_SUPPLEMENT112.html'),original_item_acceptances_unchanged=True)
dump(S/'PROGRESS112.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT112.md').write_text('# RESTORE112 original research atlas supplement\n\n[New supplementary report](ATLAS_SUPPLEMENT112.html) · [Theory](THEORY.md) · [Results](RESULTS_KO.md)\n\nOriginal 121 mapped; 105 corrected scoped artifacts unchanged; 16 physical residual; 81 scoped claims and six open. Four substantive plot pairs; R109 immutable.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
for node in dag['nodes']:
 ks=[x['id'] for x in rows if x['owner']==node['id'] and x['id'] in fmap]
 if ks:node['restore112_followup']=dict(original_items=ks,supplement=S.name+'/ATLAS_SUPPLEMENT112.html',accepted_subclaims=[z['id'] for z in newclaims if set(z['items'])&set(ks)],acceptance_change=False,remaining='Exact marked closure and physical clocks not established.')
dag.update(revision='RESTORE112_20261129',scope='Convergence: source-derived frontier and support-aware marked-wave dynamics',previous_entry=dag['entry'],entry='X-MEMORY',supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE113-LOCAL-BRANCH-REPLAY',mainline_priorities=['R112 structurally justified support and within-wave downstream marked dependence','Keep R109 original atlas and R110-R112 additive supplements; no repetition of unchanged finite bins','Six open claims,16 residual; no optimizer drift'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX112.csv',convergence_ledger='CONVERGENCE112.json')
rec=dict(status='prospective_scoped_closure_three_new_claims_no_acceptance_change',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=576,cumulative_fixed_root_histories=95832,fresh_backups=55296,compatibility_replays=0,compatibility_backups=0,figures=4,animations=0,retained_pairs=845,original_evidence_items=11,original_evidence_union_R55_R112=121,original_obligations=121,corrected_report_artifact_accepted=105,new_corrected_artifacts=0,accepted_corrected_subclaims=81,new_accepted_subclaims=3,final_scientific_certified=0,native_subagent='NOT_RUN',counts=v['counts'],remaining='MEM-CLOSURE-04 open; six open claims,16 physical residual. Next source-matched local branch replay.')
for f in ['REGISTRATION.json','THEORY_REGISTERED112.md','MODEL_FREEZE112.json','ACQUISITION112.json','SOURCE_CONTRACT112.json','EVALUATION112.json','STRATA112.json','SUPPORT_GAIN112.json','CONTROLS112.json','SUMMARY112.json','INDEPENDENT112.json','ORIGINAL_SOURCE112.json','CONVERGENCE112.json','ITEM_RECONSTRUCTION112.json','ORIGINAL_OUTPUT_REPORT112.md','ITEM_CONVERGENCE112.json','QUALITY_MATRIX112.csv','PLOT_MANIFEST112.json','PLOT_INVENTORY112.csv','ORIGINAL_OUTPUT_EVIDENCE112.csv','ORIGINAL_OUTPUT_PROGRESS112.csv','PROGRESS112.json','THEORY.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md','ATLAS_SUPPLEMENT112.html','ATLAS_SUPPLEMENT112.json','ATLAS_SUPPLEMENT_VERIFY112.json']:rec[f+'_sha256']=sha(S/f)
dag['restore112']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore112']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=v['source_hashes']);dump(S/'PROVENANCE.json',prov)
# Raw traces reside in the verified stage delta, not Git. Their exact hashes are in separate receipt maps.
files=[str(x.relative_to(S)) for x in S.rglob('*') if x.is_file() and '__pycache__' not in x.parts and 'data' not in x.relative_to(S).parts and not x.name.endswith('.part') and x.name not in ('publish112.log','backup112.log','priorverify112.log','PRIOR_SNAPSHOT_VERIFY112.json','RUN_MANIFEST112.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json')]
raw={r['path']:r['sha256'] for r in read(S/'TOPOLOGY_fresh112.json')['raw_receipts']};diag={};prior={r['path']:r['sha256'] for role in ['old','r110','r111'] for r in read(S/f'TOPOLOGY_{role}112.json')['raw_receipts']}
assert len(raw)==576 and len(prior)==9408 and prior|raw==v['raw_receipts']
assert all(sha(B/k)==h for k,h in (prior|raw|diag).items())
manifest=dict(schema='mqft_restore112_convergence_run_v1',parent=parent,status='completed_scoped',command='bash execute112.sh (fresh scratch stage, exact historical data required)',files={f:sha(S/f) for f in sorted(files)},inputs=v['source_hashes'],prior_raw_receipts=prior,raw_receipts=raw,diagnostic_receipts=diag,software=v['software'],limits='Source-derived necessary frontier support and prospective approximate marked law; no exact downstream closure or physical relaxation. Same-agent independent algorithms.',backup_policy='Dropbox only')
dump(S/'RUN_MANIFEST112.json',manifest)
dst=P/'research/restore112';assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST112.json']:
 if f=='CURRENT_RESEARCH_PLAN_before.md':continue
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS112.csv','ORIGINAL_OUTPUT_EVIDENCE112.csv','PLOT_INVENTORY112.csv','PROGRESS112.json','QUALITY_MATRIX112.csv','CONVERGENCE112.json','ITEM_RECONSTRUCTION112.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE112_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE112_RESULTS.md')
(P/'docs/RESTORE112_ATLAS.md').write_text('# RESTORE112 supplemental atlas\n\n[Original immutable R109 atlas](../research/restore109/deliverable/index.html) · [R112 supplemental results](../research/restore112/ATLAS_SUPPLEMENT112.html) · [R112 theory](RESTORE112_THEORY.md).\n')
git('add','research/restore112','docs')
assert sha(S/'THEORY_REGISTERED112.md')==r['contract_sha']==sha(dst/'THEORY_REGISTERED112.md')
git('diff','--cached','--check','--','.',':(exclude)research/restore112/logs',':(exclude)research/restore112/CORE_POLICY.md',':(exclude)research/restore112/QUANTUM_REPRESENTATION_POLICY.md',':(exclude)research/restore112/rawaudit112.py')
git('commit','-m','RESTORE112: source-derived frontier and support-aware marked dynamics')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain');print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
print('REMOTE VERIFIED',remote,flush=True)
git('bundle','create',str(S/'MQFT_RESTORE112.git.bundle'),'--all');git('bundle','verify',str(S/'MQFT_RESTORE112.git.bundle'))
git('archive','--format=zip','--output='+str(S/'MQFT_RESTORE112_SOURCE.zip'),'HEAD')
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST112.json'),source_zip_sha256=sha(S/'MQFT_RESTORE112_SOURCE.zip'),git_bundle_sha256=sha(S/'MQFT_RESTORE112.git.bundle'),progress_sha256=sha(S/'PROGRESS112.json'),fresh_paths=576,fresh_backups=55296,compatibility_replays=0,figures=4,animations=0,cumulative_retained_pairs=845,original_union=121,accepted_corrected_subclaims=81,corrected_report_artifact_accepted=105,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',pub,flush=True)
