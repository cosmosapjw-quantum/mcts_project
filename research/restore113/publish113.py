from base61 import *
import csv,shutil,subprocess
from PIL import Image
O=B/'mqft_restore112_20261129';A69=B/'mqft_restore69_20261126';P=B/'mqft_restore39_20261125/repo'
parent='0daf4cd141818f85e05e8606f5409638d80eb9db'
def cr(p):
 with p.open() as f:return list(csv.DictReader(f))
def cw(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
assert git('rev-parse','HEAD')==parent and not git('status','--porcelain') and git('ls-remote','origin','refs/heads/main').split()[0]==parent
r=read(S/'REGISTRATION.json');assert r['contract_sha']==sha(S/'THEORY_REGISTERED113.md') and r['parent_dag_sha']==sha(O/'DAG.json') and r['parent']==parent
for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(O/f)==sha(A69/f)
v=read(S/'INDEPENDENT113.json');q=read(S/'SUMMARY113.json');pm=read(S/'PLOT_MANIFEST113.json');ac=read(S/'REPLAY113.json');sup=read(S/'ATLAS_SUPPLEMENT113.json')
assert v['status']==q['status']=='PASS_SCOPED' and len(pm['figures'])==4 and not pm['animations']
assert ac['passed']==1344 and ac['counts']['events']==145920 and v['counts']['replayed_paths']==1344
assert read(S/'ATLAS_SUPPLEMENT_VERIFY113.json')['status']=='PASS_LOCAL_LINKS' and len(sup['items'])==11
assert all(sha(S/k)==h for k,h in pm['sources'].items())
prev=read(O/'PROGRESS112.json');inv=cr(O/'PLOT_INVENTORY112.csv');assert len(inv)==845 and sha(O/'PLOT_INVENTORY112.csv')==prev['inventory_sha256']
for f in pm['figures']:
 p=S/'plots'/f['figure'];a=Path(str(p)+'.png');b=Path(str(p)+'.pdf');assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True)
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==849;cw(S/'PLOT_INVENTORY113.csv',inv)
c=read(O/'CONVERGENCE112.json');old=c['corrected_report_artifacts_accepted'];assert len(old)==105
def ev(*fs):return [S.name+'/'+f for f in fs]
newclaims=[
 dict(id='MEM-BRANCH-58',stage=113,items=['L39','L40','L41','L42','L43'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Exact source-matched conditional branch replay on registered1344 actual historical histories and145920 events,36480 waves. Recovered97222 ordered board policies/values (62780 frozen raw g0/g3 infer,34442 recorded Rapfi score/WDL); root scores, edge priors, path marks and cut moments exactly match, root p max6.217e-15. No observed downstream action used for selection. Different root branches commute in their local response streams under fixed VL, TT-off and deferred expansion:72960 reverse/group permutation tests pass. Downstream ablations noVL135327/145920, effective-zeroQ111736/145920,depth1 76883/145920 path match. Independent scalar4608 events pass.',limit='Exact source/clean frozen evaluator, conditional on actual quiescent tree/ordered root input; not generic concurrent MCTS, autonomous compact closure, unseen Rapfi evaluator or physical time.',evidence=ev('THEORY.md','POLICY113.json','REPLAY113.json','SUMMARY113.json','INDEPENDENT113.json')),
 dict(id='MEM-HISTORY-59',stage=113,items=['L37','L38','L40','L43','L44','L48','L49'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Under specified source assumptions each branch state can be reconstructed from root/evaluator and ordered positive local wave multiplicity history ignoring zero visits; within-wave rank determines response. Inductive exact history-valued representation;129913 matched local-history pairs no path or mark disagreement. Count-only162501 pairs6978 path/6782 mark mismatches; exact local N,W,S2,capped-depth sum/max155287 pairs12 path differences,0 mark; same-clock17747 pairs1 path difference,0 mark. Actual g3 B128 core2 h104 action60 witness same local summary different downstream path, mark+1 both.',limit='History-valued state grows, not bounded-dimensional closure. Pair counts descriptive not independent. Same-clock counterexample concerns local path sufficiency, not mark-only or global root-state sufficiency.',evidence=ev('THEORY.md','LOCAL_STATE113.json','REPLAY113.json','SUMMARY113.json','INDEPENDENT113.json')),
 dict(id='MEM-WAVE-LAW-60',stage=113,items=['L16','L38','L39','L41','L42','L43','L44','L48','L49'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Exact conditional finite width4 joint count/mark law from deterministic local response stream R_a(k) and multinomial occupation counts; coefficient DP continuous moments and separate grid .1 projected PMF. 48 actual 9x9 states,1797 new frozen evaluator leaf-board evaluations, no new native search. First-response iid approximation TV positive35/48,max .663309664 g0 core3 h64, exact coupling bound .672727275. Count marginal exact binomial, exact vs iid mark mean -1.297434/-0.384041 and var1.714914/2.467229 in witness. Independent pair multinomial, direct2864555 multiset cases, Wolfram/Fraction control and actual observed wave matches.',limit='Exact one-wave conditional on full restored state, 9x9 only; projection PMF distinct from continuous moments. No autonomous reduced future law, stationary physical relaxation or physical quantum fluctuations.',evidence=ev('THEORY.md','WAVE113.json','WAVE113.npz','COUPLING113.json','CONTROLS113.json','SUMMARY113.json','INDEPENDENT113.json'))]
assert not {x['id'] for x in newclaims}&{x['id'] for x in c['claims']};c['claims']+=newclaims
assert sum(x['status'].startswith('OPEN') for x in c['claims'])==6 and sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==84
fmap={x['id']:[f for f in pm['figures'] if x['id'] in f['ids']] for x in sup['items']}
items=[dict(id=k,decision='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE',figures=[f['figure'] for f in ff],figure_hashes=ff,method='Exact source-matched branch replay, local multiplicity state, conditional finite wave law; original acceptance unchanged.',original_science='NOT_CERTIFIED') for k,ff in fmap.items()]
dump(S/'ITEM_RECONSTRUCTION113.json',dict(status='SCOPED_EXACT_CONDITIONAL_REPLAY',items=items,prior_report_artifacts=old,corrected_artifacts_total=105,original_scientific_certifications=0,atlas_supplement='ATLAS_SUPPLEMENT113.html',atlas_supplement_sha256=sha(S/'ATLAS_SUPPLEMENT113.html')))
c.update(status='SCOPED_CONVERGENCE',accepted_subclaims=84,new_accepted_subclaims=3,new_corrected_artifacts=0,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION113.json'),scope='Exact conditional branch replay and finite conditional wave law; original 105 corrected scoped artifacts unchanged, 16 residual, six open claims unchanged.')
dump(S/'CONVERGENCE113.json',c)
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS112.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ee=[]
for x in rows:
 k=x['id'];x['R113_evidence']='Exact branch replay and local multiplicity state; see atlas supplement.' if k in fmap else '';x['R113_scope_status']='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE' if k in fmap else ''
 if k in fmap:
  y=cat[k];ee.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(f['figure'] for f in fmap[k]),source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R113_scope_status'],scope='Exact conditional local branch and one-wave law; compact closure unresolved.'))
assert len(rows)==121 and len(ee)==11 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows);cw(S/'ORIGINAL_OUTPUT_PROGRESS113.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE113.csv',ee)
qm=cr(O/'QUALITY_MATRIX112.csv')
for x in qm:
 k=x['id'];x['R113_atlas']='ATLAS_SUPPLEMENT113.html' if k in fmap else '';x['R113_convergence_subclaims']=';'.join(z['id'] for z in newclaims if k in z['items']);x['R113_scope']='Exact local replay and conditional wave supplementary result; no acceptance change.' if k in fmap else ''
cw(S/'QUALITY_MATRIX113.csv',qm)
dump(S/'ITEM_CONVERGENCE113.json',dict(items=items,claims=newclaims,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX112.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE112.json'),artifact_reconstruction_sha256=sha(S/'ITEM_RECONSTRUCTION113.json')))
prev.update(figure_pairs=849,distinct_png_sha=849,files_paired=1698,current_pairs=4,prior_pairs=845,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY113.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE113.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS113.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX113.csv'),accepted_corrected_subclaims=84,final_scientific_certified=0,animation_scope='No new animation; original R109 portable atlas and all prior plots retained.')
prev['stages'][S.name]=4;prev['original_output_evidence'].update(current=11,R55_R113_union=121,scope='121 mapped items; 105 corrected scoped artifacts unchanged,84 scoped claims, six open claims.')
prev['R113_supplement']=dict(counts=v['counts'],html_sha256=sha(S/'ATLAS_SUPPLEMENT113.html'),original_item_acceptances_unchanged=True)
dump(S/'PROGRESS113.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT113.md').write_text('# RESTORE113 original research atlas supplement\n\n[New supplementary report](ATLAS_SUPPLEMENT113.html) · [Theory](THEORY.md) · [Results](RESULTS_KO.md)\n\nOriginal 121 mapped; 105 corrected scoped artifacts unchanged; 16 physical residual; 84 scoped claims and six open. Four substantive plot pairs; R109 immutable.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
for node in dag['nodes']:
 ks=[x['id'] for x in rows if x['owner']==node['id'] and x['id'] in fmap]
 if ks:node['restore113_followup']=dict(original_items=ks,supplement=S.name+'/ATLAS_SUPPLEMENT113.html',accepted_subclaims=[z['id'] for z in newclaims if set(z['items'])&set(ks)],acceptance_change=False,remaining='Exact marked closure and physical clocks not established.')
dag.update(revision='RESTORE113_20261129',scope='Convergence: exact local branch replay and finite conditional wave law',previous_entry=dag['entry'],entry='X-MEMORY',supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE114-FINITE-HORIZON-LOCAL-EQUIVALENCE',mainline_priorities=['R114 finite-horizon predictive equivalence of local multiplicity histories','Keep R109 original atlas and R110-R113 additive supplements; no repetition of unchanged finite bins','Six open claims,16 residual; no optimizer drift'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX113.csv',convergence_ledger='CONVERGENCE113.json')
rec=dict(status='exact_conditional_replay_three_new_claims_no_acceptance_change',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=0,cumulative_fixed_root_histories=95832,fresh_backups=0,compatibility_replays=0,compatibility_backups=0,figures=4,animations=0,retained_pairs=849,original_evidence_items=11,original_evidence_union_R55_R113=121,original_obligations=121,corrected_report_artifact_accepted=105,new_corrected_artifacts=0,accepted_corrected_subclaims=84,new_accepted_subclaims=3,final_scientific_certified=0,native_subagent='NOT_RUN',counts=v['counts'],remaining='MEM-CLOSURE-04 open; six open claims,16 physical residual. Next exact local finite-horizon response equivalence.')
for f in ['REGISTRATION.json','THEORY_REGISTERED113.md','POLICY113.json','REPLAY113.json','LOCAL_STATE113.json','WAVE113.json','COUPLING113.json','CONTROLS113.json','SUMMARY113.json','INDEPENDENT113.json','ORIGINAL_SOURCE113.json','CONVERGENCE113.json','ITEM_RECONSTRUCTION113.json','ORIGINAL_OUTPUT_REPORT113.md','ITEM_CONVERGENCE113.json','QUALITY_MATRIX113.csv','PLOT_MANIFEST113.json','PLOT_INVENTORY113.csv','ORIGINAL_OUTPUT_EVIDENCE113.csv','ORIGINAL_OUTPUT_PROGRESS113.csv','PROGRESS113.json','THEORY.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md','ATLAS_SUPPLEMENT113.html','ATLAS_SUPPLEMENT113.json','ATLAS_SUPPLEMENT_VERIFY113.json']:rec[f+'_sha256']=sha(S/f)
dag['restore113']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore113']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=v['source_hashes']);dump(S/'PROVENANCE.json',prov)
# Raw traces reside in the verified stage delta, not Git. Their exact hashes are in separate receipt maps.
files=[str(x.relative_to(S)) for x in S.rglob('*') if x.is_file() and '__pycache__' not in x.parts and 'data' not in x.relative_to(S).parts and not x.name.endswith('.part') and x.name not in ('publish113.log','backup113.log','priorverify113.log','PRIOR_SNAPSHOT_VERIFY113.json','RUN_MANIFEST113.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json')]
raw={};diag={};prior={r['path']:r['sha256'] for r in r['rows']}
assert len(prior)==1344 and prior==v['raw_receipts']
assert all(sha(B/k)==h for k,h in (prior|raw|diag).items())
manifest=dict(schema='mqft_restore113_convergence_run_v1',parent=parent,status='completed_scoped',command='bash execute113.sh (fresh scratch stage, exact historical data required)',files={f:sha(S/f) for f in sorted(files)},inputs=v['source_hashes'],prior_raw_receipts=prior,raw_receipts=raw,diagnostic_receipts=diag,software=v['software'],limits='Exact conditional branch replay and history-valued state, finite one-wave law; no compact autonomous closure or physical relaxation. Same-agent independent algorithms.',backup_policy='Dropbox only')
archive_only=[f for f in files if f.startswith(('POLICY113_','COUNTERFACTUAL113_')) and f.endswith('.json.gz')];assert len(archive_only)==5;manifest['backup_only_policy_caches']=archive_only;dump(S/'RUN_MANIFEST113.json',manifest)
dst=P/'research/restore113';assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST113.json']:
 if f=='CURRENT_RESEARCH_PLAN_before.md' or f in archive_only:continue
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS113.csv','ORIGINAL_OUTPUT_EVIDENCE113.csv','PLOT_INVENTORY113.csv','PROGRESS113.json','QUALITY_MATRIX113.csv','CONVERGENCE113.json','ITEM_RECONSTRUCTION113.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE113_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE113_RESULTS.md')
(P/'docs/RESTORE113_ATLAS.md').write_text('# RESTORE113 supplemental atlas\n\n[Original immutable R109 atlas](../research/restore109/deliverable/index.html) · [R113 supplemental results](../research/restore113/ATLAS_SUPPLEMENT113.html) · [R113 theory](RESTORE113_THEORY.md).\n')
git('add','research/restore113','docs')
assert sha(S/'THEORY_REGISTERED113.md')==r['contract_sha']==sha(dst/'THEORY_REGISTERED113.md')
git('diff','--cached','--check','--','.',':(exclude)research/restore113/logs',':(exclude)research/restore113/CORE_POLICY.md',':(exclude)research/restore113/QUANTUM_REPRESENTATION_POLICY.md',':(exclude)research/restore113/policies113.py',':(exclude)research/restore113/THEORY_REGISTERED113.md')
git('commit','-m','RESTORE113: exact local branch replay and conditional wave law')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain');print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
print('REMOTE VERIFIED',remote,flush=True)
git('bundle','create',str(S/'MQFT_RESTORE113.git.bundle'),'--all');git('bundle','verify',str(S/'MQFT_RESTORE113.git.bundle'))
git('archive','--format=zip','--output='+str(S/'MQFT_RESTORE113_SOURCE.zip'),'HEAD')
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST113.json'),source_zip_sha256=sha(S/'MQFT_RESTORE113_SOURCE.zip'),git_bundle_sha256=sha(S/'MQFT_RESTORE113.git.bundle'),progress_sha256=sha(S/'PROGRESS113.json'),fresh_paths=0,fresh_backups=0,compatibility_replays=0,figures=4,animations=0,cumulative_retained_pairs=849,original_union=121,accepted_corrected_subclaims=84,corrected_report_artifact_accepted=105,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',pub,flush=True)
