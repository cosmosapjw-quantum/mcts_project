from base61 import *
import csv,shutil,subprocess
from PIL import Image
O=B/'mqft_restore115_20261129';A69=B/'mqft_restore69_20261126';P=B/'mqft_restore39_20261125/repo'
parent='dd89a7085da831d5d7d26cc053b67301487e221c'
def cr(p):
 with p.open() as f:return list(csv.DictReader(f))
def cw(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
assert git('rev-parse','HEAD')==parent and not git('status','--porcelain') and git('ls-remote','origin','refs/heads/main').split()[0]==parent
r=read(S/'REGISTRATION.json');assert r['contract_sha']==sha(S/'THEORY_REGISTERED116.md') and r['parent_dag_sha']==sha(O/'DAG.json') and r['parent']==parent
for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(O/f)==sha(A69/f)
v=read(S/'INDEPENDENT116.json');q=read(S/'SUMMARY116.json');pm=read(S/'PLOT_MANIFEST116.json');sup=read(S/'ATLAS_SUPPLEMENT116.json');av=read(S/'ATLAS_SUPPLEMENT_VERIFY116.json')
assert v['status']==q['status']=='PASS_SCOPED' and len(pm['figures'])==4 and not pm['animations'] and len(v['raw_receipts'])==800
assert v['counts']==q['counts'] and v['counts']['paths']==r['expected_paths']==800 and v['counts']['backups']==r['expected_backups']==169920 and v['counts']['independent_streams']==160
assert av['status']=='PASS_LOCAL_LINKS' and len(sup['items'])==7
assert all(sha(S/k)==h for k,h in pm['sources'].items())
prev=read(O/'PROGRESS115.json');inv=cr(O/'PLOT_INVENTORY115.csv');assert len(inv)==857 and sha(O/'PLOT_INVENTORY115.csv')==prev['inventory_sha256']
for f in pm['figures']:
 p=S/'plots'/f['figure'];a=Path(str(p)+'.png');b=Path(str(p)+'.pdf');assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True)
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==861;cw(S/'PLOT_INVENTORY116.csv',inv)
c=read(O/'CONVERGENCE115.json');accepted=list(c['corrected_report_artifacts_accepted']);assert len(accepted)==108
negative=c['negative_dispositions'];assert set(negative)=={'STAT-TRANSFER-04','Q-RECORD-03'}
def ev(*fs):return [S.name+'/'+f for f in fs]
newclaims=[
 dict(id='SCALE-BONUS-DEPLETION-68',stage=116,items=['L07','L17','L28','Q10','Q14','Q31'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Source-matched bounded marks and normalized prior, quiescent width w<=4. For fixed epsilon, deterministic high-bonus selection count <=w c sqrt(B)/epsilon, regular p<=exp(beta(2+epsilon)+|h|)/n. For B/n->rho>0 with fixed bounded beta,c,h, expected time-average pmax and contact density vanish; conditional mgf max regular counts O(log n), high counts O(sqrt B), max occupancy ->0 and H(X)/ln n ->1 in probability. Actual800 paths,4 thresholds, no overshoot violation; selected/predictable high counts .25 threshold23146/23254.1859; exact4096 artificial paths.',limit='Ideal mathematical source-law extension, not finite backend large-n certification, no exclusion of collective spatial order or log-beta joint limit. Native finite FP32 checks scoped.',evidence=ev('THEORY.md','BONUS_THEOREM_CONTRACT116.md','SUMMARY116.json','CONTROLS116.json','INDEPENDENT116.json')),
 dict(id='SCALE-JOINT-NATIVE-69',stage=116,items=['L07','L17','L28','Q10','Q14','Q15','Q31'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Actual source-matched five sizes and independent B64/B~n,800 retained histories169920 backups160 independent seed streams, new8 nested D4 geometries. Exact beta0 multinomial occupancy moments and Poisson count limit; 10 null groups no pointwise exclusion in occupancy/collision/trace/contact. Joint fixed beta entropy/log n .69467->.80594 vs log beta .50490->.54717, mean pmax .17078->.10843 vs .32071->.29071. Signed within-root covariance decomposition and DCT modes, finite size holdout descriptive smooth trend wins30/48, growth can win uniform null due finite noise. No critical exponent inference.',limit='Five nested sizes and two reps/root, beta/source paired within budget. Fixed-total zero mode no physical xi, no resolved native critical point, gap or 3D universality.',evidence=ev('THEORY.md','REGISTRATION.json','SUMMARY116.json','FINITE_SIZE116.json','CONTROLS116.json','INDEPENDENT116.json')),
 dict(id='SCALE-LOCAL-PATH-70',stage=116,items=['L07','L17','Q10','Q14','Q31'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Actual independent local logit source in native root law, exact finite path score and same-history likelihood ratio under unchanged downstream kernels. E S=0 and E S²=E predictable bracket, derivative E[OS]; two-step exact count derivative .56 vs frozen .41. 10 joint size/beta conditions,320 nonzero-source paths160 matched h0. Actual count secant positive10/10 but CI2/10, raw score no positive CI, raw IS difference zero exclusions, root SNIS one exclusion; mean root ESS1.673..1.964 with only2 reps. Conditional KL compensator and bound independently checked. Preserve negative and noisy results.',limit='Finite ±.5 intervention secant not infinitesimal derivative, single-site source not bulk susceptibility/physical FDT. Same-history downstream kernel assumption and finite independent root RNG scope, no precision from broad CIs.',evidence=ev('THEORY.md','SUMMARY116.json','FINITE_SIZE116.json','CONTROLS116.json','INDEPENDENT116.json'))]
assert not {x['id'] for x in newclaims}&{x['id'] for x in c['claims']};c['claims']+=newclaims
assert sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==94 and sum(x['status'].startswith('OPEN') for x in c['claims'])==4
fmap={x['id']:[f for f in pm['figures'] if x['id'] in f['ids']] for x in sup['items']};assert len(fmap)==7
items=[dict(id=k,decision='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE',figures=[f['figure'] for f in ff],figure_hashes=ff,method='Actual joint native size/budget and local source evidence; physical critical acceptance unresolved.',original_science='NOT_CERTIFIED') for k,ff in fmap.items()]
dump(S/'ITEM_RECONSTRUCTION116.json',dict(status='BLOCKER_DIRECTED_CONVERGENCE',items=items,prior_report_artifacts=accepted,new_corrected_artifacts=[],corrected_artifacts_total=108,original_scientific_certifications=0,atlas_supplement='ATLAS_SUPPLEMENT116.html',atlas_supplement_sha256=sha(S/'ATLAS_SUPPLEMENT116.html')))
c.update(status='SCOPED_CONVERGENCE_BLOCKER_DIRECTED',accepted_subclaims=94,new_accepted_subclaims=3,new_corrected_artifacts=0,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION116.json'),scope='108 corrected scoped reports unchanged, exact bounded fixed-beta joint limit and actual native budget/source study;13 residual,4 original OPEN,2 prior negative dispositions; no final native physical certification.')
dump(S/'CONVERGENCE116.json',c)
r0=read(O/'SCIENCE_OBLIGATIONS115.json');remaining=r0['items'];assert len(remaining)==13
for x in remaining:
 x['R116_disposition']='PARTIAL_ACTUAL_JOINT_LIMIT_CONSTRAINT_NO_CRITICAL_IDENTIFICATION' if x['id'] in fmap else 'UNCHANGED'
 x['R116_evidence']='Fixed-beta high-bonus theorem, actual joint budget and local source, constrained covariance and finite holdout; independent native transition/physical mapping still missing.' if x['id'] in fmap else ''
dump(S/'SCIENCE_OBLIGATIONS116.json',dict(status='RESIDUAL_DIRECTED',items=remaining,closed_corrected_items=[],open_claims=[x['id'] for x in c['claims'] if x['status'].startswith('OPEN')],negative_dispositions=negative,scope='13 residual,4 original OPEN,2 prior negative dispositions; fixed-beta asymptotic constraint does not certify native criticality.'))
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS115.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ee=[]
for x in rows:
 k=x['id'];x['R116_evidence']='Actual native joint limit, fixed-beta theorem and local response; see overlay.' if k in fmap else ''
 x['R116_scope_status']='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE' if k in fmap else ''
 if k in fmap:
  y=cat[k];ee.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(f['figure'] for f in fmap[k]),source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R116_scope_status'],scope='Actual source-matched native joint size/budget and bounded fixed-beta theorem.'))
assert len(rows)==121 and len(ee)==7 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows);cw(S/'ORIGINAL_OUTPUT_PROGRESS116.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE116.csv',ee)
qm=cr(O/'QUALITY_MATRIX115.csv')
for x in qm:
 k=x['id'];x['R116_atlas']='ATLAS_SUPPLEMENT116.html' if k in fmap else '';x['R116_convergence_subclaims']=';'.join(z['id'] for z in newclaims if k in z['items']);x['R116_scope']='Actual native joint size/budget and bounded fixed-beta constraint; original critical acceptance unchanged.' if k in fmap else ''
l31=next(x for x in qm if x['id']=='L31');assert l31['corrected_output_state']=='RECONSTRUCTED_REPORT_DATA_READY' and l31['latest_stage']=='79'
assert {x['id'] for x in qm if x['corrected_output_state'].startswith('ACCEPTED_CORRECTED')}|{'L31'}==set(accepted)
cw(S/'QUALITY_MATRIX116.csv',qm)
dump(S/'ITEM_CONVERGENCE116.json',dict(items=items,claims=newclaims,prior_negative_dispositions=negative,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX115.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE115.json'),artifact_reconstruction_sha256=sha(S/'ITEM_RECONSTRUCTION116.json')))
prev.update(figure_pairs=861,distinct_png_sha=861,files_paired=1722,current_pairs=4,prior_pairs=857,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY116.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE116.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS116.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX116.csv'),accepted_corrected_subclaims=94,corrected_report_artifact_accepted=accepted,final_scientific_certified=0,animation_scope='No new animation; immutable R109 and prior supplements retained.')
prev['stages'][S.name]=4;prev['original_output_evidence'].update(current=7,R55_R116_union=121,scope='121 mapped;108 corrected scoped;94 scoped claims;4 original OPEN,2 prior negative dispositions.')
prev['R116_supplement']=dict(counts=v['counts'],html_sha256=sha(S/'ATLAS_SUPPLEMENT116.html'),new_corrected_artifacts=[],remaining_original_items=13)
dump(S/'PROGRESS116.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT116.md').write_text('# RESTORE116 joint native scaling report\n\n[Current overlay](ATLAS_SUPPLEMENT116.html) · [Theory](THEORY.md) · [Remaining obligations](SCIENCE_OBLIGATIONS116.json).\n\n108 corrected scoped unchanged,94 scoped claims (+3),4 original OPEN,2 prior negative dispositions,13 residual. Actual new native joint-budget experiment and fixed-beta limit theorem, no final native physical certification. R109 and prior canonical reports preserved.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
for node in dag['nodes']:
 ks=[x['id'] for x in rows if x['owner']==node['id'] and x['id'] in fmap]
 if ks:node['restore116_followup']=dict(original_items=ks,supplement=S.name+'/ATLAS_SUPPLEMENT116.html',accepted_subclaims=[z['id'] for z in newclaims if set(z['items'])&set(ks)],acceptance_change=[],remaining='Fixed-beta asymptotic constraint and actual local response; unresolved native collective critical limit and physical mapping, see SCIENCE_OBLIGATIONS116.json.')
dag.update(revision='RESTORE116_20261129',scope='Actual native joint-size/budget, bounded fixed-beta high-bonus theorem and local logit response',previous_entry=dag['entry'],entry='X-REP',supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE117-INDEPENDENT-ACTION-PHASE-OR-CLOCK',mainline_priorities=['R117 Q43 independent action/phase calibration or L44 separately defined algorithmic clocks','Log-beta continuation only with discriminating self-consistent score-gap mechanism; no routine size scan','13 residual,4 original OPEN,2 prior negative dispositions; no optimizer drift'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX116.csv',convergence_ledger='CONVERGENCE116.json',current_atlas_overlay=S.name+'/ATLAS_SUPPLEMENT116.html')
rec=dict(status='blocker_directed_actual_joint_limit_three_subclaims_no_acceptance_change',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=800,cumulative_fixed_root_histories=96664,fresh_backups=169920,compatibility_replays=15,compatibility_backups=3080,figures=4,animations=0,retained_pairs=861,original_evidence_items=7,original_evidence_union_R55_R116=121,original_obligations=121,corrected_report_artifact_accepted=108,new_corrected_artifacts=0,accepted_corrected_subclaims=94,new_accepted_subclaims=3,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=13,final_scientific_certified=0,native_subagent='NOT_RUN',counts=v['counts'],remaining='13 residual; fixed-beta mathematical joint limit constrained, log-beta collective critical limit and physical identification still open.')
for f in ['REGISTRATION.json','THEORY_REGISTERED116.md','BONUS_THEOREM_CONTRACT116.md','SUMMARY116.json','FINITE_SIZE116.json','CONTROLS116.json','INDEPENDENT116.json','ORIGINAL_SOURCE116.json','CONVERGENCE116.json','SCIENCE_OBLIGATIONS116.json','ITEM_RECONSTRUCTION116.json','ORIGINAL_OUTPUT_REPORT116.md','ITEM_CONVERGENCE116.json','QUALITY_MATRIX116.csv','PLOT_MANIFEST116.json','PLOT_INVENTORY116.csv','ORIGINAL_OUTPUT_EVIDENCE116.csv','ORIGINAL_OUTPUT_PROGRESS116.csv','PROGRESS116.json','THEORY.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md','ATLAS_SUPPLEMENT116.html','ATLAS_SUPPLEMENT116.json','ATLAS_SUPPLEMENT_VERIFY116.json']+[f'{p}_L{L}{s}' for L in [13,15,17,19,21] for p,s in [('GEN','.json'),('AUDIT','_116.json'),('PILOT','.json'),('REGISTRATION','.json')]]:rec[f+'_sha256']=sha(S/f)
dag['restore116']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore116']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=v['source_hashes']);dump(S/'PROVENANCE.json',prov)
excluded={'PRIOR_SNAPSHOT_VERIFY116.json','RUN_MANIFEST116.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json'}
files=[str(x.relative_to(S)) for x in S.rglob('*') if x.is_file() and '__pycache__' not in x.parts and not x.name.endswith(('.part','.lock')) and x.name not in excluded and not (x.parent==S and x.suffix=='.log') and not ('data' in x.relative_to(S).parts and x.suffix=='.gz')]
raw=v['raw_receipts'];assert len(raw)==800 and all(sha(B/k)==h for k,h in raw.items()) and all(sha(B/k)==h for k,h in v['source_hashes'].items())
archive_only=[f for f in files if f.startswith('data/')];assert len(archive_only)==820
manifest=dict(schema='mqft_restore116_blocker_directed_run_v1',parent=parent,status='completed_scoped',command='bash execute116.sh (fresh scratch stage, registered plans and exact inputs required)',files={f:sha(S/f) for f in sorted(files)},inputs=v['source_hashes'],prior_raw_receipts={},raw_receipts=raw,diagnostic_receipts={},software=v['software'],archive_only_execution_files=archive_only,limits='Bounded fixed-beta joint mathematical limit, actual finite native paths and local response; no native physical critical point or gap certification.',backup_policy='Dropbox only')
dump(S/'RUN_MANIFEST116.json',manifest)
dst=P/'research/restore116';assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST116.json']:
 if f=='CURRENT_RESEARCH_PLAN_before.md' or f in archive_only:continue
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS116.csv','ORIGINAL_OUTPUT_EVIDENCE116.csv','PLOT_INVENTORY116.csv','PROGRESS116.json','QUALITY_MATRIX116.csv','CONVERGENCE116.json','ITEM_RECONSTRUCTION116.json','SCIENCE_OBLIGATIONS116.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE116_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE116_RESULTS.md')
(P/'docs/RESTORE116_ATLAS.md').write_text('# RESTORE116 current atlas overlay\n\n[Immutable R109](../research/restore109/deliverable/index.html) · [R115 canonical overlay](../research/restore115/ATLAS_SUPPLEMENT115.html) · [R116 overlay](../research/restore116/ATLAS_SUPPLEMENT116.html).\n')
git('add','research/restore116','docs')
assert sha(S/'THEORY_REGISTERED116.md')==r['contract_sha']==sha(dst/'THEORY_REGISTERED116.md')
git('diff','--cached','--check','--','.',':(exclude)research/restore116/logs',':(exclude)research/restore116/CORE_POLICY.md',':(exclude)research/restore116/QUANTUM_REPRESENTATION_POLICY.md')
git('commit','-m','RESTORE116: fixed-beta depletion theorem and actual joint native response')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain');print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
print('REMOTE VERIFIED',remote,flush=True)
git('bundle','create',str(S/'MQFT_RESTORE116.git.bundle'),'--all');git('bundle','verify',str(S/'MQFT_RESTORE116.git.bundle'))
git('archive','--format=zip','--output='+str(S/'MQFT_RESTORE116_SOURCE.zip'),'HEAD')
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST116.json'),source_zip_sha256=sha(S/'MQFT_RESTORE116_SOURCE.zip'),git_bundle_sha256=sha(S/'MQFT_RESTORE116.git.bundle'),progress_sha256=sha(S/'PROGRESS116.json'),fresh_paths=800,fresh_backups=169920,compatibility_replays=15,compatibility_backups=3080,figures=4,animations=0,cumulative_retained_pairs=861,original_union=121,accepted_corrected_subclaims=94,corrected_report_artifact_accepted=108,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=13,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',pub,flush=True)
