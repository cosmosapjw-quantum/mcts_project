from base61 import *
import csv,shutil,subprocess
from PIL import Image
O=B/'mqft_restore116_20261129';A69=B/'mqft_restore69_20261126';P=B/'mqft_restore39_20261125/repo'
parent='c22993c690a64ea1d6da561d4d0f1f2cc94ad0d9'
def cr(p):
 with p.open() as f:return list(csv.DictReader(f))
def cw(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
assert git('rev-parse','HEAD')==parent and not git('status','--porcelain') and git('ls-remote','origin','refs/heads/main').split()[0]==parent
r=read(S/'REGISTRATION.json');assert r['contract_sha']==sha(S/'THEORY_REGISTERED117.md') and r['parent_dag_sha']==sha(O/'DAG.json') and r['parent']==parent
for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(O/f)==sha(A69/f)
v=read(S/'INDEPENDENT117.json');q=read(S/'SUMMARY117.json');pm=read(S/'PLOT_MANIFEST117.json');sup=read(S/'ATLAS_SUPPLEMENT117.json');av=read(S/'ATLAS_SUPPLEMENT_VERIFY117.json')
assert v['status']==q['status']=='PASS_SCOPED' and len(pm['figures'])==4 and not pm['animations'] and len(v['raw_receipts'])==176
assert v['counts']==q['counts'] and v['counts']['phase_historical_paths']==144 and v['counts']['clock_historical_paths']==32 and v['counts']['clock_ticks']==4718592 and v['counts']['native_new_paths']==0
assert av['status']=='PASS_LOCAL_LINKS' and len(sup['items'])==9
assert all(sha(S/k)==h for k,h in pm['sources'].items())
prev=read(O/'PROGRESS116.json');inv=cr(O/'PLOT_INVENTORY116.csv');assert len(inv)==861 and sha(O/'PLOT_INVENTORY116.csv')==prev['inventory_sha256']
for f in pm['figures']:
 p=S/'plots'/f['figure'];a=Path(str(p)+'.png');b=Path(str(p)+'.pdf');assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True)
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==865;cw(S/'PLOT_INVENTORY117.csv',inv)
c=read(O/'CONVERGENCE116.json');old=list(c['corrected_report_artifacts_accepted']);assert len(old)==108 and 'L44' not in old
accepted=old+['L44'];acc=read(S/'L44_ACCEPTANCE117.json');assert acc['decision']=='ACCEPTED_CORRECTED_SCOPED_ARTIFACT_R117' and acc['original_science']=='NOT_CERTIFIED'
negative=c['negative_dispositions'];assert set(negative)=={'STAT-TRANSFER-04','Q-RECORD-03'}
def ev(*fs):return [S.name+'/'+f for f in fs]
newclaims=[
 dict(id='Q-PATH-AMPLITUDE-71',stage=117,items=['Q43','Q35','Q45'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='144 actual R81 first active wave traces,576 actual conditional outcomes and11664 coarse paths. Coherent Kraus history Gram with prep flag and purification, exact diagonal path measure and actual posterior. Independently simulated Ramsey ratio kappa1.373806 +/- .007028, 98304 calibration shots; 1769472 simulated heldout shots432 readouts, calibrated NLL beats dephased/no-phase/post-phase real all432. Same-axis pre-phase record real; post-phase Im norm max.665246, postreal TV .196823. Exact action scale gauge and Fisher null.',limit='Declared coherent frozen-history instrument and software calibration only, not native full adaptive quantum path, physical hbar or independent hardware readout. Q43 remains partial.',evidence=ev('THEORY.md','PHASE117.json','RECORD117.npz','PHASE_CONTROLS117.json','CALIBRATION117.json','INDEPENDENT117.json')),
 dict(id='Q-AUXILIARY-LAPLACE-72',stage=117,items=['Q43','Q32'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Explicit auxiliary Euclidean potential V(x)=x^2/2-W(x)/32, W actual coarse action logMGF, curvature>=1/2. Normalized Gaussian measure integral, exact finite quadrature and controlled saddle plus log-curvature correction. 144 contexts x6 inverse action settings, one-loop improves saddle error all864; at64 mean error1.97149e-7 vs9.11755e-5; independent quadrature36 controls.',limit='Auxiliary scalar integral, not native physical effective action, continuum, Wick rotation or quantum one-loop. Q43 acceptance unchanged.',evidence=ev('THEORY.md','PHASE117.json','SUMMARY117.json','INDEPENDENT117.json')),
 dict(id='MEM-REGENERATIVE-CLOCK-73',stage=117,items=['L44','L37','L39','L40','L43'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Executed declared regenerative replay of32 actual R116 native B412 paths with independently controlled environment switch q and system reset r, finite6656-state stationary kernel, exact eigenfunctions and spectrum with eigenvalues1-2q,1-r,product; finite spectral recurrence and tail bound. 9 q/r conditions36 streams4718592 controller ticks; lag1 coverage25/27, event rates17/18. Actual prefix source/occupancy/mark ACF and distinct disjoint-library times. Exact16-state degeneracy .8 alg4 geom3. L44 corrected scoped algorithmic report meets unchanged algorithmic-clock criterion.',limit='Replay controller time, not intrinsic native physical relaxation or autonomous closure. No new native history, no implication that arbitrary separation implies Markov closure.',evidence=ev('THEORY.md','CLOCK117.json','CLOCK_LIBRARY117.npz','CONTROLS117.json','L44_ACCEPTANCE117.json','INDEPENDENT117.json'))]
assert not {x['id'] for x in newclaims}&{x['id'] for x in c['claims']};c['claims']+=newclaims
assert sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==97 and sum(x['status'].startswith('OPEN') for x in c['claims'])==4
fmap={x['id']:[f for f in pm['figures'] if x['id'] in f['ids']] for x in sup['items']};assert len(fmap)==9
items=[dict(id=k,decision='ACCEPTED_CORRECTED_SCOPED_ARTIFACT' if k=='L44' else 'SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE',figures=[f['figure'] for f in ff],figure_hashes=ff,method=acc['scope'] if k=='L44' else 'Actual finite instrument or regenerative evidence; original acceptance unchanged.',original_science='NOT_CERTIFIED') for k,ff in fmap.items()]
dump(S/'ITEM_RECONSTRUCTION117.json',dict(status='BLOCKER_DIRECTED_CONVERGENCE',items=items,prior_report_artifacts=old,new_corrected_artifacts=['L44'],corrected_artifacts_total=109,canonical_L44='L44_CANONICAL117.html',acceptance_sha=sha(S/'L44_ACCEPTANCE117.json'),original_scientific_certifications=0,atlas_supplement='ATLAS_SUPPLEMENT117.html',atlas_supplement_sha256=sha(S/'ATLAS_SUPPLEMENT117.html')))
c.update(status='SCOPED_CONVERGENCE_BLOCKER_DIRECTED',corrected_report_artifacts_accepted=accepted,accepted_subclaims=97,new_accepted_subclaims=3,new_corrected_artifacts=1,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION117.json'),scope='109 corrected scoped reports, L44 regenerative algorithmic clocks accepted; Q43 physical action scale unresolved;12 residual,4 original OPEN,2 prior negative dispositions; no final native physical certification.')
dump(S/'CONVERGENCE117.json',c)
r0=read(O/'SCIENCE_OBLIGATIONS116.json');remaining=[x for x in r0['items'] if x['id']!='L44'];assert len(remaining)==12
for x in remaining:
 x['R117_disposition']='PARTIAL_SOFTWARE_ACTION_RATIO_PHYSICAL_SCALE_UNIDENTIFIED' if x['id']=='Q43' else ('PARTIAL_REGENERATIVE_REFERENCE_NO_AUTONOMOUS_FLOW' if x['id']=='L37' else 'UNCHANGED')
 x['R117_evidence']='Finite actual-instrument coherent amplitude and software ratio; independent physical action unit missing.' if x['id']=='Q43' else ('Exact declared regenerative kernel; no autonomous effective flow.' if x['id']=='L37' else '')
dump(S/'SCIENCE_OBLIGATIONS117.json',dict(status='RESIDUAL_DIRECTED',items=remaining,closed_corrected_items=['L44'],open_claims=[x['id'] for x in c['claims'] if x['status'].startswith('OPEN')],negative_dispositions=negative,scope='12 residual,4 original OPEN,2 prior negative dispositions; L44 algorithmic scoped, Q43 physical scale unidentified.'))
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS116.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ee=[]
for x in rows:
 k=x['id'];x['R117_evidence']='Canonical L44 algorithmic relaxation report.' if k=='L44' else ('Scoped finite instrument or regenerative evidence; see overlay.' if k in fmap else '')
 x['R117_scope_status']='CORRECTED_REPORT_ARTIFACT_ACCEPTED' if k=='L44' else ('SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE' if k in fmap else '')
 if k=='L44':x['remaining']=acc['remaining']
 if k in fmap:
  y=cat[k];ee.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(f['figure'] for f in fmap[k]),source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R117_scope_status'],scope=acc['scope'] if k=='L44' else 'Scoped finite instrument or regenerative evidence.'))
assert len(rows)==121 and len(ee)==9 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows);cw(S/'ORIGINAL_OUTPUT_PROGRESS117.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE117.csv',ee)
qm=cr(O/'QUALITY_MATRIX116.csv')
for x in qm:
 k=x['id'];x['R117_atlas']='L44_CANONICAL117.html' if k=='L44' else ('ATLAS_SUPPLEMENT117.html' if k in fmap else '');x['R117_convergence_subclaims']=';'.join(z['id'] for z in newclaims if k in z['items']);x['R117_scope']=acc['scope'] if k=='L44' else ('Scoped finite instrument or regenerative evidence; original acceptance unchanged.' if k in fmap else '')
 if k=='L44':
  assert x['final_acceptance']==acc['original_acceptance'];x.update(claim_disposition='MODEL_SCOPED',latest_scope=acc['scope'],latest_stage='117',corrected_output_state='ACCEPTED_CORRECTED_SCOPED_ARTIFACT_R117')
l31=next(x for x in qm if x['id']=='L31');assert l31['corrected_output_state']=='RECONSTRUCTED_REPORT_DATA_READY' and l31['latest_stage']=='79'
assert {x['id'] for x in qm if x['corrected_output_state'].startswith('ACCEPTED_CORRECTED')}|{'L31'}==set(accepted)
cw(S/'QUALITY_MATRIX117.csv',qm)
dump(S/'ITEM_CONVERGENCE117.json',dict(items=items,claims=newclaims,prior_negative_dispositions=negative,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX116.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE116.json'),artifact_reconstruction_sha256=sha(S/'ITEM_RECONSTRUCTION117.json')))
prev.update(figure_pairs=865,distinct_png_sha=865,files_paired=1730,current_pairs=4,prior_pairs=861,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY117.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE117.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS117.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX117.csv'),accepted_corrected_subclaims=97,corrected_report_artifact_accepted=accepted,final_scientific_certified=0,animation_scope='No new animation; immutable R109 and prior supplements retained.')
prev['stages'][S.name]=4;prev['original_output_evidence'].update(current=9,R55_R117_union=121,scope='121 mapped;109 corrected scoped;97 scoped claims;4 original OPEN,2 prior negative dispositions.')
prev['R117_supplement']=dict(counts=v['counts'],html_sha256=sha(S/'ATLAS_SUPPLEMENT117.html'),new_corrected_artifacts=['L44'],remaining_original_items=12)
dump(S/'PROGRESS117.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT117.md').write_text('# RESTORE117 finite path amplitude and regenerative clocks\n\n[Current overlay](ATLAS_SUPPLEMENT117.html) · [Theory](THEORY.md) · [Remaining obligations](SCIENCE_OBLIGATIONS117.json).\n\n109 corrected scoped (+L44),97 scoped claims (+3),4 original OPEN,2 prior negative dispositions,12 residual. Q43 partial; no final native physical certification. R109 and prior canonical reports preserved.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
for node in dag['nodes']:
 ks=[x['id'] for x in rows if x['owner']==node['id'] and x['id'] in fmap]
 if ks:node['restore117_followup']=dict(original_items=ks,supplement=S.name+'/ATLAS_SUPPLEMENT117.html',accepted_subclaims=[z['id'] for z in newclaims if set(z['items'])&set(ks)],acceptance_change=['L44'] if 'L44' in ks else [],remaining='Finite instrument and regenerative clock evidence; physical action and intrinsic closure unresolved, see SCIENCE_OBLIGATIONS117.json.')
dag.update(revision='RESTORE117_20261129',scope='Finite coherent record/action model and independently controlled regenerative clocks',previous_entry=dag['entry'],entry='X-REP',supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE118-AUTONOMOUS-FLOW-OR-THERMAL-PROTOCOL',mainline_priorities=['R118 L37 actual autonomous effective flow or independent thermodynamic protocol','Q43 physical action unit unresolved; L44 scoped replay report only','12 residual,4 original OPEN,2 prior negative dispositions; no optimizer drift'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX117.csv',convergence_ledger='CONVERGENCE117.json',current_atlas_overlay=S.name+'/ATLAS_SUPPLEMENT117.html')
rec=dict(status='blocker_directed_phase_and_regenerative_clock_one_artifact',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=0,cumulative_fixed_root_histories=96664,fresh_backups=0,compatibility_replays=0,compatibility_backups=0,figures=4,animations=0,retained_pairs=865,original_evidence_items=9,original_evidence_union_R55_R117=121,original_obligations=121,corrected_report_artifact_accepted=109,new_corrected_artifacts=1,accepted_corrected_subclaims=97,new_accepted_subclaims=3,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=12,final_scientific_certified=0,native_subagent='NOT_RUN',counts=v['counts'],remaining='12 residual; L44 scoped algorithmic clocks resolved, Q43 physical scale and intrinsic native closure still open.')
for f in ['REGISTRATION.json','THEORY_REGISTERED117.md','PHASE117.json','RECORD117.npz','PHASE_CONTROLS117.json','CALIBRATION117.json','RAMSEY_SHOTS117.json','CLOCK117.json','CLOCK_LIBRARY117.npz','SUMMARY117.json','CONTROLS117.json','INDEPENDENT117.json','ORIGINAL_SOURCE117.json','CONVERGENCE117.json','SCIENCE_OBLIGATIONS117.json','ITEM_RECONSTRUCTION117.json','ORIGINAL_OUTPUT_REPORT117.md','ITEM_CONVERGENCE117.json','QUALITY_MATRIX117.csv','PLOT_MANIFEST117.json','PLOT_INVENTORY117.csv','ORIGINAL_OUTPUT_EVIDENCE117.csv','ORIGINAL_OUTPUT_PROGRESS117.csv','PROGRESS117.json','THEORY.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md','ATLAS_SUPPLEMENT117.html','ATLAS_SUPPLEMENT117.json','ATLAS_SUPPLEMENT_VERIFY117.json','L44_CANONICAL117.html','L44_ACCEPTANCE117.json']:rec[f+'_sha256']=sha(S/f)
dag['restore117']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore117']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=v['source_hashes']);dump(S/'PROVENANCE.json',prov)
excluded={'PRIOR_SNAPSHOT_VERIFY117.json','RUN_MANIFEST117.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json'}
files=[str(x.relative_to(S)) for x in S.rglob('*') if x.is_file() and '__pycache__' not in x.parts and not x.name.endswith(('.part','.lock')) and x.name not in excluded and not (x.parent==S and x.suffix=='.log') and not ('data' in x.relative_to(S).parts and x.suffix=='.gz')]
raw=v['raw_receipts'];assert len(raw)==176 and all(sha(B/k)==h for k,h in raw.items()) and all(sha(B/k)==h for k,h in v['source_hashes'].items())
archive_only=[]
manifest=dict(schema='mqft_restore117_blocker_directed_run_v1',parent=parent,status='completed_scoped',command='bash execute117.sh (fresh scratch stage, registered plans and exact inputs required)',files={f:sha(S/f) for f in sorted(files)},inputs=v['source_hashes'],prior_raw_receipts=raw,raw_receipts={},diagnostic_receipts={},software=v['software'],archive_only_execution_files=archive_only,limits='Declared finite coherent record and software calibration; executed regenerative replay with separate algorithmic clocks, no physical native certification.',backup_policy='Dropbox only')
dump(S/'RUN_MANIFEST117.json',manifest)
dst=P/'research/restore117';assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST117.json']:
 if f=='CURRENT_RESEARCH_PLAN_before.md' or f in archive_only:continue
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS117.csv','ORIGINAL_OUTPUT_EVIDENCE117.csv','PLOT_INVENTORY117.csv','PROGRESS117.json','QUALITY_MATRIX117.csv','CONVERGENCE117.json','ITEM_RECONSTRUCTION117.json','SCIENCE_OBLIGATIONS117.json','L44_ACCEPTANCE117.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE117_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE117_RESULTS.md')
(P/'docs/RESTORE117_ATLAS.md').write_text('# RESTORE117 current atlas overlay\n\n[Immutable R109](../research/restore109/deliverable/index.html) · [R116 canonical overlay](../research/restore116/ATLAS_SUPPLEMENT116.html) · [R117 overlay](../research/restore117/ATLAS_SUPPLEMENT117.html).\n')
git('add','research/restore117','docs')
assert sha(S/'THEORY_REGISTERED117.md')==r['contract_sha']==sha(dst/'THEORY_REGISTERED117.md')
git('diff','--cached','--check','--','.',':(exclude)research/restore117/logs',':(exclude)research/restore117/CORE_POLICY.md',':(exclude)research/restore117/QUANTUM_REPRESENTATION_POLICY.md')
git('commit','-m','RESTORE117: coherent path amplitude and independent regenerative clocks')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain');print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
print('REMOTE VERIFIED',remote,flush=True)
git('bundle','create',str(S/'MQFT_RESTORE117.git.bundle'),'--all');git('bundle','verify',str(S/'MQFT_RESTORE117.git.bundle'))
git('archive','--format=zip','--output='+str(S/'MQFT_RESTORE117_SOURCE.zip'),'HEAD')
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST117.json'),source_zip_sha256=sha(S/'MQFT_RESTORE117_SOURCE.zip'),git_bundle_sha256=sha(S/'MQFT_RESTORE117.git.bundle'),progress_sha256=sha(S/'PROGRESS117.json'),fresh_paths=0,fresh_backups=0,compatibility_replays=0,compatibility_backups=0,figures=4,animations=0,cumulative_retained_pairs=865,original_union=121,accepted_corrected_subclaims=97,corrected_report_artifact_accepted=109,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=12,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',pub,flush=True)
