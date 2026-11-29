from base61 import *
import csv,shutil,subprocess
from PIL import Image
O=B/'mqft_restore114_20261129';A69=B/'mqft_restore69_20261126';P=B/'mqft_restore39_20261125/repo'
parent='ea7c5e79126d59828f7a4ca56beeb9cbd1faa1ff'
def cr(p):
 with p.open() as f:return list(csv.DictReader(f))
def cw(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
assert git('rev-parse','HEAD')==parent and not git('status','--porcelain') and git('ls-remote','origin','refs/heads/main').split()[0]==parent
r=read(S/'REGISTRATION.json');assert r['contract_sha']==sha(S/'THEORY_REGISTERED115.md') and r['parent_dag_sha']==sha(O/'DAG.json') and r['parent']==parent
for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(O/f)==sha(A69/f)
v=read(S/'INDEPENDENT115.json');q=read(S/'SUMMARY115.json');pm=read(S/'PLOT_MANIFEST115.json');sup=read(S/'ATLAS_SUPPLEMENT115.json');av=read(S/'ATLAS_SUPPLEMENT_VERIFY115.json')
assert v['status']==q['status']=='PASS_SCOPED' and len(pm['figures'])==4 and not pm['animations'] and len(v['raw_receipts'])==800
assert v['counts']==q['counts'] and v['counts']['new_native_paths']==v['counts']['new_native_backups']==0 and v['counts']['MC_chains']==3344 and v['counts']['MC_measurements']==3997696
assert av['status']=='PASS_LOCAL_LINKS' and len(sup['items'])==9
assert all(sha(S/k)==h for k,h in pm['sources'].items())
newids=['Q02','Q30'];acc={k:read(S/(k+'_ACCEPTANCE115.json')) for k in newids}
assert all(x['decision']=='ACCEPTED_CORRECTED_SCOPED_ARTIFACT_R115' and x['original_science']=='NOT_CERTIFIED' for x in acc.values())
prev=read(O/'PROGRESS114.json');inv=cr(O/'PLOT_INVENTORY114.csv');assert len(inv)==853 and sha(O/'PLOT_INVENTORY114.csv')==prev['inventory_sha256']
for f in pm['figures']:
 p=S/'plots'/f['figure'];a=Path(str(p)+'.png');b=Path(str(p)+'.pdf');assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True)
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==857;cw(S/'PLOT_INVENTORY115.csv',inv)
c=read(O/'CONVERGENCE114.json');old=list(c['corrected_report_artifacts_accepted']);assert len(old)==106 and not set(newids)&set(old)
accepted=old+newids;negative=c['negative_dispositions'];assert set(negative)=={'STAT-TRANSFER-04','Q-RECORD-03'}
def ev(*fs):return [S.name+'/'+f for f in fs]
newclaims=[
 dict(id='SCALE-FIXED-WAVE-65',stage=115,items=['L07','L17','L28','Q02','Q10','Q14','Q30','Q31'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Exact width4 native-conditioned adjacency/sector tilt. Triangle-free graph homomorphism moments, finite coefficient inversion and source response; 800 actual h32 fields,14400 source cases, A64/X64 exact. TV(K,H vs0,H)<=min(1,(exp(4|K|)-1)6 dmax ||p_H||inf); uniform open grid fixed K TV=24|exp K-1|/L²+o(L^-2), L256 K1 scaled TV41.04769 vs41.23876. Actual beta0 L13->21 TV .17323->.08028, beta16 high pmax and nonmonotonic. Independent ordered enumeration and exact Wolfram.',limit='Fixed-width ideal frozen marginal and bounded sources, not entire adaptive native joint L/B limit or no-go for all spatial criticality.',evidence=ev('THEORY.md','WAVE115.json','SUMMARY115.json','INDEPENDENT115.json')),
 dict(id='SCALE-GIBBS-BRIDGE-66',stage=115,items=['Q02','Q10','L17','Q31'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Explicit extensive Poissonized frozen-native occupancy r_i=1-exp(-n log2 p_i), site h_i=.5logit(r_i), independent spatial K and H. At K=H0 exact product law. Jensen E m0<=0 equality uniform, distinguishes field bias from spontaneous symmetry breaking. SW cluster heat bath detailed balance, exact 16-state transition and 4x4 enumeration; 120 actual native fields, K0 controls, L21 at Kc native-field beta0/10/3/16 m -.00271/-.66230/-.86665 chi31.3686/2.9916/1.0140. Common field independent control; Q02 corrected declared model.',limit='Declared interacting spatial model not implemented in native adaptive MCTS; Poissonized count vs fixed budget; actual open inhomogeneous graph not uniform critical limit, no calibrated native T/bath/quantum phase.',evidence=ev('THEORY.md','FIELDS115.json','MC_STATS115.json','NATIVE_FIELD115.json','Q02_ACCEPTANCE115.json','INDEPENDENT115.json')),
 dict(id='SCALE-REFERENCE-FSS-67',stage=115,items=['L07','L17','L28','Q02','Q10','Q14','Q15','Q30','Q31'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Explicit uniform periodic zero-field special case with actual finite MC. 836 total conditions3344 independent seeded chains3997696 measurements across main and common-grid/reference/native-field controls. Common K scan L12,24,48,96 excludes known Kc, all6 Binder/xiL crossings bracket [.435,.445] bootstrap .997..1. Independent size exponent fits with corrections; L64/96 heldout critical scaling beats cubic and 7-knot fixed-width competitors all4 observables. Q30 corrected scoped report. Native fields and fixed-width obstruction separately retained.',limit='Known exact reference critical point, finite MC and descriptive heldout RMSE, no native physical critical exponents, quantum gap, dynamic exponent, 3D collapse or autonomous RG. No exact IAT from saved blocks. Original SCALE-CRITICAL-03 stays open.',evidence=ev('THEORY.md','SCALING115.json','COMMON_GRID115.json','COMMON_GRID_CHECK115.json','SUMMARY115.json','Q30_ACCEPTANCE115.json','INDEPENDENT115.json'))]
assert not {x['id'] for x in newclaims}&{x['id'] for x in c['claims']};c['claims']+=newclaims
assert sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==91 and sum(x['status'].startswith('OPEN') for x in c['claims'])==4
fmap={x['id']:[f for f in pm['figures'] if x['id'] in f['ids']] for x in sup['items']}
items=[dict(id=k,decision='ACCEPTED_CORRECTED_SCOPED_ARTIFACT' if k in newids else 'SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE',figures=[f['figure'] for f in ff],figure_hashes=ff,method=acc[k]['scope'] if k in newids else 'Scoped fixed-width or declared reference diagnostic; original acceptance unchanged.',original_science='NOT_CERTIFIED') for k,ff in fmap.items()]
dump(S/'ITEM_RECONSTRUCTION115.json',dict(status='BLOCKER_DIRECTED_CONVERGENCE',items=items,prior_report_artifacts=old,new_corrected_artifacts=newids,corrected_artifacts_total=108,original_scientific_certifications=0,canonical_pages={k:k+'_CANONICAL115.html' for k in newids},acceptance_sha256={k:sha(S/(k+'_ACCEPTANCE115.json')) for k in newids},atlas_supplement='ATLAS_SUPPLEMENT115.html',atlas_supplement_sha256=sha(S/'ATLAS_SUPPLEMENT115.html')))
c.update(status='SCOPED_CONVERGENCE_BLOCKER_DIRECTED',corrected_report_artifacts_accepted=accepted,accepted_subclaims=91,new_accepted_subclaims=3,new_corrected_artifacts=2,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION115.json'),scope='108 corrected scoped reports; Q02/Q30 declared spatial control and heldout reference FSS;13 residual;4 original OPEN,2 prior negative dispositions; no final native physical certification.')
dump(S/'CONVERGENCE115.json',c)
r0=read(O/'SCIENCE_OBLIGATIONS114.json');remaining=[x for x in r0['items'] if x['id'] not in newids];assert len(remaining)==13
for x in remaining:
 x['R115_disposition']='PARTIAL_REFERENCE_ONLY_NO_NATIVE_CRITICAL_LIMIT' if x['id'] in fmap else 'UNCHANGED'
 x['R115_evidence']='Exact fixed-width diffuse limit and declared extensive Gibbs reference; independent native adaptive joint L/B limit and physical mapping still missing.' if x['id'] in fmap else ''
dump(S/'SCIENCE_OBLIGATIONS115.json',dict(status='RESIDUAL_DIRECTED',items=remaining,closed_corrected_items=newids,open_claims=[x['id'] for x in c['claims'] if x['status'].startswith('OPEN')],negative_dispositions=negative,scope='13 residual original items, 4 original OPEN and 2 prior negative dispositions; reference FSS does not certify native criticality.'))
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS114.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ee=[]
for x in rows:
 k=x['id'];x['R115_evidence']='Canonical corrected spatial-control / critical-collapse report, exact acceptance.' if k in newids else ('Scoped finite wave or reference FSS evidence; see overlay.' if k in fmap else '')
 x['R115_scope_status']='CORRECTED_REPORT_ARTIFACT_ACCEPTED' if k in newids else ('SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE' if k in fmap else '')
 if k in newids:x['remaining']=acc[k]['remaining']
 if k in fmap:
  y=cat[k];ee.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(f['figure'] for f in fmap[k]),source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R115_scope_status'],scope=acc[k]['scope'] if k in newids else 'Supplementary finite-wave and reference control.'))
assert len(rows)==121 and len(ee)==9 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows);cw(S/'ORIGINAL_OUTPUT_PROGRESS115.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE115.csv',ee)
qm=cr(O/'QUALITY_MATRIX114.csv')
for x in qm:
 k=x['id'];x['R115_atlas']=k+'_CANONICAL115.html' if k in newids else ('ATLAS_SUPPLEMENT115.html' if k in fmap else '');x['R115_convergence_subclaims']=';'.join(z['id'] for z in newclaims if k in z['items']);x['R115_scope']=acc[k]['scope'] if k in newids else ('Supplementary reference controls; native acceptance unchanged.' if k in fmap else '')
 if k in newids:
  assert x['final_acceptance']==acc[k]['original_acceptance'];x.update(claim_disposition='MODEL_SCOPED',latest_scope=acc[k]['scope'],latest_stage='115',corrected_output_state='ACCEPTED_CORRECTED_SCOPED_ARTIFACT_R115')
l31=next(x for x in qm if x['id']=='L31');assert l31['corrected_output_state']=='RECONSTRUCTED_REPORT_DATA_READY' and l31['latest_stage']=='79'
assert {x['id'] for x in qm if x['corrected_output_state'].startswith('ACCEPTED_CORRECTED')}|{'L31'}==set(accepted)
cw(S/'QUALITY_MATRIX115.csv',qm)
dump(S/'ITEM_CONVERGENCE115.json',dict(items=items,claims=newclaims,prior_negative_dispositions=negative,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX114.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE114.json'),artifact_reconstruction_sha256=sha(S/'ITEM_RECONSTRUCTION115.json')))
prev.update(figure_pairs=857,distinct_png_sha=857,files_paired=1714,current_pairs=4,prior_pairs=853,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY115.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE115.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS115.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX115.csv'),accepted_corrected_subclaims=91,corrected_report_artifact_accepted=accepted,final_scientific_certified=0,animation_scope='No new animation; immutable R109 and prior supplements retained.')
prev['stages'][S.name]=4;prev['original_output_evidence'].update(current=9,R55_R115_union=121,scope='121 mapped;108 corrected scoped;91 scoped claims;4 original OPEN,2 prior negative dispositions.')
prev['R115_supplement']=dict(counts=v['counts'],html_sha256=sha(S/'ATLAS_SUPPLEMENT115.html'),canonical={k:sha(S/(k+'_CANONICAL115.html')) for k in newids},new_corrected_artifacts=newids,remaining_original_items=13)
dump(S/'PROGRESS115.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT115.md').write_text('# RESTORE115 blocker-directed original reports\n\n[Q02 canonical](Q02_CANONICAL115.html) · [Q30 canonical](Q30_CANONICAL115.html) · [Current overlay](ATLAS_SUPPLEMENT115.html) · [Remaining obligations](SCIENCE_OBLIGATIONS115.json).\n\n108 corrected scoped (+2),91 scoped claims (+3),4 original OPEN,2 prior negative dispositions,13 residual. No final native physical certification. R109 and R114 Q36 preserved.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
for node in dag['nodes']:
 ks=[x['id'] for x in rows if x['owner']==node['id'] and x['id'] in fmap]
 if ks:node['restore115_followup']=dict(original_items=ks,supplement=S.name+'/ATLAS_SUPPLEMENT115.html',accepted_subclaims=[z['id'] for z in newclaims if set(z['items'])&set(ks)],acceptance_change=sorted(set(newids)&set(ks)),remaining='Native adaptive critical limit and physical mapping not certified; see SCIENCE_OBLIGATIONS115.json.')
dag.update(revision='RESTORE115_20261129',scope='Blocker-directed spatial coupling, exact dilute fixed-wave limit, controlled declared critical reference',previous_entry=dag['entry'],entry='REPLAN-04.C',supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE116-NATIVE-JOINT-LIMIT-OR-CALIBRATION',mainline_priorities=['R116 source-matched native joint L/B and independently varied spatial source, not further uniform reference FSS','If joint limit lacks feasible acquisition, independent action/phase or regenerative clock definition','13 residual,4 original OPEN,2 prior negative dispositions; no optimizer drift'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX115.csv',convergence_ledger='CONVERGENCE115.json',current_atlas_overlay=S.name+'/ATLAS_SUPPLEMENT115.html')
rec=dict(status='blocker_directed_two_artifacts_three_subclaims_controlled_reference',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=0,cumulative_fixed_root_histories=95864,fresh_backups=0,compatibility_replays=0,compatibility_backups=0,figures=4,animations=0,retained_pairs=857,original_evidence_items=9,original_evidence_union_R55_R115=121,original_obligations=121,corrected_report_artifact_accepted=108,new_corrected_artifacts=2,accepted_corrected_subclaims=91,new_accepted_subclaims=3,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=13,final_scientific_certified=0,native_subagent='NOT_RUN',counts=v['counts'],remaining='13 residual; native adaptive joint L/B critical limit and physical calibration still open. No new native history.')
for f in ['REGISTRATION.json','THEORY_REGISTERED115.md','WAVE115.json','FIELDS115.json','MC_RUN115.json','MC_STATS115.json','SCALING115.json','NATIVE_FIELD115.json','COMMON_GRID115.json','COMMON_GRID_CHECK115.json','SUMMARY115.json','INDEPENDENT115.json','ORIGINAL_SOURCE115.json','CONVERGENCE115.json','SCIENCE_OBLIGATIONS115.json','ITEM_RECONSTRUCTION115.json','ORIGINAL_OUTPUT_REPORT115.md','ITEM_CONVERGENCE115.json','QUALITY_MATRIX115.csv','PLOT_MANIFEST115.json','PLOT_INVENTORY115.csv','ORIGINAL_OUTPUT_EVIDENCE115.csv','ORIGINAL_OUTPUT_PROGRESS115.csv','PROGRESS115.json','THEORY.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md','ATLAS_SUPPLEMENT115.html','ATLAS_SUPPLEMENT115.json','ATLAS_SUPPLEMENT_VERIFY115.json']+[k+s for k in newids for s in ['_CANONICAL115.html','_ACCEPTANCE115.json']]:rec[f+'_sha256']=sha(S/f)
dag['restore115']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore115']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=v['source_hashes']);dump(S/'PROVENANCE.json',prov)
excluded={'PRIOR_SNAPSHOT_VERIFY115.json','RUN_MANIFEST115.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json'}
files=[str(x.relative_to(S)) for x in S.rglob('*') if x.is_file() and '__pycache__' not in x.parts and not x.name.endswith(('.part','.lock')) and x.name not in excluded and not (x.parent==S and x.suffix=='.log')]
prior={r['path']:r['sha256'] for r in read(S/'REGISTRATION.json')['rows']};assert len(prior)==800 and prior==v['raw_receipts']
assert all(sha(B/k)==h for k,h in prior.items()) and all(sha(B/k)==h for k,h in v['source_hashes'].items())
archive_only=['MC_PLAN115.json','MC_INPUT115.txt','MC_BLOCKS115.txt','COMMON_GRID_PLAN115.json','COMMON_GRID_INPUT115.txt','COMMON_GRID_BLOCKS115.txt'];assert set(archive_only)<=set(files)
manifest=dict(schema='mqft_restore115_blocker_directed_run_v1',parent=parent,status='completed_scoped',command='bash execute115.sh (fresh scratch stage, exact historical inputs required)',files={f:sha(S/f) for f in sorted(files)},inputs=v['source_hashes'],prior_raw_receipts=prior,raw_receipts={},diagnostic_receipts={},software=v['software'],archive_only_execution_files=archive_only,limits='Exact fixed-width native-conditioned tilt and explicit Poissonized spatial Gibbs extension, uniform reference FSS not native criticality; no native physical certification.',backup_policy='Dropbox only')
dump(S/'RUN_MANIFEST115.json',manifest)
dst=P/'research/restore115';assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST115.json']:
 if f=='CURRENT_RESEARCH_PLAN_before.md' or f in archive_only:continue
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS115.csv','ORIGINAL_OUTPUT_EVIDENCE115.csv','PLOT_INVENTORY115.csv','PROGRESS115.json','QUALITY_MATRIX115.csv','CONVERGENCE115.json','ITEM_RECONSTRUCTION115.json','SCIENCE_OBLIGATIONS115.json','Q02_ACCEPTANCE115.json','Q30_ACCEPTANCE115.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE115_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE115_RESULTS.md')
(P/'docs/RESTORE115_ATLAS.md').write_text('# RESTORE115 current atlas overlay\n\n[Immutable R109](../research/restore109/deliverable/index.html) · [Q36 R114](../research/restore114/Q36_CANONICAL114.html) · [R115 overlay](../research/restore115/ATLAS_SUPPLEMENT115.html) · [Q02](../research/restore115/Q02_CANONICAL115.html) · [Q30](../research/restore115/Q30_CANONICAL115.html).\n')
git('add','research/restore115','docs')
assert sha(S/'THEORY_REGISTERED115.md')==r['contract_sha']==sha(dst/'THEORY_REGISTERED115.md')
git('diff','--cached','--check','--','.',':(exclude)research/restore115/logs',':(exclude)research/restore115/CORE_POLICY.md',':(exclude)research/restore115/QUANTUM_REPRESENTATION_POLICY.md')
git('commit','-m','RESTORE115: spatial coupling dilute limit and controlled critical reference')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain');print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
print('REMOTE VERIFIED',remote,flush=True)
git('bundle','create',str(S/'MQFT_RESTORE115.git.bundle'),'--all');git('bundle','verify',str(S/'MQFT_RESTORE115.git.bundle'))
git('archive','--format=zip','--output='+str(S/'MQFT_RESTORE115_SOURCE.zip'),'HEAD')
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST115.json'),source_zip_sha256=sha(S/'MQFT_RESTORE115_SOURCE.zip'),git_bundle_sha256=sha(S/'MQFT_RESTORE115.git.bundle'),progress_sha256=sha(S/'PROGRESS115.json'),fresh_paths=0,fresh_backups=0,figures=4,animations=0,cumulative_retained_pairs=857,original_union=121,accepted_corrected_subclaims=91,corrected_report_artifact_accepted=108,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=13,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',pub,flush=True)
