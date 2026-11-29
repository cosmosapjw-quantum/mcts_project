from base61 import *
import csv,shutil,subprocess
from PIL import Image
O=B/'mqft_restore113_20261129';A69=B/'mqft_restore69_20261126';P=B/'mqft_restore39_20261125/repo'
parent='81ec0d2b36095faaf910d882776260d98e799aad'
def cr(p):
 with p.open() as f:return list(csv.DictReader(f))
def cw(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
assert git('rev-parse','HEAD')==parent and not git('status','--porcelain') and git('ls-remote','origin','refs/heads/main').split()[0]==parent
r=read(S/'REGISTRATION.json');assert r['contract_sha']==sha(S/'THEORY_REGISTERED114.md') and r['parent_dag_sha']==sha(O/'DAG.json') and r['parent']==parent
for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(O/f)==sha(A69/f)
v=read(S/'INDEPENDENT114.json');q=read(S/'SUMMARY114.json');pm=read(S/'PLOT_MANIFEST114.json');ac=read(S/'ACQUISITION114.json');sup=read(S/'ATLAS_SUPPLEMENT114.json');accept=read(S/'Q36_ACCEPTANCE114.json')
assert v['status']==q['status']=='PASS_SCOPED' and len(pm['figures'])==4 and not pm['animations'] and ac['fresh_paths']==32 and ac['fresh_backups']==4096 and len(v['raw_receipts'])==832
assert read(S/'ATLAS_SUPPLEMENT_VERIFY114.json')['status']=='PASS_LOCAL_LINKS' and len(sup['items'])==9
assert accept['decision']=='ACCEPTED_CORRECTED_SCOPED_ARTIFACT_R114' and accept['original_science']=='NOT_CERTIFIED' and all(sha(S/k)==h for k,h in pm['sources'].items())
prev=read(O/'PROGRESS113.json');inv=cr(O/'PLOT_INVENTORY113.csv');assert len(inv)==849 and sha(O/'PLOT_INVENTORY113.csv')==prev['inventory_sha256']
for f in pm['figures']:
 p=S/'plots'/f['figure'];a=Path(str(p)+'.png');b=Path(str(p)+'.pdf');assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True)
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==853;cw(S/'PLOT_INVENTORY114.csv',inv)
c=read(O/'CONVERGENCE113.json');old=list(c['corrected_report_artifacts_accepted']);assert len(old)==105 and 'Q36' not in old
accepted=old+['Q36']
def ev(*fs):return [S.name+'/'+f for f in fs]
negative={
 'STAT-TRANSFER-04':dict(status='REFUTED_UNRESTRICTED_FIXED_REFERENCE_R114',scope='Unrestricted exact or arbitrarily accurate root-independent prediction disproved by valid near-full roots; J4 minimax error >=.0310058693 nat. Outside prior regular opening domain; no rejection of bounded-domain prediction or loose-tolerance approximation.',remaining='Restricted geometry-conditioned population model and independent prediction tolerances remain research questions; preserve accepted R84 bounded STAT-PRESEARCH-07.',evidence=ev('THEORY.md','TRANSFER114.json','REGISTRATION.json','ACQUISITION114.json','INDEPENDENT114.json')),
 'Q-RECORD-03':dict(status='REFUTED_CLASSICAL_OBSERVATION_IDENTIFICATION_R114',scope='Native classical trajectory observations alone cannot identify coherent record/objectivity/entanglement: causal coherent/dephased history-copy alternatives yield identical full classical law and prefixes, distinct entanglement and fixed noncommuting readout.',remaining='Independent phase-sensitive operational preparation/readout and physical identification remain open conditional research questions. No native coherence or objectivity certification.',evidence=ev('THEORY.md','RECORD114.json','SPATIAL114.json','INDEPENDENT114.json'))
}
for x in c['claims']:
 if x['id'] in negative:
  assert x['status'].startswith('OPEN')
  z=negative[x['id']];x['R114_previous_status']=x['status'];x['status']=z['status'];x['R114_negative_disposition']=z
assert sum(x['status'].startswith('OPEN') for x in c['claims'])==4
newclaims=[
 dict(id='Q-SPATIAL-FIXED-WAVE-61',stage=114,items=['Q36','Q35','Q37'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Declared site Fock coherent four-particle occupation lift has exact native frozen multinomial count diagonal; spatial cut Schmidt spectrum Bin(4,p_A), entropy <=log5 at fixed wave width. All800 actual R87 h32 fields reauthenticated, five native sizes; 14 dense four-mode cuts verify spectrum. Dephased same occupation diagonal separable. Fixed-wave lift cannot imply extensive entanglement.',limit='Declared pure coherent lift of projected occupation law, not identification of native ordered quantum dynamics or physical entanglement.',evidence=ev('THEORY.md','SPATIAL114.json','SUMMARY114.json','INDEPENDENT114.json')),
 dict(id='Q-SPATIAL-GATE-LAW-62',stage=114,items=['Q36','Q35','Q37','Q45'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Explicit Poissonized native-field site qubit state, controlled complex phase on disjoint local/distant matchings, same diagonal, exact pair spectra and crossing entropy sum. Local mean S<=boundary log2/4; uniform independent L8..48 half-strip exponents1 and2 for local/distant; 1600 actual field-phase configurations/22400 cut comparisons, L21 heldout unweighted area/volume wins10/10 each; local positive CI10, far negative CI6. Dense62 qubit cuts, pair PT/phase probe and independent free fermion reference. Original Q36 corrected scoped report fulfills unchanged declared subsystem acceptance.',limit='Controlled declared spatial state; Poissonized reference not native fixed-budget law, average pure entropies not mixed entropy, no native critical exponent or physical coherence certification.',evidence=ev('THEORY.md','SPATIAL114.json','SUMMARY114.json','Q36_ACCEPTANCE114.json','INDEPENDENT114.json')),
 dict(id='STAT-TRANSFER-BOUND-63',stage=114,items=['L16','Q32','G07'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Unrestricted fixed reference W exact/arbitrary accuracy impossible: valid 9x9 same side two vs four legal roots, source pair pinned, B128 clean wave4. W2(J,0)=J, W4<=J+4log((1+exp(-J/128))/2), any common W absolute worst error >=-2log((1+exp(-J/128))/2). At J4 .0310058693 nat. 32 actual paths4096 backups, initial uniform and RNG checked; empirical W4 g0 2.492939,g3 2.322201 vs4. R80 empirical root W descriptive.',limit='Valid-root near-full counterexample outside prior regular training geometry; not rejection of bounded transfer or prediction with unspecified loose tolerance. Negative disposition of original unrestricted statement, no arbitrary population sufficiency.',evidence=ev('THEORY.md','TRANSFER114.json','ACQUISITION114.json','INDEPENDENT114.json')),
 dict(id='Q-RECORD-NONID-64',stage=114,items=['L15','Q25','Q35','Q37','Q45'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Causal coherent history-extension and record-copy isometries vs dephased copy produce identical complete native classical history law and all prefix marginals, but pure entangled vs separable record state. 800 actual h32 frozen law two-history blocks, same diagonal, conditional negativity positive vs0, fixed probe differs; mean success-weighted negativity .02799318 and probe .05598637. Native classical histories cannot identify off-diagonal record state.',limit='Negative identification from diagonal observations, not universal no-go for genuine independent phase-sensitive measurement or physical coherent record objective. Block preparation declared, success weight explicit.',evidence=ev('THEORY.md','RECORD114.json','CONTROLS114.json','INDEPENDENT114.json'))]
assert not {x['id'] for x in newclaims}&{x['id'] for x in c['claims']};c['claims']+=newclaims
assert sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==88
fmap={x['id']:[f for f in pm['figures'] if x['id'] in f['ids']] for x in sup['items']};assert len(fmap)==9
items=[dict(id=k,decision='ACCEPTED_CORRECTED_SCOPED_ARTIFACT' if k=='Q36' else 'SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE',figures=[f['figure'] for f in ff],figure_hashes=ff,method=accept['scope'] if k=='Q36' else 'Scoped identifiability/transfer/spatial controls; no original acceptance change.',original_science='NOT_CERTIFIED') for k,ff in fmap.items()]
dump(S/'ITEM_RECONSTRUCTION114.json',dict(status='BLOCKER_DIRECTED_CONVERGENCE',items=items,prior_report_artifacts=old,new_corrected_artifacts=['Q36'],corrected_artifacts_total=106,original_scientific_certifications=0,canonical_Q36='Q36_CANONICAL114.html',Q36_acceptance_sha256=sha(S/'Q36_ACCEPTANCE114.json'),atlas_supplement='ATLAS_SUPPLEMENT114.html',atlas_supplement_sha256=sha(S/'ATLAS_SUPPLEMENT114.html')))
c.update(status='SCOPED_CONVERGENCE_BLOCKER_DIRECTED',corrected_report_artifacts_accepted=accepted,accepted_subclaims=88,new_accepted_subclaims=4,new_corrected_artifacts=1,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION114.json'),negative_dispositions=negative,scope='106 corrected scoped reports; Q36 explicit spatial family accepted; four original open claims, two exact negative dispositions,15 residual; no final native physical certification.')
dump(S/'CONVERGENCE114.json',c)
r0=read(S/'BLOCKER_AUDIT114.json');remaining=[x for x in r0['items'] if x['id']!='Q36'];assert len(remaining)==15
for x in remaining:
 x['R114_disposition']='UNCHANGED'
 x['R114_conditional_questions']=[negative[k]['remaining'] for k in x['open_claims'] if k in negative]
 x['open_claims_current']=[k for k in x['open_claims'] if k not in negative]
dump(S/'SCIENCE_OBLIGATIONS114.json',dict(status='RESIDUAL_DIRECTED',items=remaining,closed_corrected_items=['Q36'],open_claims=[x['id'] for x in c['claims'] if x['status'].startswith('OPEN')],negative_dispositions=negative,scope='15 residual original items; 4 originally worded claims still OPEN, 2 negative dispositions with new conditional questions, no positive native physical certification.'))
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS113.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ee=[]
for x in rows:
 k=x['id'];x['R114_evidence']='Canonical Q36 spatial entanglement report and exact acceptance.' if k=='Q36' else ('Scoped obstruction and same-diagonal evidence; see current atlas overlay.' if k in fmap else '')
 x['R114_scope_status']='CORRECTED_REPORT_ARTIFACT_ACCEPTED' if k=='Q36' else ('SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE' if k in fmap else '')
 if k=='Q36':x['remaining']=accept['remaining']
 if k in fmap:
  y=cat[k];ee.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(f['figure'] for f in fmap[k]),source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R114_scope_status'],scope=accept['scope'] if k=='Q36' else 'Scoped supplemental identification/transfer evidence.'))
assert len(rows)==121 and len(ee)==9 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows);cw(S/'ORIGINAL_OUTPUT_PROGRESS114.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE114.csv',ee)
qm=cr(O/'QUALITY_MATRIX113.csv')
for x in qm:
 k=x['id'];x['R114_atlas']='Q36_CANONICAL114.html' if k=='Q36' else ('ATLAS_SUPPLEMENT114.html' if k in fmap else '');x['R114_convergence_subclaims']=';'.join(z['id'] for z in newclaims if k in z['items']);x['R114_scope']=accept['scope'] if k=='Q36' else ('Supplementary exact obstruction; no acceptance change.' if k in fmap else '')
 if k=='Q36':
  assert x['final_acceptance']==accept['original_acceptance'];x.update(claim_disposition='MODEL_SCOPED',latest_scope=accept['scope'],latest_stage='114',corrected_output_state='ACCEPTED_CORRECTED_SCOPED_ARTIFACT_R114')
# L31 was already accepted by R79's special report receipt; retain its historical state string.
l31=next(x for x in qm if x['id']=='L31');assert l31['corrected_output_state']=='RECONSTRUCTED_REPORT_DATA_READY' and l31['latest_stage']=='79'
assert {x['id'] for x in qm if x['corrected_output_state'].startswith('ACCEPTED_CORRECTED')}|{'L31'}==set(accepted)
cw(S/'QUALITY_MATRIX114.csv',qm)
dump(S/'ITEM_CONVERGENCE114.json',dict(items=items,claims=newclaims,negative_dispositions=negative,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX113.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE113.json'),artifact_reconstruction_sha256=sha(S/'ITEM_RECONSTRUCTION114.json')))
prev.update(figure_pairs=853,distinct_png_sha=853,files_paired=1706,current_pairs=4,prior_pairs=849,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY114.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE114.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS114.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX114.csv'),accepted_corrected_subclaims=88,corrected_report_artifact_accepted=accepted,final_scientific_certified=0,animation_scope='No new animation; immutable R109 atlas and all prior plots retained.')
prev['stages'][S.name]=4;prev['original_output_evidence'].update(current=9,R55_R114_union=121,scope='121 mapped;106 corrected scoped;88 scoped claims; four original OPEN claims and2 negative dispositions.')
prev['R114_supplement']=dict(counts=v['counts'],html_sha256=sha(S/'ATLAS_SUPPLEMENT114.html'),canonical_Q36_sha256=sha(S/'Q36_CANONICAL114.html'),new_corrected_artifacts=['Q36'],negative_dispositions=list(negative),remaining_original_items=15)
dump(S/'PROGRESS114.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT114.md').write_text('# RESTORE114 blocker-directed original report\n\n[Canonical Q36 replacement](Q36_CANONICAL114.html) · [Current atlas overlay](ATLAS_SUPPLEMENT114.html) · [Exact acceptance](Q36_ACCEPTANCE114.json) · [Remaining obligations](SCIENCE_OBLIGATIONS114.json).\n\n106 corrected scoped artifacts (+1), 88 scoped claims (+4), 4 original OPEN claims, 2 negative dispositions, 15 residual. Final native physical certification0. R109 immutable.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
for node in dag['nodes']:
 ks=[x['id'] for x in rows if x['owner']==node['id'] and x['id'] in fmap]
 if ks:node['restore114_followup']=dict(original_items=ks,supplement=S.name+'/ATLAS_SUPPLEMENT114.html',accepted_subclaims=[z['id'] for z in newclaims if set(z['items'])&set(ks)],acceptance_change='Q36' in ks,negative_dispositions=[k for k in negative if set(next(z['items'] for z in c['claims'] if z['id']==k))&set(ks)],remaining='Original physical identification not certified; see SCIENCE_OBLIGATIONS114.json.')
dag.update(revision='RESTORE114_20261129',scope='Blocker-directed convergence: explicit spatial entanglement and negative identification/generalization',previous_entry=dag['entry'],entry='X-REP',supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE115-RESIDUAL-CRITICAL-CONTROL',mainline_priorities=['R115 residual critical9: explicit microscopic family and independent conjugate control/limit, or independent phase/action calibration if justified','Park routine local memory quotient until it directly supplies remaining original acceptance','Four original OPEN claims, two negative dispositions with conditional research questions,15 residual; no optimizer drift'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX114.csv',convergence_ledger='CONVERGENCE114.json',current_atlas_overlay=S.name+'/ATLAS_SUPPLEMENT114.html')
rec=dict(status='blocker_directed_one_artifact_four_subclaims_two_negative_dispositions',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=32,cumulative_fixed_root_histories=95864,fresh_backups=4096,compatibility_replays=0,compatibility_backups=0,figures=4,animations=0,retained_pairs=853,original_evidence_items=9,original_evidence_union_R55_R114=121,original_obligations=121,corrected_report_artifact_accepted=106,new_corrected_artifacts=1,accepted_corrected_subclaims=88,new_accepted_subclaims=4,negative_dispositions=list(negative),open_claims=4,residual_original_items=15,final_scientific_certified=0,native_subagent='NOT_RUN',counts=v['counts'],remaining='15 residual; 4 original open claims, two negatively resolved exact statements with separate conditional research questions. Next residual critical-control route.')
for f in ['REGISTRATION.json','THEORY_REGISTERED114.md','BLOCKER_AUDIT114.json','SPATIAL114.json','TRANSFER114.json','RECORD114.json','CONTROLS114.json','SUMMARY114.json','INDEPENDENT114.json','ORIGINAL_SOURCE114.json','CONVERGENCE114.json','SCIENCE_OBLIGATIONS114.json','ITEM_RECONSTRUCTION114.json','ORIGINAL_OUTPUT_REPORT114.md','ITEM_CONVERGENCE114.json','QUALITY_MATRIX114.csv','PLOT_MANIFEST114.json','PLOT_INVENTORY114.csv','ORIGINAL_OUTPUT_EVIDENCE114.csv','ORIGINAL_OUTPUT_PROGRESS114.csv','PROGRESS114.json','THEORY.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md','ATLAS_SUPPLEMENT114.html','ATLAS_SUPPLEMENT114.json','ATLAS_SUPPLEMENT_VERIFY114.json','Q36_CANONICAL114.html','Q36_ACCEPTANCE114.json']:rec[f+'_sha256']=sha(S/f)
dag['restore114']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore114']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=v['source_hashes']);dump(S/'PROVENANCE.json',prov)
files=[str(x.relative_to(S)) for x in S.rglob('*') if x.is_file() and '__pycache__' not in x.parts and 'data' not in x.relative_to(S).parts and not x.name.endswith('.part') and not (x.name.startswith('publish114') and x.name.endswith('.log')) and x.name not in ('publish114.log','backup114.log','priorverify114.log','PRIOR_SNAPSHOT_VERIFY114.json','RUN_MANIFEST114.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json')]
raw={r['path']:r['sha256'] for r in ac['raw_receipts']};prior={r['path']:r['sha256'] for r in read(S/'REGISTRATION.json')['rows']}
assert len(prior)==800 and len(raw)==32 and prior|raw==v['raw_receipts']
assert all(sha(B/k)==h for k,h in (prior|raw).items()) and all(sha(B/k)==h for k,h in v['source_hashes'].items())
manifest=dict(schema='mqft_restore114_blocker_directed_run_v1',parent=parent,status='completed_scoped',command='bash execute114.sh (fresh scratch stage, exact historical data required)',files={f:sha(S/f) for f in sorted(files)},inputs=v['source_hashes'],prior_raw_receipts=prior,raw_receipts=raw,diagnostic_receipts={},software=v['software'],limits='Declared spatial Q36 report; two scoped negative identification/generalization dispositions; no native physical coherence, bath or critical certification.',backup_policy='Dropbox only')
dump(S/'RUN_MANIFEST114.json',manifest)
dst=P/'research/restore114';assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST114.json']:
 if f=='CURRENT_RESEARCH_PLAN_before.md':continue
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS114.csv','ORIGINAL_OUTPUT_EVIDENCE114.csv','PLOT_INVENTORY114.csv','PROGRESS114.json','QUALITY_MATRIX114.csv','CONVERGENCE114.json','ITEM_RECONSTRUCTION114.json','SCIENCE_OBLIGATIONS114.json','Q36_ACCEPTANCE114.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE114_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE114_RESULTS.md')
(P/'docs/RESTORE114_ATLAS.md').write_text('# RESTORE114 current atlas overlay\n\n[Immutable R109](../research/restore109/deliverable/index.html) · [R114 current overlay](../research/restore114/ATLAS_SUPPLEMENT114.html) · [Canonical Q36 replacement](../research/restore114/Q36_CANONICAL114.html).\n')
git('add','research/restore114','docs')
assert sha(S/'THEORY_REGISTERED114.md')==r['contract_sha']==sha(dst/'THEORY_REGISTERED114.md')
git('diff','--cached','--check','--','.',':(exclude)research/restore114/logs',':(exclude)research/restore114/CORE_POLICY.md',':(exclude)research/restore114/QUANTUM_REPRESENTATION_POLICY.md')
git('commit','-m','RESTORE114: resolve spatial entropy report and reject unrestricted identification claims')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain');print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
print('REMOTE VERIFIED',remote,flush=True)
git('bundle','create',str(S/'MQFT_RESTORE114.git.bundle'),'--all');git('bundle','verify',str(S/'MQFT_RESTORE114.git.bundle'))
git('archive','--format=zip','--output='+str(S/'MQFT_RESTORE114_SOURCE.zip'),'HEAD')
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST114.json'),source_zip_sha256=sha(S/'MQFT_RESTORE114_SOURCE.zip'),git_bundle_sha256=sha(S/'MQFT_RESTORE114.git.bundle'),progress_sha256=sha(S/'PROGRESS114.json'),fresh_paths=32,fresh_backups=4096,figures=4,animations=0,cumulative_retained_pairs=853,original_union=121,accepted_corrected_subclaims=88,corrected_report_artifact_accepted=106,negative_dispositions=list(negative),open_claims=4,residual_original_items=15,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',pub,flush=True)
