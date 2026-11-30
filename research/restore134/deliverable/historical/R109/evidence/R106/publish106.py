from base61 import *
import csv,shutil,subprocess
from PIL import Image
O=B/'mqft_restore105_20261129';A69=B/'mqft_restore69_20261126';P=B/'mqft_restore39_20261125/repo';n=106
parent='b0daf959643261b703e79549e6774691c979e32b'
def cr(p):
 with p.open() as f:return list(csv.DictReader(f))
def cw(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
assert git('rev-parse','HEAD')==parent and not git('status','--porcelain') and git('ls-remote','origin','refs/heads/main').split()[0]==parent
r=read(S/'REGISTRATION.json');assert r['contract_sha']==sha(S/'THEORY_REGISTERED106.md') and r['parent_dag_sha']==sha(O/'DAG.json') and r['parent']==parent
for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(O/f)==sha(A69/f)
v=read(S/'INDEPENDENT106.json');u=read(S/'PHASE106.json');q=read(S/'SUMMARY106.json');pm=read(S/'PLOT_MANIFEST106.json');src=read(S/'ORIGINAL_SOURCE106.json')
assert v['status']==u['status']=='PASS_SCOPED' and v['counts']['prefixes']==10720 and v['counts']['frozen_grid_evals']==353760 and v['counts']['topo_cases']==21440 and v['counts']['independent_RN_prefix_checks']==3200 and u['paths']==4640 and len(pm['figures'])==8 and len(pm['animations'])==0
assert all(sha(S/k)==h for k,h in pm['sources'].items())
scopes={'L01': 'Actual R76 cpuct scan and R87 beta scan with explicit finite order and response, legal four-neighbor H0 superlevel persistence, matched density permutation control, no critical-point certification.', 'L07': 'Partial: frozen-score curvature/capacity grid maxima and root dispersion; previous R87/R99 crossover evidence retained, no identified physical critical point or scaling exponent.', 'L14': 'Actual independent L/B finite order, frozen curvature and path score bracket, signed connected radial covariance from authenticated R92, legal graph H0 and finite-budget uncertainty; no physical correlation length.', 'L17': 'Partial: actual beta scans, same-history path likelihood and explicit overlap failures; signed radial covariance and prior scaling comparison, no physical entropy production or correlation-length identification.', 'L27': 'Actual phase-observable versus programmed beta/cpuct, fixed-score reference separated, independent size/budget and existing held-size model comparisons; no physical T axis or phase boundary.', 'L28': 'Partial: R76 Ising mismatch, primary Hasenbusch reference, R87/R99 controlled heldout critical model comparisons and finite reference peaks; no new universal exponent.', 'L45': 'Actual score-scale entropy, order, frozen Fisher and centered reference free energy, continuous beta0 limit and independent finite budgets; no physical thermal calibration.'}
partial=['L07','L17','L28'];acc=[k for k in scopes if k not in partial]
fmap={k:[f for f in pm['figures'] if k in f['ids']] for k in scopes};assert all(fmap.values());sm={f['id']:f for f in src['items']}
prev=read(O/'PROGRESS105.json');inv=cr(O/'PLOT_INVENTORY105.csv');assert len(inv)==804 and sha(O/'PLOT_INVENTORY105.csv')==prev['inventory_sha256']
for f in pm['figures']:
 p=S/'plots'/f['figure'];a=Path(str(p)+'.png');b=Path(str(p)+'.pdf');assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True)
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==812;cw(S/'PLOT_INVENTORY106.csv',inv)
ans=pm['animations'];assert sorted(a['frames'] for a in ans)==[]
for an in ans:
 assert sha(S/an['path'])==an['sha256']
 with Image.open(S/an['path']) as im:
  assert im.n_frames==an['frames'];hs=[]
  for i in range(im.n_frames):im.seek(i);hs.append(hashlib.sha256(im.convert('RGB').tobytes()).hexdigest())
  assert hs==an['frame_rgb_sha256'] and len(set(hs))==im.n_frames
c=read(O/'CONVERGENCE105.json');old=c['corrected_report_artifacts_accepted'];assert len(old)==94 and not set(scopes)&set(old)
newclaims=[
 dict(id='SCALE-FROZEN-38',stage=n,items=['L01','L07','L14','L17','L27','L28','L45'],claim='For uniform-centered recorded score, W derivatives are mean, variance and third cumulant, and H derivative=-beta Var; centered reference -W/beta continuous at zero. 10720 actual prefix snapshots and353760 frozen grid evaluations; 408/410 group mean peaks interior on declared grid, history-dependent peak positions. Actual cpuct scan320 extra+160 baseline, independent budget/size panels; prior critical comparisons retained.',status='ACCEPTED_DERIVED_AND_CHECKED',evidence=[S.name+'/'+p for p in ['THEORY.md','PHASE106.json','PHASE106.npz','SUMMARY106.json','INDEPENDENT106.json']],limit='Frozen categorical reference and finite grid maxima, not adaptive derivative, physical temperature, critical point or universal exponent.'),
 dict(id='SCALE-OVERLAP-39',stage=n,items=['L14','L17','L27','L45'],claim='Conditional path score and predictable bracket, same-history beta likelihood ratio under common downstream kernels. 270 matched conditions and2160 root comparisons;3200 independent direct RN prefix checks. Severe overlap deficit and normalized/unnormalized estimates diverging from actual target; fresh L21 dense B64 target16 mean root log sample mass -423.568567 and self-normalized peak .083990 vs actual .420898.',status='ACCEPTED_DERIVED_AND_CHECKED',evidence=[S.name+'/'+p for p in ['THEORY.md','PHASE106.npz','REWEIGHT106.json','SUMMARY106.json','INDEPENDENT106.json']],limit='Finite existing histories, exact identity conditional on common downstream kernels, no certified counterfactual replay or physical entropy production.'),
 dict(id='SCALE-H0-40',stage=n,items=['L01','L14','L27'],claim='Legal four-neighbor superlevel H0 with finite positive lifetimes and essential components separate; truncated Betti area equals vertex height sum minus maximum spanning forest merge weights. 21440 actual prefix-field cases and20480 seeded legal-site permutation controls; independent threshold, essential and area checks. Nonzero-control A persistence lifetime sums lower than permutation averages in fresh dense five-size B64 aggregate.',status='ACCEPTED_DERIVED_AND_CHECKED',evidence=[S.name+'/'+p for p in ['THEORY.md','PHASE106.json','PHASE106.npz','SUMMARY106.json','INDEPENDENT106.json']],limit='Finite graph geometry and multiset-preserving descriptive controls, not continuum topology, physical criticality or simultaneous inferential test.')
 ]
assert not set(x['id'] for x in newclaims)&set(x['id'] for x in c['claims']);c['claims']+=newclaims
items=[]
for k,s in scopes.items():
 ff=fmap[k];items.append(dict(id=k,decision='PARTIAL_CORRECTED_DIAGNOSTIC' if k in partial else 'ACCEPTED_CORRECTED_SCOPED_ARTIFACT',original_source=sm[k],acceptance_contract=sm[k]['acceptance'],method=s,figures=[f['figure'] for f in ff],png_sha=ff[0]['png_sha'],pdf_sha=ff[0]['pdf_sha'],figure_hashes=ff,original_science='NOT_CERTIFIED',remaining_limit='Physical critical point, correlation length, thermal calibration and universality remain open.'))
for an in ans:next(x for x in items if x['id']==an['id'])['animations']=[an]
dump(S/'ITEM_RECONSTRUCTION106.json',dict(status='SCOPED_CONVERGENCE',items=items,prior_report_artifacts=old,corrected_artifacts_total=98,original_scientific_certifications=0))
c.update(status='SCOPED_CONVERGENCE',accepted_subclaims=64,new_accepted_subclaims=3,new_corrected_artifacts=4,corrected_report_artifacts_accepted=old+acc,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION106.json'),scope='Four corrected scoped finite phase/observable outputs, L07/L17/L28 partial; physical criticality unresolved; six open claims unchanged.')
assert sum(x['status'].startswith('OPEN') for x in c['claims'])==6 and sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==64
dump(S/'CONVERGENCE106.json',c)
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS105.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ev=[]
for x in rows:
 k=x['id'];x['R106_evidence']=scopes.get(k,'');x['R106_scope_status']=next((i['decision'] for i in items if i['id']==k),'')
 if k in scopes:
  y=cat[k];ev.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(f['figure'] for f in fmap[k])+(';'+';'.join(a['path'] for a in ans if a['id']==k) if False else ''),source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R106_scope_status'],scope=scopes[k]))
assert len(rows)==121 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows);cw(S/'ORIGINAL_OUTPUT_PROGRESS106.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE106.csv',ev)
qm=cr(O/'QUALITY_MATRIX105.csv')
for x in qm:
 k=x['id'];x['R106_convergence_subclaims']=';'.join(z['id'] for z in newclaims if k in z['items']);x['R106_open_subclaims']='SCALE-CRITICAL-03;THERMO-PHYSICAL-04;STAT-TRANSFER-04' if k in scopes else '';x['R106_scope']=scopes.get(k,'')
 if k in scopes:x['latest_stage']='106';x['latest_scope']=scopes[k];x['corrected_output_state']=next(i['decision'] for i in items if i['id']==k)+'_R106'
cw(S/'QUALITY_MATRIX106.csv',qm)
dump(S/'ITEM_CONVERGENCE106.json',dict(items=[dict(id=x['id'],accepted=x['R106_convergence_subclaims'],scope=x['R106_scope'],remaining_final_acceptance=x['final_acceptance']) for x in qm if x['R106_scope']],claims=newclaims,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX105.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE105.json'),artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION106.json')))
prev.update(figure_pairs=812,distinct_png_sha=812,files_paired=1624,current_pairs=8,prior_pairs=804,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY106.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE106.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS106.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX106.csv'),corrected_report_artifact_accepted=old+acc,accepted_corrected_subclaims=64,final_scientific_certified=0,animation_scope='R106 no new animation; original phase reports static; prior animations retained')
prev['stages'][S.name]=8;prev['original_output_evidence'].update(current=7,R55_R106_union=121,scope='121 scoped coverage; 98 corrected artifact acceptances,64 scoped claims; six open claims.')
dump(S/'PROGRESS106.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT106.md').write_text('# RESTORE106 original output crosswalk\n\n'+ '\n'.join(f"- {k}: {scopes[k]} ({'; '.join(f['figure'] for f in fmap[k])})" for k in scopes)+'\n\nFull scientific certification remains 0/121.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
owners={x['owner'] for x in rows if x['id'] in scopes};print('OWNERS',owners,flush=True)
for node in dag['nodes']:
 if node['id'] in owners:
  ks=[k for k in scopes if any(x['id']==k and x['owner']==node['id'] for x in rows)]
  node['restore106_followup']=dict(evidence='4640 raw receipts,220160 selections,10720 prefixes,353760 frozen grid points,21440 H0 cases and2160 root reweight cases',accepted_subclaims=[z['id'] for z in newclaims if set(ks)&set(z['items'])],corrected_artifacts=[k for k in acc if k in ks],partial=[k for k in partial if k in ks],remaining='Physical critical point, length, temperature and universal exponent not identified.',artifact=S.name+'/{ORIGINAL_OUTPUT_REPORT106.md,ITEM_RECONSTRUCTION106.json,CONVERGENCE106.json}')
dag.update(revision='RESTORE106_20261129',scope='Convergence: frozen response, adaptive likelihood overlap and actual graph H0',previous_entry=dag['entry'],entry=sorted(owners)[0],supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE107-LEGACY-RECORD-COMPREHENSIVE',mainline_priorities=['R107 L02/L12/L15/L19/L30 record redundancy, pointer and comprehensive reports; inspect exact remaining acceptance','Direct original reconstruction; no optimizer drift','Six open science claims, Q10 Q36 Q19/Q20 partial'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX106.csv',convergence_ledger='CONVERGENCE106.json')
rec=dict(status='four_corrected_artifacts_three_partial_three_new_scoped_claims',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=0,cumulative_fixed_root_histories=93336,fresh_backups=0,reused_native_paths=4640,raw_receipts=4640,selection_events=220160,prefixes=10720,frozen_grid_evals=353760,topo_cases=21440,shuffle_cases=20480,reweight_strata=270,root_reweight_cases=2160,independent_RN_prefix_checks=3200,figures=8,animations=0,retained_pairs=812,original_evidence_items=7,original_evidence_union_R55_R106=121,original_obligations=121,corrected_report_artifact_accepted=98,new_corrected_artifacts=4,accepted_corrected_subclaims=64,new_accepted_subclaims=3,final_scientific_certified=0,native_subagent='NOT_RUN',remaining='23 corrected artifact obligations; L07/L17/L28 partial; six open science claims; record and comprehensive legacy next.')
for f in ['REGISTRATION.json','THEORY_REGISTERED106.md','PHASE106.json','PHASE106.npz','REWEIGHT106.json','SUMMARY106.json','INDEPENDENT106.json','ORIGINAL_SOURCE106.json','CONVERGENCE106.json','ITEM_RECONSTRUCTION106.json','ORIGINAL_OUTPUT_REPORT106.md','ITEM_CONVERGENCE106.json','QUALITY_MATRIX106.csv','PLOT_MANIFEST106.json','PLOT_INVENTORY106.csv','ORIGINAL_OUTPUT_EVIDENCE106.csv','ORIGINAL_OUTPUT_PROGRESS106.csv','PROGRESS106.json','THEORY.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md']:rec[f+'_sha256']=sha(S/f)
dag['restore106']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore106']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=v['source_hashes']);dump(S/'PROVENANCE.json',prov)
files=[str(x.relative_to(S)) for x in S.rglob('*') if x.is_file() and '__pycache__' not in x.parts and not x.name.endswith('.part') and x.name not in ('publish106.log','backup106.log','RUN_MANIFEST106.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json')]
raw=v['raw_receipts'];assert len(raw)==4640
manifest=dict(schema='mqft_restore106_convergence_run_v1',parent=parent,status='completed_scoped',command='bash execute106.sh',files={f:sha(S/f) for f in sorted(files)},inputs=v['source_hashes'],prior_raw_receipts=raw,software=v['software'],limits='Same-agent independent path replay, R103/R76 arrays, connected components and maximum spanning forest; no physical critical point.',backup_policy='Dropbox only')
dump(S/'RUN_MANIFEST106.json',manifest)
dst=P/'research/restore106';assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST106.json']:
 if f=='CURRENT_RESEARCH_PLAN_before.md':continue
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS106.csv','ORIGINAL_OUTPUT_EVIDENCE106.csv','PLOT_INVENTORY106.csv','PROGRESS106.json','QUALITY_MATRIX106.csv','CONVERGENCE106.json','ITEM_RECONSTRUCTION106.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE106_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE106_RESULTS.md')
for f in ['CORE_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md']:assert sha(S/f)==sha(A69/f)==sha(dst/f)
git('add','research/restore106','docs')
# Verify byte-locked preregistration.
assert sha(S/'THEORY_REGISTERED106.md')==r['contract_sha']==sha(dst/'THEORY_REGISTERED106.md')
git('diff','--cached','--check','--','.',':(exclude)research/restore106/logs',':(exclude)research/restore106/CORE_POLICY.md',':(exclude)research/restore106/QUANTUM_REPRESENTATION_POLICY.md')
git('commit','-m','RESTORE106: frozen response and adaptive path overlap with legal graph H0')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain');print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
git('bundle','create',str(S/'MQFT_RESTORE106.git.bundle'),'--all');git('bundle','verify',str(S/'MQFT_RESTORE106.git.bundle'))
git('archive','--format=zip','--output='+str(S/'MQFT_RESTORE106_SOURCE.zip'),'HEAD')
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST106.json'),source_zip_sha256=sha(S/'MQFT_RESTORE106_SOURCE.zip'),git_bundle_sha256=sha(S/'MQFT_RESTORE106.git.bundle'),progress_sha256=sha(S/'PROGRESS106.json'),fresh_paths=0,fresh_backups=0,figures=8,animations=0,cumulative_retained_pairs=812,original_union=121,accepted_corrected_subclaims=64,corrected_report_artifact_accepted=98,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',pub,flush=True)
