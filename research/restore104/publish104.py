from base61 import *
import csv,shutil,subprocess
from PIL import Image
O=B/'mqft_restore103_20261129';A69=B/'mqft_restore69_20261126';P=B/'mqft_restore39_20261125/repo';n=104
parent='28642a7d4d048925bd2faf85e3c600a78fd9ee2d'
def cr(p):
 with p.open() as f:return list(csv.DictReader(f))
def cw(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
assert git('rev-parse','HEAD')==parent and not git('status','--porcelain') and git('ls-remote','origin','refs/heads/main').split()[0]==parent
r=read(S/'REGISTRATION.json');assert r['contract_sha']==sha(S/'THEORY_REGISTERED104.md') and r['parent_dag_sha']==sha(O/'DAG.json') and r['parent']==parent
for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(O/f)==sha(A69/f)
v=read(S/'INDEPENDENT104.json');u=read(S/'THERMO104.json');q=read(S/'SUMMARY104.json');pm=read(S/'PLOT_MANIFEST104.json');src=read(S/'ORIGINAL_SOURCE104.json')
assert v['status']==u['status']=='PASS_SCOPED' and v['counts']['finite_cycles']==2496 and v['counts']['singular_cycles']==832 and v['counts']['memory_protocols']==9152 and u['feedback_cases']==832 and u['driven_cases']==312 and len(pm['figures'])==8 and len(pm['animations'])==0
assert all(sha(S/k)==h for k,h in pm['sources'].items())
scopes={'L06': 'Actual-conditioned R85 feedback reference system energy and entropy evolution, signed work/heat and terminal Gibbs restoration; independent R100 work-heat law; not native physical T.', 'L08': 'Native schedule Bayesian information separated from explicit measurement and feedback record information; matched finite measurement/reset work, conditional/blind comparison and finite support failures; no native device cost.', 'L18': 'Full corrected finite non-equilibrium reference report: signed work/heat, entropy production, matched record reset, support-aware feedback fluctuation relation, independent R100 F/R work-heat and finite sample diagnostics; no native physical reversal or bath.', 'L32': 'Explicit matched information-to-work reference with same terminal record, conditional and blind reset, finite-step cost and residual correlation; no net device extraction, deterministic measurement singular.', 'L33': 'Actual-conditioned finite system and memory evolution, signed energy/heat/work ledger and declared stage clock, exact full-support cycle and independent F/R reference samples; no native physical time or bath.'}
partial=[];acc=[k for k in scopes if k not in partial]
fmap={k:[f for f in pm['figures'] if k in f['ids']] for k in scopes};assert all(fmap.values());sm={f['id']:f for f in src['items']}
prev=read(O/'PROGRESS103.json');inv=cr(O/'PLOT_INVENTORY103.csv');assert len(inv)==788 and sha(O/'PLOT_INVENTORY103.csv')==prev['inventory_sha256']
for f in pm['figures']:
 p=S/'plots'/f['figure'];a=Path(str(p)+'.png');b=Path(str(p)+'.pdf');assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True)
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==796;cw(S/'PLOT_INVENTORY104.csv',inv)
ans=pm['animations'];assert sorted(a['frames'] for a in ans)==[]
for an in ans:
 assert sha(S/an['path'])==an['sha256']
 with Image.open(S/an['path']) as im:
  assert im.n_frames==an['frames'];hs=[]
  for i in range(im.n_frames):im.seek(i);hs.append(hashlib.sha256(im.convert('RGB').tobytes()).hexdigest())
  assert hs==an['frame_rgb_sha256'] and len(set(hs))==im.n_frames
c=read(O/'CONVERGENCE103.json');old=c['corrected_report_artifacts_accepted'];assert len(old)==84 and not set(scopes)&set(old)
newclaims=[
 dict(id='INFO-SEQUENTIAL-32',stage=n,items=['L08','L18','L32'],claim='For an equal-prior native schedule label, posterior-weighted JS is the conditional entropy decrease and accumulated pointwise information equals log posterior/prior. All3072 R66 histories and393216 draws reconstructed; fixed equal-prior JS exceeds cumulative posterior JS on both evaluator cohorts with pointwise paired intervals excluding zero. Native likelihood information is not physical entropy or work.',status='ACCEPTED_DERIVED_AND_CHECKED',evidence=[S.name+'/'+p for p in ['THEORY.md','NATIVE104.json','NATIVE104.npz','SUMMARY104.json','INDEPENDENT104.json']],limit='Known schedule mixture under same forward clock; existing histories, not native reverse dynamics or calibrated physical T.'),
 dict(id='THERMO-MATCHED-33',stage=n,items=['L06','L08','L18','L32','L33'],claim='For the declared matched system-record finite Gibbs reference, beta W_cycle equals conditional relaxation EP plus terminal Gibbs KL plus measurement and reset KL costs; blind reset adds residual correlation and its different dissipation. 2496 full-support conditions with both reset variants, all nonnegative total work,832 noiseless measurement conditions excluded from finite exact closure. R85 832 and R100 312 archived independent F/R cases re-evaluated with support-aware signed balances.',status='ACCEPTED_DERIVED_AND_CHECKED',evidence=[S.name+'/'+p for p in ['THEORY.md','THERMO104.json','SUMMARY104.json','INDEPENDENT104.json']],limit='Explicit classical reference with prescribed frozen system and external conditional Hamiltonians; not an autonomous device or actual native bath, reverse or physical work.'),
 dict(id='THERMO-RESET-34',stage=n,items=['L08','L18','L32','L33'],claim='Matched record conditional versus blind degenerate-memory reset differs in reversible work bound by I1; finite saving I1+d_blind-d_side, and single full refresh exact equality by linear cross entropy. 9152 finite memory protocols,2600 independent alternative refits, one negative K4 saving retained, all832 positive at K16/K64 within tested cases.',status='ACCEPTED_DERIVED_AND_CHECKED',evidence=[S.name+'/'+p for p in ['THEORY.md','THERMO104.json','SUMMARY104.json','INDEPENDENT104.json']],limit='Finite log-geodesic full-refresh reference with chosen q and interaction; no general finite-protocol advantage theorem or physical controller cost.')
 ]
assert not set(x['id'] for x in newclaims)&set(x['id'] for x in c['claims']);c['claims']+=newclaims
items=[]
for k,s in scopes.items():
 ff=fmap[k];items.append(dict(id=k,decision='PARTIAL_CORRECTED_DIAGNOSTIC' if k in partial else 'ACCEPTED_CORRECTED_SCOPED_ARTIFACT',original_source=sm[k],acceptance_contract=sm[k]['acceptance'],method=s,figures=[f['figure'] for f in ff],png_sha=ff[0]['png_sha'],pdf_sha=ff[0]['pdf_sha'],figure_hashes=ff,original_science='NOT_CERTIFIED',remaining_limit='Physical native energy/bath/reverse and autonomous controller costs remain open.'))
for an in ans:next(x for x in items if x['id']==an['id'])['animations']=[an]
dump(S/'ITEM_RECONSTRUCTION104.json',dict(status='SCOPED_CONVERGENCE',items=items,prior_report_artifacts=old,corrected_artifacts_total=89,original_scientific_certifications=0))
c.update(status='SCOPED_CONVERGENCE',accepted_subclaims=58,new_accepted_subclaims=3,new_corrected_artifacts=5,corrected_report_artifacts_accepted=old+acc,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION104.json'),scope='Five corrected scoped thermal/feedback outputs; physical native calibration and controller costs unresolved; six open claims unchanged.')
assert sum(x['status'].startswith('OPEN') for x in c['claims'])==6 and sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==58
dump(S/'CONVERGENCE104.json',c)
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS103.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ev=[]
for x in rows:
 k=x['id'];x['R104_evidence']=scopes.get(k,'');x['R104_scope_status']=next((i['decision'] for i in items if i['id']==k),'')
 if k in scopes:
  y=cat[k];ev.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(f['figure'] for f in fmap[k])+(';'+';'.join(a['path'] for a in ans if a['id']==k) if False else ''),source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R104_scope_status'],scope=scopes[k]))
assert len(rows)==121 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows);cw(S/'ORIGINAL_OUTPUT_PROGRESS104.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE104.csv',ev)
qm=cr(O/'QUALITY_MATRIX103.csv')
for x in qm:
 k=x['id'];x['R104_convergence_subclaims']=';'.join(z['id'] for z in newclaims if k in z['items']);x['R104_open_subclaims']='THERMO-PHYSICAL-04' if k in scopes else '';x['R104_scope']=scopes.get(k,'')
 if k in scopes:x['latest_stage']='104';x['latest_scope']=scopes[k];x['corrected_output_state']=next(i['decision'] for i in items if i['id']==k)+'_R104'
cw(S/'QUALITY_MATRIX104.csv',qm)
dump(S/'ITEM_CONVERGENCE104.json',dict(items=[dict(id=x['id'],accepted=x['R104_convergence_subclaims'],scope=x['R104_scope'],remaining_final_acceptance=x['final_acceptance']) for x in qm if x['R104_scope']],claims=newclaims,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX103.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE103.json'),artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION104.json')))
prev.update(figure_pairs=796,distinct_png_sha=796,files_paired=1592,current_pairs=8,prior_pairs=788,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY104.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE104.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS104.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX104.csv'),corrected_report_artifact_accepted=old+acc,accepted_corrected_subclaims=58,final_scientific_certified=0,animation_scope='R104 no new animation; original thermal reports static; prior animations retained')
prev['stages'][S.name]=8;prev['original_output_evidence'].update(current=5,R55_R104_union=121,scope='121 scoped coverage; 89 corrected artifact acceptances,58 scoped claims; six open claims.')
dump(S/'PROGRESS104.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT104.md').write_text('# RESTORE104 original output crosswalk\n\n'+ '\n'.join(f"- {k}: {scopes[k]} ({'; '.join(f['figure'] for f in fmap[k])})" for k in scopes)+'\n\nFull scientific certification remains 0/121.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
owners={x['owner'] for x in rows if x['id'] in scopes};print('OWNERS',owners,flush=True)
for node in dag['nodes']:
 if node['id'] in owners:
  ks=[k for k in scopes if any(x['id']==k and x['owner']==node['id'] for x in rows)]
  node['restore104_followup']=dict(evidence='5520 raw receipts,393216 native selections;832 feedback and312 driven cases;9152 memory protocols,2496 full-support cycle conditions',accepted_subclaims=[z['id'] for z in newclaims if set(ks)&set(z['items'])],corrected_artifacts=[k for k in acc if k in ks],partial=[k for k in partial if k in ks],remaining='Physical native bath, reverse and controller implementation not identified.',artifact=S.name+'/{ORIGINAL_OUTPUT_REPORT104.md,ITEM_RECONSTRUCTION104.json,CONVERGENCE104.json}')
dag.update(revision='RESTORE104_20261129',scope='Convergence: native sequential information and matched finite thermal feedback',previous_entry=dag['entry'],entry=sorted(owners)[0],supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE105-LEGACY-RG',mainline_priorities=['R105 L13/L29/L35-L38 RG legacy; inspect exact original acceptance list','Direct original reconstruction; no optimizer drift','Six open science claims, Q10 Q36 Q19/Q20 partial'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX104.csv',convergence_ledger='CONVERGENCE104.json')
rec=dict(status='five_corrected_artifacts_three_new_scoped_claims',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=0,cumulative_fixed_root_histories=93336,fresh_backups=0,reused_native_paths=3072,reused_branch_raw_paths=2448,raw_receipts=5520,selection_events=393216,feedback_cases=832,driven_cases=312,archived_feedback_samples=3407872,archived_driven_samples=2555904,memory_protocols=9152,finite_cycle_conditions=2496,singular_measurement_conditions=832,figures=8,animations=0,retained_pairs=796,original_evidence_items=5,original_evidence_union_R55_R104=121,original_obligations=121,corrected_report_artifact_accepted=89,new_corrected_artifacts=5,accepted_corrected_subclaims=58,new_accepted_subclaims=3,final_scientific_certified=0,native_subagent='NOT_RUN',remaining='32 corrected artifact obligations; six open science claims; legacy RG next.')
for f in ['REGISTRATION.json','THEORY_REGISTERED104.md','NATIVE104.json','NATIVE104.npz','THERMO104.json','SUMMARY104.json','INDEPENDENT104.json','ORIGINAL_SOURCE104.json','CONVERGENCE104.json','ITEM_RECONSTRUCTION104.json','ORIGINAL_OUTPUT_REPORT104.md','ITEM_CONVERGENCE104.json','QUALITY_MATRIX104.csv','PLOT_MANIFEST104.json','PLOT_INVENTORY104.csv','ORIGINAL_OUTPUT_EVIDENCE104.csv','ORIGINAL_OUTPUT_PROGRESS104.csv','PROGRESS104.json','THEORY.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md']:rec[f+'_sha256']=sha(S/f)
dag['restore104']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore104']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=v['source_hashes']);dump(S/'PROVENANCE.json',prov)
files=[str(x.relative_to(S)) for x in S.rglob('*') if x.is_file() and '__pycache__' not in x.parts and not x.name.endswith('.part') and x.name not in ('publish104.log','backup104.log','RUN_MANIFEST104.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json')]
raw=v['raw_receipts'];assert len(raw)==5520
manifest=dict(schema='mqft_restore104_convergence_run_v1',parent=parent,status='completed_scoped',command='bash execute104.sh',files={f:sha(S/f) for f in sorted(files)},inputs=v['source_hashes'],prior_raw_receipts=raw,software=v['software'],limits='Same-agent independent path posterior, joint mixture, finite memory work, closed cycle and F/R sample law; no physical native calibration.',backup_policy='Dropbox only')
dump(S/'RUN_MANIFEST104.json',manifest)
dst=P/'research/restore104';assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST104.json']:
 if f=='CURRENT_RESEARCH_PLAN_before.md':continue
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS104.csv','ORIGINAL_OUTPUT_EVIDENCE104.csv','PLOT_INVENTORY104.csv','PROGRESS104.json','QUALITY_MATRIX104.csv','CONVERGENCE104.json','ITEM_RECONSTRUCTION104.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE104_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE104_RESULTS.md')
for f in ['CORE_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md']:assert sha(S/f)==sha(A69/f)==sha(dst/f)
git('add','research/restore104','docs')
# Verify byte-locked preregistration.
assert sha(S/'THEORY_REGISTERED104.md')==r['contract_sha']==sha(dst/'THEORY_REGISTERED104.md')
git('diff','--cached','--check','--','.',':(exclude)research/restore104/logs',':(exclude)research/restore104/CORE_POLICY.md',':(exclude)research/restore104/QUANTUM_REPRESENTATION_POLICY.md')
git('commit','-m','RESTORE104: sequential information and matched thermal feedback')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain');print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
git('bundle','create',str(S/'MQFT_RESTORE104.git.bundle'),'--all');git('bundle','verify',str(S/'MQFT_RESTORE104.git.bundle'))
git('archive','--format=zip','--output='+str(S/'MQFT_RESTORE104_SOURCE.zip'),'HEAD')
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST104.json'),source_zip_sha256=sha(S/'MQFT_RESTORE104_SOURCE.zip'),git_bundle_sha256=sha(S/'MQFT_RESTORE104.git.bundle'),progress_sha256=sha(S/'PROGRESS104.json'),fresh_paths=0,fresh_backups=0,figures=8,animations=0,cumulative_retained_pairs=796,original_union=121,accepted_corrected_subclaims=58,corrected_report_artifact_accepted=89,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',pub,flush=True)
