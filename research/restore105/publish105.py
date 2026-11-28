from base61 import *
import csv,shutil,subprocess
from PIL import Image
O=B/'mqft_restore104_20261129';A69=B/'mqft_restore69_20261126';P=B/'mqft_restore39_20261125/repo';n=105
parent='1fe89a8a429b4e5bb5880616c7a7929c19f3ce30'
def cr(p):
 with p.open() as f:return list(csv.DictReader(f))
def cw(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
assert git('rev-parse','HEAD')==parent and not git('status','--porcelain') and git('ls-remote','origin','refs/heads/main').split()[0]==parent
r=read(S/'REGISTRATION.json');assert r['contract_sha']==sha(S/'THEORY_REGISTERED105.md') and r['parent_dag_sha']==sha(O/'DAG.json') and r['parent']==parent
for f in ['CORE_POLICY.md','RESEARCH_CHARTER.md','QUANTUM_DYNAMICS_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md','ORIGINAL_TARGET_CATALOG.csv','PLOT_GROUPS.json','PLOT_GROUP_CROSSWALK.csv']:assert sha(S/f)==sha(O/f)==sha(A69/f)
v=read(S/'INDEPENDENT105.json');u=read(S/'RG105.json');q=read(S/'SUMMARY105.json');pm=read(S/'PLOT_MANIFEST105.json');src=read(S/'ORIGINAL_SOURCE105.json')
assert v['status']==u['status']=='PASS_SCOPED' and v['counts']['scale_rows']==62400 and v['counts']['decoder_evaluations']==243200 and v['counts']['heldout_cases']==352 and u['paths']==4320 and len(pm['figures'])==8 and len(pm['animations'])==0
assert all(sha(S/k)==h for k,h in pm['sources'].items())
scopes={'L13': 'Exact legal-reference nested spatial pushforward, orthogonal density details, marked additive moments and heldout conditional/full decoder; no native autonomous RG closure.', 'L29': 'Explicit finite early-history decoder with true target coarse masses only for conditional reconstruction, separate unconditional full forecast, 128 development-only choices and352 L21 conditions; no universal autonomous RG.', 'L35': 'Actual mark mean and variance decomposition, finite log-scale relative-density differences and multiscale trajectories, precise spatial widths; no physical beta function.', 'L36': 'Actual projected two-coordinate trajectories, reference-lift residual and exact equal-entropy/chi-square scalar collision; no autonomous physical flow.', 'L37': 'Partial: exact scalar obstruction, original WF and frozen-tau audit retained, finite projector fixed locus and prior critical model competition; no physical autonomous fixed point or exponent.', 'L38': 'Exact marked moments, relative KL/chi-square, reference-relative participation and empirical innovation/cross split, actual independent budget and size strata; no physical continuum limit.'}
partial=['L37'];acc=[k for k in scopes if k not in partial]
fmap={k:[f for f in pm['figures'] if k in f['ids']] for k in scopes};assert all(fmap.values());sm={f['id']:f for f in src['items']}
prev=read(O/'PROGRESS104.json');inv=cr(O/'PLOT_INVENTORY104.csv');assert len(inv)==796 and sha(O/'PLOT_INVENTORY104.csv')==prev['inventory_sha256']
for f in pm['figures']:
 p=S/'plots'/f['figure'];a=Path(str(p)+'.png');b=Path(str(p)+'.pdf');assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 with Image.open(a) as im:im.verify()
 subprocess.run(['pdfinfo',str(b)],stdout=subprocess.DEVNULL,check=True)
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==804;cw(S/'PLOT_INVENTORY105.csv',inv)
ans=pm['animations'];assert sorted(a['frames'] for a in ans)==[]
for an in ans:
 assert sha(S/an['path'])==an['sha256']
 with Image.open(S/an['path']) as im:
  assert im.n_frames==an['frames'];hs=[]
  for i in range(im.n_frames):im.seek(i);hs.append(hashlib.sha256(im.convert('RGB').tobytes()).hexdigest())
  assert hs==an['frame_rgb_sha256'] and len(set(hs))==im.n_frames
c=read(O/'CONVERGENCE104.json');old=c['corrected_report_artifacts_accepted'];assert len(old)==89 and not set(scopes)&set(old)
newclaims=[
 dict(id='RG-DETAIL-35',stage=n,items=['L13','L35','L36','L37','L38'],claim='Nested legal-reference density projection yields exact orthogonal chi-square details and KL reference-lift loss, with relative participation and signed empirical innovation/cross decomposition. 62400 actual prefix-scale rows and independent scatter-add checked. Exact scalar permutation collision has identical fine H and chi-square but coarse TV3/8, precluding universal scalar closure.',status='ACCEPTED_DERIVED_AND_CHECKED',evidence=[S.name+'/'+p for p in ['THEORY.md','RG105.json','RG105.npz','SUMMARY105.json','INDEPENDENT105.json']],limit='Finite legal-reference spatial averaging, not autonomous physical RG or a critical fixed point.'),
 dict(id='RG-MARK-36',stage=n,items=['L13','L35','L36','L38'],claim='Actual additive marked counts, first and second sums close exactly under nested spatial grouping. Global mark mean and total variance invariant; between-block variance loss is weighted child-parent detail, transferred into within-block variance. All10400 prefixes,62400 scale rows and independent R103/R102 mark reconstruction checked.',status='ACCEPTED_DERIVED_AND_CHECKED',evidence=[S.name+'/'+p for p in ['THEORY.md','RG105.json','RG105.npz','SUMMARY105.json','INDEPENDENT105.json']],limit='Observed marked empirical law, not physical coupling running or time-decimation closure.'),
 dict(id='RG-DECODER-37',stage=n,items=['L13','L29','L35','L36'],claim='Early16 to disjoint late48 reconstruction conditional on supplied target block mass and distinct full forecast with early-only coarse mass obey exact KL chain. 3040 existing B64 histories,243200 candidates,128 development-only selections,352 L21 cases. Early A positive nonzero-control conditional/full KL point gains128/128 each vs reference, intervals120/128 and118/128; early X124/128 and118/128, negative cases retained.',status='ACCEPTED_DERIVED_AND_CHECKED',evidence=[S.name+'/'+p for p in ['THEORY.md','RG105.npz','DECODER105.json','SUMMARY105.json','INDEPENDENT105.json']],limit='Existing cohorts, pointwise intervals, conditional oracle masses explicitly separate; lambda chosen for conditional risk, not universal closure or optimized full prediction.')
 ]
assert not set(x['id'] for x in newclaims)&set(x['id'] for x in c['claims']);c['claims']+=newclaims
items=[]
for k,s in scopes.items():
 ff=fmap[k];items.append(dict(id=k,decision='PARTIAL_CORRECTED_DIAGNOSTIC' if k in partial else 'ACCEPTED_CORRECTED_SCOPED_ARTIFACT',original_source=sm[k],acceptance_contract=sm[k]['acceptance'],method=s,figures=[f['figure'] for f in ff],png_sha=ff[0]['png_sha'],pdf_sha=ff[0]['pdf_sha'],figure_hashes=ff,original_science='NOT_CERTIFIED',remaining_limit='Physical autonomous scale closure, fixed point and critical exponents remain open.'))
for an in ans:next(x for x in items if x['id']==an['id'])['animations']=[an]
dump(S/'ITEM_RECONSTRUCTION105.json',dict(status='SCOPED_CONVERGENCE',items=items,prior_report_artifacts=old,corrected_artifacts_total=94,original_scientific_certifications=0))
c.update(status='SCOPED_CONVERGENCE',accepted_subclaims=61,new_accepted_subclaims=3,new_corrected_artifacts=5,corrected_report_artifacts_accepted=old+acc,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION105.json'),scope='Five corrected scoped RG outputs, L37 partial; physical autonomous fixed point unresolved; six open claims unchanged.')
assert sum(x['status'].startswith('OPEN') for x in c['claims'])==6 and sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==61
dump(S/'CONVERGENCE105.json',c)
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS104.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ev=[]
for x in rows:
 k=x['id'];x['R105_evidence']=scopes.get(k,'');x['R105_scope_status']=next((i['decision'] for i in items if i['id']==k),'')
 if k in scopes:
  y=cat[k];ev.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(f['figure'] for f in fmap[k])+(';'+';'.join(a['path'] for a in ans if a['id']==k) if False else ''),source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R105_scope_status'],scope=scopes[k]))
assert len(rows)==121 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows);cw(S/'ORIGINAL_OUTPUT_PROGRESS105.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE105.csv',ev)
qm=cr(O/'QUALITY_MATRIX104.csv')
for x in qm:
 k=x['id'];x['R105_convergence_subclaims']=';'.join(z['id'] for z in newclaims if k in z['items']);x['R105_open_subclaims']='SCALE-CRITICAL-03;MEM-CLOSURE-04' if k in scopes else '';x['R105_scope']=scopes.get(k,'')
 if k in scopes:x['latest_stage']='105';x['latest_scope']=scopes[k];x['corrected_output_state']=next(i['decision'] for i in items if i['id']==k)+'_R105'
cw(S/'QUALITY_MATRIX105.csv',qm)
dump(S/'ITEM_CONVERGENCE105.json',dict(items=[dict(id=x['id'],accepted=x['R105_convergence_subclaims'],scope=x['R105_scope'],remaining_final_acceptance=x['final_acceptance']) for x in qm if x['R105_scope']],claims=newclaims,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX104.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE104.json'),artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION105.json')))
prev.update(figure_pairs=804,distinct_png_sha=804,files_paired=1608,current_pairs=8,prior_pairs=796,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY105.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE105.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS105.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX105.csv'),corrected_report_artifact_accepted=old+acc,accepted_corrected_subclaims=61,final_scientific_certified=0,animation_scope='R105 no new animation; original RG reports static; prior animations retained')
prev['stages'][S.name]=8;prev['original_output_evidence'].update(current=6,R55_R105_union=121,scope='121 scoped coverage; 94 corrected artifact acceptances,61 scoped claims; six open claims.')
dump(S/'PROGRESS105.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT105.md').write_text('# RESTORE105 original output crosswalk\n\n'+ '\n'.join(f"- {k}: {scopes[k]} ({'; '.join(f['figure'] for f in fmap[k])})" for k in scopes)+'\n\nFull scientific certification remains 0/121.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
owners={x['owner'] for x in rows if x['id'] in scopes};print('OWNERS',owners,flush=True)
for node in dag['nodes']:
 if node['id'] in owners:
  ks=[k for k in scopes if any(x['id']==k and x['owner']==node['id'] for x in rows)]
  node['restore105_followup']=dict(evidence='4320 raw receipts,215040 selections,62400 scale rows;243200 decoder evaluations and352 heldout conditions',accepted_subclaims=[z['id'] for z in newclaims if set(ks)&set(z['items'])],corrected_artifacts=[k for k in acc if k in ks],partial=[k for k in partial if k in ks],remaining='Physical autonomous RG, fixed point and critical exponent not identified.',artifact=S.name+'/{ORIGINAL_OUTPUT_REPORT105.md,ITEM_RECONSTRUCTION105.json,CONVERGENCE105.json}')
dag.update(revision='RESTORE105_20261129',scope='Convergence: exact marked density hierarchy and heldout finite decoder',previous_entry=dag['entry'],entry=sorted(owners)[0],supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE106-LEGACY-ENSEMBLE-OBSERVABLES',mainline_priorities=['R106 foundational ensemble/observable legacy L01/L02/L07/L12/L14/L15/L17/L19; inspect exact remaining acceptance','Direct original reconstruction; no optimizer drift','Six open science claims, Q10 Q36 Q19/Q20 partial'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX105.csv',convergence_ledger='CONVERGENCE105.json')
rec=dict(status='five_corrected_artifacts_one_partial_three_new_scoped_claims',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=0,cumulative_fixed_root_histories=93336,fresh_backups=0,reused_native_paths=4320,raw_receipts=4320,selection_events=215040,prefixes=10400,scale_rows=62400,decoder_paths=3040,decoder_evaluations=243200,trained_choices=128,heldout_cases=352,figures=8,animations=0,retained_pairs=804,original_evidence_items=6,original_evidence_union_R55_R105=121,original_obligations=121,corrected_report_artifact_accepted=94,new_corrected_artifacts=5,accepted_corrected_subclaims=61,new_accepted_subclaims=3,final_scientific_certified=0,native_subagent='NOT_RUN',remaining='27 corrected artifact obligations; L37 partial; six open science claims; ensemble observable legacy next.')
for f in ['REGISTRATION.json','THEORY_REGISTERED105.md','RG105.json','RG105.npz','DECODER105.json','SUMMARY105.json','INDEPENDENT105.json','ORIGINAL_SOURCE105.json','CONVERGENCE105.json','ITEM_RECONSTRUCTION105.json','ORIGINAL_OUTPUT_REPORT105.md','ITEM_CONVERGENCE105.json','QUALITY_MATRIX105.csv','PLOT_MANIFEST105.json','PLOT_INVENTORY105.csv','ORIGINAL_OUTPUT_EVIDENCE105.csv','ORIGINAL_OUTPUT_PROGRESS105.csv','PROGRESS105.json','THEORY.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md']:rec[f+'_sha256']=sha(S/f)
dag['restore105']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore105']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=v['source_hashes']);dump(S/'PROVENANCE.json',prov)
files=[str(x.relative_to(S)) for x in S.rglob('*') if x.is_file() and '__pycache__' not in x.parts and not x.name.endswith('.part') and x.name not in ('publish105.log','backup105.log','RUN_MANIFEST105.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json')]
raw=v['raw_receipts'];assert len(raw)==4320
manifest=dict(schema='mqft_restore105_convergence_run_v1',parent=parent,status='completed_scoped',command='bash execute105.sh',files={f:sha(S/f) for f in sorted(files)},inputs=v['source_hashes'],prior_raw_receipts=raw,software=v['software'],limits='Same-agent independent scatter-add, actual mark and prefix-difference decoder checks; no physical fixed point.',backup_policy='Dropbox only')
dump(S/'RUN_MANIFEST105.json',manifest)
dst=P/'research/restore105';assert not dst.exists();dst.mkdir()
for f in files+['RUN_MANIFEST105.json']:
 if f=='CURRENT_RESEARCH_PLAN_before.md':continue
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS105.csv','ORIGINAL_OUTPUT_EVIDENCE105.csv','PLOT_INVENTORY105.csv','PROGRESS105.json','QUALITY_MATRIX105.csv','CONVERGENCE105.json','ITEM_RECONSTRUCTION105.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE105_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE105_RESULTS.md')
for f in ['CORE_POLICY.md','QUANTUM_REPRESENTATION_POLICY.md']:assert sha(S/f)==sha(A69/f)==sha(dst/f)
git('add','research/restore105','docs')
# Verify byte-locked preregistration.
assert sha(S/'THEORY_REGISTERED105.md')==r['contract_sha']==sha(dst/'THEORY_REGISTERED105.md')
git('diff','--cached','--check','--','.',':(exclude)research/restore105/logs',':(exclude)research/restore105/CORE_POLICY.md',':(exclude)research/restore105/QUANTUM_REPRESENTATION_POLICY.md')
git('commit','-m','RESTORE105: exact marked density hierarchy and heldout finite decoder')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain');print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
git('bundle','create',str(S/'MQFT_RESTORE105.git.bundle'),'--all');git('bundle','verify',str(S/'MQFT_RESTORE105.git.bundle'))
git('archive','--format=zip','--output='+str(S/'MQFT_RESTORE105_SOURCE.zip'),'HEAD')
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST105.json'),source_zip_sha256=sha(S/'MQFT_RESTORE105_SOURCE.zip'),git_bundle_sha256=sha(S/'MQFT_RESTORE105.git.bundle'),progress_sha256=sha(S/'PROGRESS105.json'),fresh_paths=0,fresh_backups=0,figures=8,animations=0,cumulative_retained_pairs=804,original_union=121,accepted_corrected_subclaims=61,corrected_report_artifact_accepted=94,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',pub,flush=True)
