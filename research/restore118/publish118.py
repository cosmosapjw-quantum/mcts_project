from pathlib import Path
import csv,json,hashlib,subprocess,shutil,zipfile,re
S=Path(__file__).resolve().parent;B=S.parent;O=B/'mqft_restore117_20261129';T=B/'mqft_r116_l37_cumulant_sidecar_20261129';P=B/'mqft_restore39_20261125/repo';A=B/'mqft_restore69_20261126'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n')
def cr(p):
 with p.open() as f:return list(csv.DictReader(f))
def cw(p,r):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(r[0]),lineterminator='\n');w.writeheader();w.writerows(r)
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
reg=read(S/'REGISTRATION.json');q=read(S/'SUMMARY118.json');v=read(S/'INDEPENDENT118.json');pm=read(S/'PLOT_MANIFEST118.json')
parent=reg['parent'];assert git('rev-parse','HEAD')==parent==git('ls-remote','origin','refs/heads/main').split()[0] and not git('status','--porcelain')
assert sha(O/'DAG.json')==reg['parent_dag_sha']==sha(P/'docs/DAG.json')
assert sha(S/'THEORY_REGISTERED118.md')==reg['contract_sha']
assert all(sha(A/f)==sha(O/f)==sha(S/f)==h for f,h in reg['authority_hashes'].items())
assert q['status']==v['status']=='PASS_BOUNDED' and (q['states'],q['multisets'],q['wave_scale_rows'])==(48,58189440,240) and v['table_tower_cases']==192 and v['quadrature_cases']==8
assert all(sha(B/k)==h for k,h in reg['source_hashes'].items())
assert all(sha(B/k)==r['sha256'] for k,r in reg['raw_receipts'].items())
assert sha(T/'DAG_PATCH.json')==reg['sidecar_patch_sha'] and sha(T/'MANIFEST.json')==reg['sidecar_manifest_sha']
tr=read(T/'BACKUP_RECEIPT.json');zpath=Path(tr['path']);assert sha(zpath)==reg['sidecar_archive_sha']==tr['sha256']
sm=read(T/'MANIFEST.json')
with zipfile.ZipFile(zpath) as z:
 assert z.testzip() is None and all(hashlib.sha256(z.read(f)).hexdigest()==x['sha256']==sha(T/f) for f,x in sm['files'].items())
assert sha(S/'TABLES118.npz')==q['array_sha']
assert all(sha(S/f)==h for f,h in pm['sources'].items())
inv=cr(O/'PLOT_INVENTORY117.csv');prev=read(O/'PROGRESS117.json');assert len(inv)==865 and sha(O/'PLOT_INVENTORY117.csv')==prev['inventory_sha256']
for f in read(T/'PLOT_MANIFEST.json'):
 a=T/f['png'];b=T/f['pdf'];assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 inv.append(dict(stage=T.name,plot=str(Path(f['png']).with_suffix('')),png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
for f in pm['figures']:
 a=S/'plots'/(f['figure']+'.png');b=a.with_suffix('.pdf');assert sha(a)==f['png_sha'] and sha(b)==f['pdf_sha']
 inv.append(dict(stage=S.name,plot='plots/'+f['figure'],png_sha=f['png_sha'],pdf_sha=f['pdf_sha'],png_bytes=a.stat().st_size,pdf_bytes=b.stat().st_size))
assert len(inv)==len({x['png_sha'] for x in inv})==873;cw(S/'PLOT_INVENTORY118.csv',inv)
c=read(O/'CONVERGENCE117.json');old=list(c['corrected_report_artifacts_accepted']);assert len(old)==109 and 'L37' not in old and 'Q10' not in old
negative=c['negative_dispositions'];assert set(negative)=={'Q-RECORD-03','STAT-TRANSFER-04'}
ev=lambda *f:[S.name+'/'+x for x in f]
te=lambda *f:[T.name+'/'+x for x in f]
claims=[
 dict(id='RG-COARSE-CUMULANT-74',stage=118,items=['L37'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Finite legal-block log-MGF Taylor remainder and sharp TV certificate; R116 sidecar 80 reused histories,872 waves,3488 scale rows and960 scalar comparisons, max hybrid TV .002745643 at eps .01. R118 weighted occupancy bridge 240 rows, max annealed TV .000945263, exact fallback and combined normalization bound.',limit='Conditional spatial and annealed representation; no autonomous temporal update, physical RG or cost improvement.',evidence=te('THEORY_PROOF.md','SUMMARY.json','INDEPENDENT.json','MANIFEST.json')+ev('THEORY.md','CUMULANT118.csv','INDEPENDENT118.json')),
 dict(id='RG-WAVE-MOMENTS-75',stage=118,items=['L37','Q10'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Given source-matched full rank-mark response table, conditional multinomial splitting yields exact coarse weight mean/covariance and associative spatial conditional moment-table merge. 48 R113 native prewave states,24 raw histories,58189440 multisets,240 scale rows,192 nested merges; max block covariance discrepancy7.772e-16, table mean3.553e-15.',limit='One-wave conditional on microstate, not temporal table closure or physical fixed point.',evidence=ev('THEORY.md','SUMMARY118.json','TABLES118.npz','INDEPENDENT118.json')),
 dict(id='RG-NORMALIZATION-CORRECTION-76',stage=118,items=['L37','Q10'],status='ACCEPTED_DERIVED_AND_CHECKED',claim='Positive random weight normalization TV error <=CV/2 for ratio of means; normalized clipped covariance correction <=CV^2. Exact finite mean reference, 48/48 fine-scale improvements vs ratio of means, mean .006332397->.000838626; 33/48 certified .01,45/48 certified .05. Eight alternative Laplace quadratures TV<=4.017e-15 and Wolfram rational control.',limit='Conditional mean approximation, not guaranteed realized TV improvement; realized mean exact .085706 vs frozen .082493, no strength/physics claim.',evidence=ev('THEORY.md','SUMMARY118.json','ROWS118.csv','INDEPENDENT118.json'))]
assert not {x['id'] for x in claims}&{x['id'] for x in c['claims']}
c['claims']+=claims
assert sum(x['status'].startswith('ACCEPTED') for x in c['claims'])==100 and sum(x['status'].startswith('OPEN') for x in c['claims'])==4
figs=[x['figure'] for x in pm['figures']]
scope='R118 finite prospective conditional wave mean, exact spatial moment tower and normalization certificate; no autonomous temporal closure or physical fixed point. R116 sidecar integrated.'
items=[dict(id=k,decision='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE',figures=figs,prior_sidecar_figures=[x['png'] for x in read(T/'PLOT_MANIFEST.json')] if k=='L37' else [],method=scope,original_science='NOT_CERTIFIED') for k in ['L37','Q10']]
dump(S/'ITEM_RECONSTRUCTION118.json',dict(status='BLOCKER_DIRECTED_CONVERGENCE',items=items,prior_report_artifacts=old,new_corrected_artifacts=[],corrected_artifacts_total=109,original_scientific_certifications=0,atlas_supplement='ATLAS_SUPPLEMENT118.html',atlas_supplement_sha256=sha(S/'ATLAS_SUPPLEMENT118.html')))
c.update(status='SCOPED_CONVERGENCE_BLOCKER_DIRECTED',accepted_subclaims=100,new_accepted_subclaims=3,new_corrected_artifacts=0,artifact_reconstruction_sha=sha(S/'ITEM_RECONSTRUCTION118.json'),scope='109 corrected scoped reports; 100 scoped claims including integrated R116 sidecar;12 residual,4 original OPEN,2 prior negative dispositions; no final native physical certification.')
dump(S/'CONVERGENCE118.json',c)
r0=read(O/'SCIENCE_OBLIGATIONS117.json');assert len(r0['items'])==12
for x in r0['items']:
 x['R118_disposition']='PARTIAL_EXACT_CONDITIONAL_MOMENTS_TEMPORAL_CLOSURE_OPEN' if x['id'] in ('L37','Q10') else 'UNCHANGED'
 x['R118_evidence']=scope if x['id'] in ('L37','Q10') else ''
 if x['id']=='L37':x['resume']='Construct and independently test successor conditional-table prediction on heldout roots/seeds, then autonomous map and fixed-point stability; R118 spatial moment tower and one-wave certificates do not establish temporal closure.'
r0.update(closed_corrected_items=[],scope='12 residual,4 original OPEN,2 negative; L37 and Q10 partial; no final physical certification.')
dump(S/'SCIENCE_OBLIGATIONS118.json',r0)
rows=cr(O/'ORIGINAL_OUTPUT_PROGRESS117.csv');cat={x['id']:x for x in cr(S/'ORIGINAL_TARGET_CATALOG.csv')};ee=[]
for x in rows:
 k=x['id'];x['R118_evidence']=scope if k in ('L37','Q10') else '';x['R118_scope_status']='SUPPLEMENTAL_SCIENCE_NO_ACCEPTANCE_CHANGE' if k in ('L37','Q10') else ''
 if k in ('L37','Q10'):
  y=cat[k];ee.append(dict(id=k,primary_node=x['owner'],evidence_figures=';'.join(figs),source_member=y['member'],source_sha256=y['member_sha256'],legacy_status=y['status'],current_evidence=x['R118_scope_status'],scope=scope))
assert len(rows)==121 and len(ee)==2 and all(x['final_completion']=='NOT_CERTIFIED' for x in rows)
cw(S/'ORIGINAL_OUTPUT_PROGRESS118.csv',rows);cw(S/'ORIGINAL_OUTPUT_EVIDENCE118.csv',ee)
qm=cr(O/'QUALITY_MATRIX117.csv')
for x in qm:
 k=x['id'];x['R118_atlas']='ATLAS_SUPPLEMENT118.html' if k in ('L37','Q10') else '';x['R118_convergence_subclaims']=';'.join(z['id'] for z in claims if k in z['items']);x['R118_scope']=scope if k in ('L37','Q10') else ''
assert {x['id'] for x in qm if x['corrected_output_state'].startswith('ACCEPTED_CORRECTED')}|{'L31'}==set(old)
cw(S/'QUALITY_MATRIX118.csv',qm)
dump(S/'ITEM_CONVERGENCE118.json',dict(items=items,claims=claims,prior_negative_dispositions=negative,parent_quality_matrix_sha256=sha(O/'QUALITY_MATRIX117.csv'),parent_convergence_sha256=sha(O/'CONVERGENCE117.json'),artifact_reconstruction_sha256=sha(S/'ITEM_RECONSTRUCTION118.json')))
prev.update(figure_pairs=873,distinct_png_sha=873,files_paired=1746,current_pairs=4,prior_pairs=869,current_animations=0,inventory_sha256=sha(S/'PLOT_INVENTORY118.csv'),original_evidence_sha256=sha(S/'ORIGINAL_OUTPUT_EVIDENCE118.csv'),original_progress_sha256=sha(S/'ORIGINAL_OUTPUT_PROGRESS118.csv'),quality_matrix_sha256=sha(S/'QUALITY_MATRIX118.csv'),accepted_corrected_subclaims=100,final_scientific_certified=0,animation_scope='No new animation; immutable R109 and prior supplements retained.')
prev['stages'][T.name]=4;prev['stages'][S.name]=4
prev['original_output_evidence'].update(current=2,R55_R118_union=121,scope='121 mapped;109 corrected scoped;100 scoped claims;4 original OPEN,2 negative dispositions.')
prev['R118_supplement']=dict(counts=dict(states=48,raw_histories=24,multisets=58189440,scale_rows=240,table_tower_cases=192,quadrature_cases=8,weighted_cumulant_rows=240),html_sha256=sha(S/'ATLAS_SUPPLEMENT118.html'),new_corrected_artifacts=[],remaining_original_items=12,integrated_sidecar_pairs=4)
dump(S/'PROGRESS118.json',prev)
(S/'ORIGINAL_OUTPUT_REPORT118.md').write_text('# RESTORE118 conditional dynamic effective coupling\n\n[Current overlay](ATLAS_SUPPLEMENT118.html) · [Theory](THEORY.md) · [Residual obligations](SCIENCE_OBLIGATIONS118.json).\n\n109 corrected scoped (unchanged),100 scoped claims (+3 including sidecar),12 residual,4 original OPEN,2 prior negative dispositions,0 physical certifications. L37 and Q10 partial; R109 and R117 L44 canonical retained.\n')
dag=read(O/'DAG.json');assert len(dag['nodes'])==len(dag['edges'])==13
patch=read(T/'DAG_PATCH.json');assert patch['base_dag_sha256']==sha(B/'mqft_restore116_20261129/DAG.json') and patch['base_dag_sha256']==dag['restore117']['parent_dag_sha256']
node=next(n for n in dag['nodes'] if n['id']==patch['node_id']);assert node['execution_status']==patch['precondition_execution_status'] and patch['add_field'] not in node
node[patch['add_field']]=patch['value']
node['restore118_followup']=dict(original_items=['L37','Q10'],supplement=S.name+'/ATLAS_SUPPLEMENT118.html',accepted_subclaims=[z['id'] for z in claims],acceptance_change=[],remaining='Temporal successor-table closure, autonomous rescaling flow and physical fixed point unresolved.')
dag.update(revision='RESTORE118_20261129',scope='Conditional prospective wave effective coupling, exact spatial moment tower, certified normalization; sidecar merged',previous_entry=dag['entry'],entry='REPLAN-04.R',supersedes_next=dag['next_stage_id'],next_stage_id='MQFT-RESTORE119-TEMPORAL-TABLE-CLOSURE',mainline_priorities=['R119 prospective successor conditional-table prediction and temporal closure','L37/Q10 still partial; no physical fixed point','12 residual,4 original OPEN,2 prior negative; no optimizer drift'],research_phase='CONVERGENCE',quality_matrix='QUALITY_MATRIX118.csv',convergence_ledger='CONVERGENCE118.json',current_atlas_overlay=S.name+'/ATLAS_SUPPLEMENT118.html')
rec=dict(status='PASS_BOUNDED_CONDITIONAL_DYNAMIC_EFFECTIVE_COUPLING',parent_commit=parent,parent_dag_sha256=sha(O/'DAG.json'),fresh_fixed_root_histories=0,cumulative_fixed_root_histories=96664,fresh_backups=0,compatibility_replays=0,compatibility_backups=0,figures=4,integrated_prior_sidecar_figures=4,animations=0,retained_pairs=873,original_evidence_items=2,original_evidence_union_R55_R118=121,original_obligations=121,corrected_report_artifact_accepted=109,new_corrected_artifacts=0,accepted_corrected_subclaims=100,new_accepted_subclaims=3,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=12,final_scientific_certified=0,native_subagent='NOT_RUN',counts=prev['R118_supplement']['counts'],sidecar_archive_sha256=reg['sidecar_archive_sha'],sidecar_patch_sha256=reg['sidecar_patch_sha'],remaining='L37 and Q10 partial; temporal closure unestablished.')
for f in ['REGISTRATION.json','THEORY_REGISTERED118.md','ORIGINAL_SOURCE118.json','SUMMARY118.json','TABLES118.npz','ROWS118.csv','CUMULANT118.csv','INDEPENDENT118.json','CONVERGENCE118.json','SCIENCE_OBLIGATIONS118.json','ITEM_RECONSTRUCTION118.json','ORIGINAL_OUTPUT_REPORT118.md','ITEM_CONVERGENCE118.json','QUALITY_MATRIX118.csv','PLOT_MANIFEST118.json','PLOT_INVENTORY118.csv','ORIGINAL_OUTPUT_EVIDENCE118.csv','ORIGINAL_OUTPUT_PROGRESS118.csv','PROGRESS118.json','THEORY.md','DRIFT_WATCHDOG.md','NEXT_DYNAMICS.md','ATLAS_SUPPLEMENT118.html']:rec[f+'_sha256']=sha(S/f)
dag['restore118']=rec;dump(S/'DAG.json',dag)
prov=read(O/'PROVENANCE.json');prov['restore118']=dict(rec,dag_sha256=sha(S/'DAG.json'),input_hashes=reg['source_hashes']);dump(S/'PROVENANCE.json',prov)
assert all((S/f).is_file() for f in re.findall(r'(?:href|src)="([^"]+)"',(S/'ATLAS_SUPPLEMENT118.html').read_text()))
files=[str(p.relative_to(S)) for p in sorted(S.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in ('RUN_MANIFEST118.json','PRIOR_SNAPSHOT_VERIFY118.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json','publish118.log','backup118.log')]
manifest=dict(schema='mqft_restore118_conditional_wave_run_v1',parent=parent,status='completed_scoped',command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 wave118.py; python3 independent118.py; python3 plot118.py',files={f:sha(S/f) for f in files},inputs=reg['source_hashes'],prior_raw_receipts={k:r['sha256'] for k,r in reg['raw_receipts'].items()},sidecar_manifest=reg['sidecar_manifest_sha'],sidecar_archive=reg['sidecar_archive_sha'],raw_receipts={},diagnostic_receipts={},software=dict(python=subprocess.check_output(['python3','--version'],text=True).strip()),limits=rec['remaining'],backup_policy='Dropbox only')
dump(S/'RUN_MANIFEST118.json',manifest)
dst=P/'research/restore118';ts=P/'research'/T.name
assert not dst.exists() and not ts.exists();dst.mkdir();ts.mkdir()
for f in files+['RUN_MANIFEST118.json']:
 p=dst/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/f,p)
for f in list(sm['files'])+['MANIFEST.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json']:
 p=ts/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(T/f,p)
for f in ['DAG.json','PROVENANCE.json','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS118.csv','ORIGINAL_OUTPUT_EVIDENCE118.csv','PLOT_INVENTORY118.csv','PROGRESS118.json','QUALITY_MATRIX118.csv','CONVERGENCE118.json','ITEM_RECONSTRUCTION118.json','SCIENCE_OBLIGATIONS118.json']:shutil.copy2(S/f,P/'docs'/f)
shutil.copy2(S/'THEORY.md',P/'docs/RESTORE118_THEORY.md');shutil.copy2(S/'RESULTS_KO.md',P/'docs/RESTORE118_RESULTS.md')
(P/'docs/RESTORE118_ATLAS.md').write_text('# RESTORE118 current atlas overlay\n\n[Immutable R109](../research/restore109/deliverable/index.html) · [R117 L44 canonical](../research/restore117/L44_CANONICAL117.html) · [R118 current overlay and integrated sidecar](../research/restore118/ATLAS_SUPPLEMENT118.html).\n')
git('add','research/restore118','research/'+T.name,'docs')
staged=git('diff','--cached','--name-only').splitlines();assert all(x.startswith(('research/restore118/','research/'+T.name+'/','docs/')) for x in staged)
git('diff','--cached','--check','--','research/restore118/wave118.py','research/restore118/independent118.py','research/restore118/plot118.py','research/restore118/THEORY.md','research/restore118/RESULTS_KO.md','docs/DAG.json','docs/PROVENANCE.json')
git('commit','-m','RESTORE118: conditional wave effective coupling and exact moment tower')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain')
print('LOCAL COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
bundle=S/'MQFT_RESTORE118_INCREMENTAL.git.bundle'
git('bundle','create',str(bundle),parent+'..main');git('bundle','verify',str(bundle))
pub=dict(status='PUSH_VERIFIED',commit=commit,parent=parent,remote_main=remote,tree=git('rev-parse','HEAD^{tree}'),dag_sha256=sha(S/'DAG.json'),run_manifest_sha256=sha(S/'RUN_MANIFEST118.json'),git_bundle_sha256=sha(bundle),git_bundle_scope='incremental from R117 parent; predecessor repo history required',progress_sha256=sha(S/'PROGRESS118.json'),fresh_paths=0,fresh_backups=0,figures=4,integrated_sidecar_figures=4,animations=0,cumulative_retained_pairs=873,original_union=121,accepted_corrected_subclaims=100,corrected_report_artifact_accepted=109,prior_negative_dispositions=list(negative),open_claims=4,residual_original_items=12,final_scientific_certified=0,clean_worktree=True)
dump(S/'PUBLICATION_RECEIPT.json',pub);print('PUBLISHED',json.dumps(pub),flush=True)
