"""Seal and publish the validated RESTORE134 canonical closure."""
from pathlib import Path
import json,hashlib,subprocess,shutil,platform
S=Path(__file__).resolve().parent;B=S.parent;O=B/'mqft_restore133_20261130';P=B/'mqft_restore39_20261125/repo'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False)+'\n')
def git(*a):return subprocess.check_output(['git','-C',str(P),*a],text=True).strip()
reg=read(S/'REGISTRATION.json');parent=reg['parent']
assert git('rev-parse','HEAD')==parent==git('ls-remote','origin','refs/heads/main').split()[0] and not git('status','--porcelain')
assert sha(O/'DAG.json')==reg['parent_dag_sha']==sha(P/'docs/DAG.json')
assert sha(S/'THEORY.md')==reg['contract_sha'] and sha(S/'HARNESS_CORRECTION.md')==reg['harness_sha']
for f,h in reg['authority_hashes'].items():assert sha(S/f)==h==sha(B/'mqft_restore69_20261126'/f)
for f,h in reg['source_hashes'].items():assert sha(B/f)==h
for f in ['atlas_validation134.json','RESTORE134.json','RESTORE_CANONICAL134.json','REVIEW134.json','UI_VALIDATION134.json']:assert read(S/f)['status'].startswith('PASS'),f
assert read(S/'DAG.json')['release_validation_status']=='PASS_SCOPED'
excluded={'RUN_MANIFEST134.json','PUBLICATION_RECEIPT.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json','CLOSEOUT134.json','RELEASE_VERIFY134.json','RESTORE_EXTENSION134.json','RESTORE_RELEASE_GIT_BLOBS134.json','CURRENT_RESEARCH_PLAN_before.md','publish134.log','backup134.log','closeout134.log','restore_extension134.log'}
files=[str(p.relative_to(S)) for p in sorted(S.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in excluded and not p.name.endswith(('.bundle','.part','.tmp','.tmp134'))]
assert not any(p.is_symlink() for p in S.rglob('*'))
manifest={'schema':'mqft_final_canonical_closure134_v1','parent':parent,'status':'COMPLETED_SCOPED_ARTIFACTS_AND_BACKUP_ONLY_R133_REPLAY','commands':['python3 atlas134.py','python3 atlas_render134.py','python3 atlas_seal134.py','python3 deliverable/verify_atlas.py','python3 restore_preverify134.py','python3 restore134.py core (diagnosed R125 ancestry assertion repaired; resumed with core-resume)','python3 restore134.py assets atlas_sources134.json','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 audit133.py (inside restored R133)','python3 closure_review134.py; python3 closure_review_surface134.py; python3 closure_review_finish134.py','MQFT_PUPPETEER_MODULE=<existing local module> node ui_check134.cjs','python3 finalize134.py'],'files':{f:sha(S/f) for f in files},'inputs':reg['source_hashes'],'authority_hashes':reg['authority_hashes'],'atlas_source_manifest_sha256':sha(S/'atlas_sources134.json'),'scientific_status':'Existing scientific ledger retained; no new claim, physical certification, native history or scientific plot.','identity_types':['BYTE_IDENTITY for immutable sources/restored evidence','Git object identity for recovered commits/tree/blobs','NUMERICAL_IDENTITY and exact counts for R133 replay','SEMANTIC_IDENTITY for canonical coverage and preserved original criteria'],'software':{'python':platform.python_version(),'git':git('--version')},'independence':'Three actual native subagent tasks; bounded semantic reviewer separate from atlas/recovery constructors. Parent performed browser inspection.','postcommit_operations':'PUBLICATION_RECEIPT, R134 restore extension, RELEASE_VERIFY, BACKUP_RECEIPT, CLEANUP_RECEIPT and CLOSEOUT are separate actual receipts.'}
dump(S/'RUN_MANIFEST134.json',manifest)
dst=P/'research/restore134';assert not dst.exists();dst.mkdir()
for rel in files+['RUN_MANIFEST134.json']:
 target=dst/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(S/rel,target)
docs=['DAG.json','PROVENANCE.json','HARNESS_CORRECTION.md','NEXT_DYNAMICS.md','DRIFT_WATCHDOG.md','STAGE_LEDGER.md','ORIGINAL_OUTPUT_PROGRESS134.csv','ORIGINAL_OUTPUT_EVIDENCE134.csv','PLOT_INVENTORY134.csv','PROGRESS134.json','QUALITY_MATRIX134.csv','CONVERGENCE134.json','SCIENCE_OBLIGATIONS134.json']
for f in docs:shutil.copy2(S/f,P/'docs'/f)
for f,target in [('THEORY.md','RESTORE134_THEORY.md'),('RESULTS_KO.md','RESTORE134_RESULTS.md'),('SCIENTIFIC_CLOSURE_KO.md','RESTORE134_SCIENTIFIC_CLOSURE.md')]:shutil.copy2(S/f,P/'docs'/target)
(P/'docs/RESTORE134_ATLAS.md').write_text('# MQFT final canonical output release\n\n[Open current atlas](../research/restore134/deliverable/index.html) · [121 item table](../research/restore134/deliverable/tables/ITEMS134.json) · [Results](RESTORE134_RESULTS.md) · [Scientific scope and reopen conditions](RESTORE134_SCIENTIFIC_CLOSURE.md) · [Restore evidence](../research/restore134/RESTORE134.json)\n\n121 corrected original artifacts;138 retained scoped claims;932 cumulative scientific plot pairs;174 current canonical pairs and11 GIFs. Original physical obligations12 and overlapping OPEN claims4 remain; final physical certifications0. Current artifact phase closed, no automatic next stage.\n')
readme=P/'README.md';text=readme.read_text()
old='Research-only migration of the original MQFT / mcts_study project, RESTORE58 (grouped Layer A/Q physics; explicit evaluator identity).'
assert old in text
text=text.replace(old,'Research package and canonical output reconstruction of the original MQFT / mcts_study project, through RESTORE134.',1)
marker='## Scope and evidence'
assert marker in text
section='''## Final canonical output release — RESTORE134

The121 original output obligations are integrated in the [canonical atlas](research/restore134/deliverable/index.html), with exact source/report/figure provenance. The corrected artifact phase is closed. Original physical hypotheses retain their criteria and open obligations.

- [Results and verification](research/restore134/RESULTS_KO.md)
- [Scientific closure and reopen conditions](research/restore134/SCIENTIFIC_CLOSURE_KO.md)
- [Actual backup-only recovery and numerical replay](research/restore134/RESTORE134.json)
- [Reproduction and viewing commands](research/restore134/README.md)

121 corrected artifacts;138 retained accepted scoped claims;932 cumulative plot pairs.13 nodes retain evidence:1 complete within scope,7 scoped,5 partial.12 physical obligations and4 overlapping OPEN claims remain;0 final original physical certifications. No automatic next cycle.

'''
text=text.replace(marker,section.replace('The121','The 121')+marker,1);readme.write_text(text)
git('add','research/restore134','docs','README.md')
changed=git('diff','--cached','--name-only').splitlines()
assert changed and all(x=='README.md' or x.startswith(('research/restore134/','docs/')) for x in changed)
assert all(sha(dst/f)==h for f,h in manifest['files'].items())
git('diff','--cached','--check','--','README.md','docs/DAG.json','research/restore134/RESULTS_KO.md','research/restore134/THEORY.md','research/restore134/README.md')
git('commit','-m','RESTORE134: close original-output atlas and verify backup recovery')
commit=git('rev-parse','HEAD');assert git('rev-parse','HEAD^')==parent and not git('status','--porcelain')
print('LOCAL_COMMIT',commit,flush=True)
git('push','origin','main');remote=git('ls-remote','origin','refs/heads/main').split()[0];assert remote==commit
bundle=S/'MQFT_RESTORE134_INCREMENTAL.git.bundle'
git('bundle','create',str(bundle),parent+'..main');git('bundle','verify',str(bundle))
verification=subprocess.run(['python3',str(dst/'verify134.py')],capture_output=True,text=True)
assert verification.returncode==0,(verification.stdout,verification.stderr)
rv=json.loads(verification.stdout);assert rv['status']=='PASS';dump(S/'RELEASE_VERIFY134.json',rv)
pub={'status':'PUSH_VERIFIED','commit':commit,'parent':parent,'tree':git('rev-parse','HEAD^{tree}'),'remote_main':remote,'clean_worktree':True,'dag_sha256':sha(S/'DAG.json'),'run_manifest_sha256':sha(S/'RUN_MANIFEST134.json'),'progress_sha256':sha(S/'PROGRESS134.json'),'git_bundle_sha256':sha(bundle),'git_bundle_bytes':bundle.stat().st_size,'git_bundle_scope':'incremental from exact R133 parent','prior_verification_sha256':sha(S/'PRIOR_SNAPSHOT_VERIFY134.json'),'release_verified_files':rv['files_hashed'],'files_changed':len(changed),'accepted_corrected_artifacts':121,'accepted_scoped_claims':138,'cumulative_plot_pairs':932,'new_scientific_claims':0,'new_plot_pairs':0,'new_native_histories':0,'next_stage':None,'original_physical_certifications':0,'backup':'not yet run; separate actual receipt'}
dump(S/'PUBLICATION_RECEIPT.json',pub)
print('PUBLISHED',json.dumps(pub),flush=True)
