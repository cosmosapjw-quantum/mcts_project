from pathlib import Path
import json, csv, hashlib, zipfile, datetime, os, copy
S=Path.cwd(); P=S.parent/'mqft_restore116_20261129'; A=S.parent/'mqft_restore69_20261126'
B=Path('/home/cosmosapjw/Dropbox/personal_projects/mqft_backups')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
load=lambda p:json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
reg=load(S/'REGISTRATION.json'); summ=load(S/'SUMMARY.json'); ind=load(S/'INDEPENDENT.json'); plots=load(S/'PLOT_MANIFEST.json')
assert sha(P/'DAG.json')==reg['parent_dag_sha']
for f,h in reg['authority_hashes'].items():
    assert sha(A/f)==sha(P/f)==h,(f,'authority drift')
assert sha(S/'THEORY_REGISTERED.md')==reg['theory_sha']
assert sha(S/'L37_SOURCE.txt')==reg['L37']['excerpt_sha']
assert summ['status']=='PASS_BOUNDED' and ind['status']=='PASS'
assert summ['histories']==80 and summ['rows']==3488 and sum(summ['selected_waves'].values())==872
assert summ['max_hybrid_tv1']<=.01 and summ['max_hybrid_tv5']<=.05
assert ind['comparison_cases']==960 and ind['max_tv_disagreement']<1e-12
for p in plots:
    assert sha(S/p['png'])==p['png_sha'] and sha(S/p['pdf'])==p['pdf_sha']
with (P/'PLOT_INVENTORY116.csv').open() as f:
    reader=csv.DictReader(f); fields=reader.fieldnames; old=list(reader)
assert len(old)==861 and len({r['png_sha'] for r in old})==861
new=[{'stage':S.name,'plot':str(Path(p['png']).with_suffix('')),'png_sha':p['png_sha'],'pdf_sha':p['pdf_sha'],'png_bytes':(S/p['png']).stat().st_size,'pdf_bytes':(S/p['pdf']).stat().st_size} for p in plots]
assert len({r['png_sha'] for r in old+new})==865
with (S/'PLOT_INVENTORY_OVERLAY.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(old+new)
d=load(P/'DAG.json'); node=next(n for n in d['nodes'] if n['id']=='REPLAN-04.R')
key='r116_l37_cumulant_sidecar'
entry={'artifact':S.name+'/{THEORY_PROOF.md,RESULTS_KO.md,SUMMARY.json,INDEPENDENT.json,PLOT_MANIFEST.json,STAGE_LEDGER.md,DRIFT_WATCHDOG.md}', 'original_items':['L37'], 'acceptance_change':False,'status':'PASS_BOUNDED_CONDITIONAL_COARSE_LAW_ONLY','evidence':{'histories':80,'distinct_seed_streams':16,'reused_backups':17440,'new_native_searches':0,'waves':872,'scale_rows':3488,'scalar_comparisons':960,'new_plot_pairs':4},'remaining':'Autonomous marked-state kernel, predictive closure and physical RG fixed point unresolved. Independent agent review not performed.'}
patch={'base_dag_sha256':reg['parent_dag_sha'],'node_id':node['id'],'add_field':key,'value':entry,'precondition_execution_status':node['execution_status'],'canonical_application':'DEFERRED_CONCURRENT_RESTORE117; rebase add-only patch onto verified successor; reject conflicting key; do not replace successor DAG with overlay'}
write(S/'DAG_PATCH.json',patch)
assert key not in node
node[key]=entry
d['sidecar_overlay']={'base_sha256':reg['parent_dag_sha'],'canonical':False,'patch':'DAG_PATCH.json','plot_inventory':'PLOT_INVENTORY_OVERLAY.csv'}
write(S/'DAG_OVERLAY.json',d)
assert len(d['nodes'])==13 and len(d['edges'])==13
(S/'THEORY_PROOF.md').write_text("""# Bounded L37 conditional effective coupling
Authority and scope: see THEORY_REGISTERED.md and REGISTRATION.json. For finite nonempty legal block B, tilted expectation under weights exp(t z_i) gives K'=mean_t, K''=Var_t, K'''=central moment 3, K''''=central moment 4 minus 3 Var_t^2. The range R is invariant under tilt. Var_t<=R^2/4, |central moment 3|<=R Var_t, central moment 4<=R^2 Var_t and 3 Var_t^2<=3 R^4/16. Thus |K''''|<=R^4/4. Taylor's theorem on [0,1] yields absolute remainder bounds R^2/8,R^3/24,R^4/96 for orders 1,2,3. Jensen gives K(1)>=K'(0). The legal count m_B is part of the exact weight m_B exp(K_B(1)); exclude empty blocks. All logits dimensionless and beta is a selection control, not calibrated physical inverse temperature.
For two normalized positive laws with log-weight perturbation delta, their likelihood ratio r has mean 1 under the denominator law and lies in [a,b], b/a=exp(osc(delta)). The convex chord bounds TV=E|r-1|/2 by (1-a)(b-1)/(b-a). Maximizing at a=exp(-osc(delta)/2), b=exp(osc(delta)/2) gives tanh(osc(delta)/4). Equal laws handle the zero-range case. Thus if each block remainder is <=2 atanh(epsilon), TV<=epsilon. Choose the lowest certified order or exact fallback. Constant shifts cancel in normalization; singleton exact; zero beta and zero source field uniform on legal actions. Exact nested pushforwards contract TV; sequential error accumulation is conditional on per-step kernel accuracy and is not established for adaptive MCTS here.
Literature context: Cohen and Fausti, Hyperbolic contractivity and the Hilbert metric on probability measures, https://arxiv.org/abs/2309.02413 (sharp TV bound); Hoeffding 1963 https://doi.org/10.1080/01621459.1963.10500830 (bounded-variable concentration context). The elementary cumulant and chord proof above is self-contained. Bernoulli fourth derivative checked separately by Wolfram. Not a claim of new general theorem.
""")
(S/'RESULTS_KO.md').write_text("""# RESTORE116 L37 수렴 보충
원본 L37 plot_fixed_point_analysis를 위한 조건부 유효 결합의 오차 인증. 기존 R116 80 histories(16 seed streams), 17440 backups, 872 선택 시점, 3488 wave-scale rows 재분석. 신규 native search 0. 710 synthetic cases, 960 별도 scalar 계산 대조. 최대 native 확률 TV 2.82691e-15, nested projection TV 8.95117e-16, exact coarse TV 3.37837e-15, 상계 초과 8.85661e-16(roundoff), 별도 구현 TV 차이 2.18575e-15. epsilon=.01/.05에서 최대 hybrid TV .002745643/.006860453. L21 beta index1 b2 fixed-order mean TV .183469/.101169/.244988; 3차가 오히려 악화. 같은 조건 hybrid mean TV .000199942, exact fallback fraction .283466. L21 beta index1 b16 exact fallback fraction 약 .7396. Means are history-weighted; waves sharing seed/control are not IID. 정확한 fallback을 포함한 계산비용 우위는 미측정. L37 원래 수용 기준은 미달. 4개 PNG/PDF 쌍, 기존 861 대비 overlay 865. PNG 구조 및 PDF header, 해시 확인; 독립 시각 점검 미수행.
다음 단계: R110-113의 기존 memory/marked-state 증거와 연결하여 이 조건부 coarse law를 실제 다음 wave의 조건부 kernel 예측에 사용한다. Seed-group holdout, 동일 coarse state에서 다음 법칙의 collision 및 TV를 비교하고 exact mixture 및 cumulant 후보를 matched 조건으로 비교한다. 시간 합성 경계는 명시적 per-step error를 갖는 경우에만 적용. 이 결과로 물리적 RG 고정점이나 critical exponent를 인정하지 않는다. RESTORE117 양자 phase/clock 작업과 비중복. 완료된 successor DAG에 add-only patch 및 inventory를 병합할 때 전임 기준을 재확인한다.
""")
(S/'STAGE_LEDGER.md').write_text("""# R1–R10 / C1–C10 scoped cycle
| Stage | Executed evidence | Decision |
|---|---|---|
| R1 | Registered L37, R69 authority, R116 parent | bounded scope |
| R2 | R98/R105/R116 evidence and original L37 lines 148–232; Cohen/Fausti and Hoeffding primary source context via Exa/Parallel/SciSpace | prior results retained |
| R3 | Legal support, multiplicity, dimensionless native logits | no physical beta identification |
| R4 | Three cumulant truncations and exact fallback | candidates fixed before data |
| R5 | Tilted-cumulant Taylor remainder and sharp likelihood-ratio TV derivation | derived |
| R6 | Adversarial self-check: singleton, shifts, wide range, nonmonotonic order | same-agent only |
| R7 | Wolfram Bernoulli fourth derivative; 710 synthetic controls | checked within scope |
| R8 | Fixed high-order error can worsen; hybrid guarantee | no autonomous RG |
| R9 | Computational threshold 2 atanh(epsilon), stable exact fallback | executable contract |
| R10 | Pre-execution registered theory and final proof | preserve evidence and limits |
| C1 | R116 actual frozen native p and exact grouped law as baseline | no new search |
| C2 | Receipt SHA/size and event chronology, actual score-to-logit mapping | 80 histories |
| C3 | Stable logsumexp, dyadic clipped blocks, moments/range certification | exact + hybrid |
| C4 | Registered L13/21, fixed cores, waves, budgets and isolation | no posthoc tuning |
| C5 | run.py, independent.py, plot.py | runnable |
| C6 | Actual main execution exit zero, compile, synthetic tests | bounded verification |
| C7 | Native p, direct grouping, nested projection comparisons | roundoff agreement |
| C8 | 3488 rows, eps .01/.05, observed remainder and TV | no performance/continuum claim |
| C9 | 960 alternate scalar checks; plot manifest path bug repaired | same-agent, no native reviewer |
| C10 | Add-only DAG overlay and plot inventory; verified Dropbox archive and cleanup receipt | canonical merge deferred |
""")
(S/'DRIFT_WATCHDOG.md').write_text("""# Drift watchdog
R69 seven authority files verified against R116 and registration byte hashes. Original L37 source member and exact span verified against authenticated R116 excerpt; original archive hashes inherited, not independently reread. Target is original upgraded RG fixed-point figure, not stand-alone numerical sophistication. Current bounded result is a precursor to autonomous coarse closure; original L37 acceptance remains partial. No novel game, native searches, training, new physical calibration or speed certification. No artificial promotion of nodes or original corrected outputs. No rerun of unrelated old scans. Isolated because concurrent RESTORE117 has already reserved canonical path. Native independent subagent unavailable; distinct scalar computation is not independent researcher review. Parent raw backups remain necessary for reproducibility. No shared repo/main or canonical pointers mutated. Next action addresses actual predictive conditional closure and preserves negative dispositions.
""")
(S/'RESTORE.md').write_text("""Restore the sidecar alongside mqft_restore116_20261129, using the verified R116 snapshot chain (manifest SHA a64f722ca10aef0444ad872f41c91fe2d225a11eecd19ae2c5759c180cf9c622; it may be nested as successor prior_snapshot). Parent DAG SHA is in REGISTRATION.json. RAW_RECEIPTS.json binds historical source traces; those bytes are not duplicated here. Replay run.py, independent.py, plot.py from sidecar using original data layout. DAG_OVERLAY.json is a historical overlay, not canonical; apply DAG_PATCH.json add-only to latest verified successor only after checking key conflict and acceptance invariants. Never overwrite successor with this historical copy.
""")
# Record output integrity, then store a single delta archive.
files=sorted(p for p in S.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in {'MANIFEST.json','BACKUP_RECEIPT.json','CLEANUP_RECEIPT.json'})
manifest={'stage':S.name,'parent_dag_sha256':reg['parent_dag_sha'],'parent_snapshot_manifest_sha256':'a64f722ca10aef0444ad872f41c91fe2d225a11eecd19ae2c5759c180cf9c622','files':{str(p.relative_to(S)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in files},'plot_pairs_overlay':865,'canonical_merge':'deferred','original_acceptance_change':False}
write(S/'MANIFEST.json',manifest)
target=B/'MQFT_R116_L37_CUMULANT_SIDECAR_20261129.zip'
assert not target.exists(), 'backup exists: do not overwrite'
tmp=B/(target.name+'.tmp.'+str(os.getpid()))
with zipfile.ZipFile(tmp,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in files+[S/'MANIFEST.json']:z.write(p,str(p.relative_to(S)))
with zipfile.ZipFile(tmp) as z:
    assert z.testzip() is None
    assert len(z.namelist())==len(files)+1
    for name,meta in manifest['files'].items():
        data=z.read(name);assert len(data)==meta['bytes'] and hashlib.sha256(data).hexdigest()==meta['sha256']
    assert z.read('MANIFEST.json')==(S/'MANIFEST.json').read_bytes()
digest=sha(tmp)
# Atomic no-overwrite publication.
os.link(tmp,target);tmp.unlink()
assert sha(target)==digest
receipt={'status':'PASS_VERIFIED_DELTA','path':str(target),'sha256':digest,'bytes':target.stat().st_size,'entries':len(files)+1,'all_member_hashes_verified':True,'parent_snapshot_required':True,'cloud_sync':'not separately verified','full_restore_drill':'not run','time':datetime.datetime.now(datetime.timezone.utc).isoformat()}
write(S/'BACKUP_RECEIPT.json',receipt)
# Cleanup only byte-identical prior sidecar archives (none expected), no historical snapshot deletion.
candidates=sorted(set(S.parent.glob('*L37*CUMULANT*zip'))|set(B.glob('*L37*CUMULANT*zip')))
removed=[];preserved=[]
for p in candidates:
    if p==target:continue
    if p.is_file() and sha(p)==digest:
        p.unlink();removed.append(str(p))
    else:preserved.append(str(p))
write(S/'CLEANUP_RECEIPT.json',{'status':'PASS_SCOPE_LIMITED','verified_target':str(target),'removed_exact_duplicate_archives':removed,'preserved_nonidentical':preserved,'parent_snapshot':'retained; required by lineage','other_history':'untouched'})
print('BACKUP',json.dumps(receipt))
print('CLEANUP', (S/'CLEANUP_RECEIPT.json').read_text())
print('DAG_OVERLAY_SHA',sha(S/'DAG_OVERLAY.json'),'PATCH_SHA',sha(S/'DAG_PATCH.json'))
print('OFFICIAL_POINTER', (S.parent/'CURRENT_RESEARCH_PLAN.md').read_text().splitlines()[0])
