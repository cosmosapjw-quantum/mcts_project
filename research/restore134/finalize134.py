"""Finalize R134 scoped release after observed atlas, recovery and review results."""
from pathlib import Path
import json,hashlib,collections
S=Path(__file__).resolve().parent;B=S.parent;O=B/'mqft_restore133_20261130'
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
a=read(S/'atlas_validation134.json');r=read(S/'RESTORE134.json');v=read(S/'REVIEW134.json');u=read(S/'UI_VALIDATION134.json');rc=read(S/'RESTORE_CANONICAL134.json')
assert all(x['status'].startswith('PASS') for x in [a,r,v,u,rc])
assert not a['failures'] and a['counts']['items']==rc['item_count']==121 and rc['coverage_matches_original_catalog']
assert sha(S/'atlas_sources134.json')==a['source_manifest_sha256']==rc['source_manifest_sha256']
assert r['replay']['status']=='PASS' and r['replay']['max_change_in_reported_residuals']==0
assert r['git']['commit']==read(S/'REGISTRATION.json')['parent']
assert sha(S/'restore134.py')==r['current_restore_utility_sha256']
counts=a['counts'];c=read(S/'CONVERGENCE134.json');d=read(S/'DAG.json');p=read(S/'PROGRESS134.json');oldc=read(O/'CONVERGENCE133.json');oldd=read(O/'DAG.json')
assert c['claims']==oldc['claims'] and c['corrected_report_artifacts_accepted']==oldc['corrected_report_artifacts_accepted']
assert d['edges']==oldd['edges'] and {n['id']:n['execution_status'] for n in d['nodes']}=={n['id']:n['execution_status'] for n in oldd['nodes']}
c.update(status='SCOPED_ARTIFACT_PHASE_CLOSED_SCIENTIFIC_STATES_RETAINED',scope='121 corrected scoped original reports canonically complete;138 retained accepted scoped claims;12 original physical obligations,4 overlapping OPEN claims and2 scoped negative dispositions retained;0 original final physical certifications.')
c['restore134_closure']={'new_scientific_claims':0,'accepted_set_changed':False,'canonical_index':'deliverable/index.html','atlas_validation':'atlas_validation134.json','restore_validation':'RESTORE134.json','independent_semantic_review':'REVIEW134.json'}
dump(S/'CONVERGENCE134.json',c)
p['release_validation_status']='PASS_SCOPED'
p['integrated_release']={'stage':134,'path':'mqft_restore134_20261130/deliverable/index.html','canonical_items':121,'canonical_figure_pairs':counts['canonical_figure_pairs'],'canonical_gifs':counts['canonical_gif_files'],'historical_R109_preserved':True}
p['R134_closure'].update({'atlas_source_files':a['source_files'],'atlas_payload_files':a['checks']['manifest_files'],'local_links':a['checks']['local_html_links'],'anchor_links':a['checks']['local_fragments'],'restored_scientific_inputs':r['scientific_inputs'],'restored_canonical_files':rc['unique_canonical_files'],'R133_restored_git_files':r['git']['tracked_files'],'R133_actual_replay':r['replay'],'independent_review_status':v['status'],'ui_status':u['status']})
dump(S/'PROGRESS134.json',p)
d['release_validation_status']='PASS_SCOPED'
d['restore134']={'parent':r['git']['commit'],'scope':c['scope'],'counts':counts,'new_native_histories':0,'cumulative_native_histories':read(O/'CLOSEOUT133.json')['native_histories'],'scoped_artifact_phase_closed':True,'physics_goal_closed':False,'automatic_next_stage':None,'atlas':'mqft_restore134_20261130/deliverable/index.html','original_statuses_unchanged':True,'validation':{f:sha(S/f) for f in ['REGISTRATION.json','THEORY.md','atlas_validation134.json','atlas_sources134.json','RESTORE134.json','RESTORE_CANONICAL134.json','REVIEW134.json','UI_VALIDATION134.json','CONVERGENCE134.json','PROGRESS134.json']},'preservation':'Actual publication and storage are bound by postcommit receipts.'}
dump(S/'DAG.json',d)
prov=read(O/'PROVENANCE.json')
prov['restore134']={'parent':r['git']['commit'],'dag_sha256':sha(S/'DAG.json'),'scientific_authority':'RESTORE69+R130_HARNESS_CORRECTION','registration_sha256':sha(S/'REGISTRATION.json'),'atlas_manifest_sha256':a['release_manifest_sha256'],'atlas_source_manifest_sha256':a['source_manifest_sha256'],'restore_receipt_sha256':sha(S/'RESTORE134.json'),'review_receipt_sha256':sha(S/'REVIEW134.json'),'native_agents':['/root/canonical_atlas','/root/restore_drill','/root/closure_review'],'new_scientific_admissions':0,'physical_goal_closed':False}
dump(S/'PROVENANCE.json',prov)
summary={'stage':'RESTORE134','status':'SCOPED_ARTIFACT_CLOSURE_VALIDATED','date_kst':'2026-11-30','parent':r['git']['commit'],'original_items':121,'corrected_scoped_artifacts':121,'retained_accepted_scoped_claims':138,'cumulative_scientific_plot_pairs':932,'paired_files':1864,'current_canonical_pairs':counts['canonical_figure_pairs'],'current_canonical_gifs':counts['canonical_gif_files'],'new_scientific_plots':0,'new_native_histories':0,'cumulative_native_histories':read(O/'CLOSEOUT133.json')['native_histories'],'nodes_with_evidence':len(d['nodes']),'node_status_counts':dict(collections.Counter(x['execution_status'].split('_')[0] for x in d['nodes'])),'original_physical_obligation_ids':[x['id'] for x in read(S/'SCIENCE_OBLIGATIONS134.json')['items']],'open_claims':[x['id'] for x in c['claims'] if x['status'].startswith('OPEN')],'negative_dispositions':list(c['negative_dispositions']),'remaining_artifact_ids':[],'next_automatic_stage':None,'original_final_physical_certifications':0,'atlas':{'payload_files':a['checks']['manifest_files'],'current_pages':a['current_page_count'],'local_links':a['checks']['local_html_links'],'anchors':a['checks']['local_fragments'],'source_files':a['source_files'],'source_bytes':a['source_bytes']},'restore':{'status':r['status'],'git_files':r['git']['tracked_files'],'git_bytes':r['git']['tracked_bytes'],'science_inputs':r['scientific_inputs'],'canonical_files':rc['unique_canonical_files'],'canonical_bytes':rc['canonical_bytes'],'replay':r['replay']},'preservation':'Actual postcommit publication, R134 extension and backup/cleanup are separately receipted.'}
dump(S/'SUMMARY134.json',summary)
(S/'RESULTS_KO.md').write_text('''# MQFT RESTORE134: 마지막 산출물 수렴

RESTORE69와 R130 하네스 교정결과를 유지하여 원래 세 ZIP·mcts_study의 **121개 교정 산출물을 하나의 정본 아틀라스로 통합했다**. 백업만으로 RESTORE133의 Git 이력·작업 트리와 지정 과학 입력을 복원하고 문서화된 수치 검증을 실행했다. 산출물 단계는 범위 내에서 종료하며, 원래 물리 가설의 미해결 의무는 보존한다.

## 최종 산출물과 집계

[정본 아틀라스](deliverable/index.html)는 기존 승인105개와 이후 명시적 승인 대체16개를 연결한다. 원전 함수 범위94개와 가이드 표지27개를 구분하고, mcts_study의60개 member·24개 핵심 문서를 보존한다. 각 항목에서 원래 질문, 교정 결과, 원문 범위와 SHA, 승인 보고서, 실제 그림·자료 및 남은 조건으로 이동할 수 있다.

| 지표 | 결과 |
|---|---:|
| 교정된 원래 산출물 | 121 / 121 |
| 남은 교정 산출물 | 0 |
| 보존된 승인 범위 주장 | 138 |
| 누적 과학 plot | 932 PNG/PDF 쌍 — 1,864개 파일 |
| 현재 정본에 선택된 그림 | 174 PNG/PDF 쌍 |
| 현재 정본 GIF | 11 |
| 이번 신규 과학 plot·claim·native history | 각각0 |
| 누적 native history | 96,936 |
| 근거가 있는 DAG 노드 | 13 / 13 |
| 노드 과학적 상태 | scope-complete1, scoped7, partial5 |
| 원래 물리적 우선 잔여 의무 | 12 |
| OPEN 주장 / 이전 제한된 반증 | 4 / 2 |
| 원래 최종 물리 인증 | 0 |

12개 의무와4개 OPEN은 중첩되며 합산하지 않는다.138개 주장은 기존 승인 원장을 보존한 수치다. 이번 통합은 기존 주장의 전면 재증명을 뜻하지 않는다. 세부 대응은 [정본 항목표](deliverable/tables/ITEMS134.json), [주장표](deliverable/tables/CLAIMS134.json), [과학적 결론과 재개 조건](SCIENTIFIC_CLOSURE_KO.md)에 있다.

## 실제 복원·재실행

백업의 R117 전체 Git bundle과 R118–R133 증분 bundle을 독립 디렉터리에 적용했다. R125에 과학 commit와 상태 교정 commit가 함께 포함되어 있음을 보존하여 bundle prerequisite와 ancestry로 검증했다. R133 commit036ab1b08c86f2a204c5550b5272e243c83777cf, tree77395647acdb0d747d76e90839eda24436aed5ad와 일치했다.

추적 파일 **7,738개·1,682,442,036바이트**의 Git blob identity와 전체 객체 검사를 통과했다. 원래 live checkout이나 네트워크 객체를 복원 입력으로 사용하지 않았다. 지정 과학 입력196개와 정본 원전·근거 파일 **1,905개·947,007,336바이트**를 백업에서 확인했다. 원전 목록의 정확한 보고서 ID 대응도121개 전체와 일치한다.

복원한 자료에서 다음 원래 명령을 실제 실행했다.

~~~bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 audit133.py
~~~

기존 수치 허용오차와 계산식을 유지했고,3,538,944개 모의 측정의 seed 재생,864개 Euclidean 행,144개 Hessian,36개 독립 구적,4,752개 위상점 및 원자료 검사를 통과했다. 비교한 정수 count와 input hash가 같고, 보고된 수치 잔차의 최대 변화는 **0**이었다. 실행 시간 metadata가 달라 새 JSON의 바이트 해시는 기존 JSON과 구별했다. [실제 복원 영수증](RESTORE134.json) · [수치 비교](RESTORE_REPLAY_COMPARISON134.json) · [실행 명령](RESTORE_COMMANDS134.json)

이는 지정 실행 근거의 복원이다. 모든 과거 중첩 ZIP을 전량 추출하거나 모든 역사적 campaign을 다시 돌린 것은 아니다. 외부 NNUE release·weights와 새 native engine build/campaign은 이 복원 검증의 대상이 아니다.

## 정본 검증과 독립 검토

아틀라스 payload1,995개 파일, 현재 페이지125개(항목121+안내4), 보존 자료 포함 HTML257개를 검사했다. 내부 링크8,568개와 anchor1,123개가 해소되었다. PNG/GIF는 실제 디코딩했고, 기존 PDF는 원래 SHA 및 파일 구조를 확인했다. 외부 URL179개의 네트워크 가용성은 별도 검증하지 않았다.

실제 native subagent가 정본 구성, 백업 복원, 의미·과학적 주장 검토를 분담했다. 독립 검토는 원래 물리 판정 조건,121개 ID,144개 주장 및 DAG 의미를 확인했으며 기존 전체 물리 연구의 새로운 동료심사로 확대하지 않는다. 부모는 Chrome에서12개 DOM·필터 검사를 실행하고5개 desktop/mobile 화면을 확인했다. [아틀라스 검증](atlas_validation134.json) · [독립 검토](REVIEW134.json) · [UI 검사](UI_VALIDATION134.json)

관찰된 구현·포장 오류는 정확한 범위에서 고쳤다. 네 R116 sidecar, 여섯 R90 bare 참조, 여섯 원전 ID annotation, R109 백업의 별도 namespace를 실제 파일에 연결했다. 원전 내용·물리 기준·수치 허용오차를 바꾸지 않았다. 환경의 Puppeteer module 경로 문제와 검토 코드의 guide-source 종류 가정을 교정하고 실패 기록도 보존했다.

## DAG, watchdog, 종료

현재 entry와 다음 자동 stage는 null이다. 과거 REPLAN-04.C entry는 보존했고,13개 노드의 과학적 상태 및13개 간선은 그대로 두었다. 현재 정본 항목을 실제 owner별로 연결했다. [DAG](DAG.json) · [진행표](PROGRESS134.json) · [watchdog](DRIFT_WATCHDOG.md)

새 데이터나 정식화가 원래 식별·극한·closure 의무를 바꿀 때 물리 연구를 다시 연다. 같은 보조 모형 sweep이나 plot 수 증가는 재개 근거가 아니다. 이 단계 이후 자동 RESTORE135 실행은 없다. 배포 commit·R134 증분 복원·백업·중복 정리의 실제 완료는 별도 postcommit 영수증에 기록한다.
''')
(S/'README.md').write_text('''# MQFT RESTORE134 final canonical release

The 121 original output obligations are canonically integrated under RESTORE69 and the immutable R130 correction. The corrected artifact phase is closed; original physical criteria and unresolved routes remain explicit.

- [Open the atlas](deliverable/index.html)
- [Korean result and evidence](RESULTS_KO.md)
- [Scientific scope and reopen conditions](SCIENTIFIC_CLOSURE_KO.md)
- [Current DAG](DAG.json)
- [Actual backup-only restoration](RESTORE134.json)
- [Restore commands and scope](RESTORE_GUIDE134.md)

From a repository checkout:

~~~bash
python3 research/restore134/verify134.py
python3 research/restore134/deliverable/verify_atlas.py
python3 -m http.server 8765 --bind 127.0.0.1 --directory research/restore134/deliverable
~~~

Then open http://127.0.0.1:8765/ in a browser. The atlas also opens directly from its index.html; catalog filtering uses embedded local data and no CDN.

The first command checks the sealed release files and explicit scope invariants. The second checks the self-contained atlas. These checks do not rerun every historical scientific experiment. The executed R133 numerical replay, immutable original audit and fresh replay receipt are preserved separately.

To repeat a backup-only drill, follow RESTORE_GUIDE134.md and select a new empty destination. After the final backup relocation the R133 base is the prior_snapshot inside the R134 snapshot. Set MQFT_RESTORE134_BASE_SNAPSHOT and MQFT_RESTORE134_DRILL_ROOT explicitly as documented. R134 extension is a separate step after restoring R133.

Publication, backup, cleanup and current-pointer identities are postcommit records, stored with the verified snapshot and stage receipts rather than embedding a self-referential commit hash in this release.
''')
(S/'NEXT_DYNAMICS.md').write_text('''# MQFT scoped artifact phase closed

No automatic next RESTORE stage. The original ZIP/mcts_study output set has a validated canonical 121-item release and a tested backup-only recovery path. Continue using this release for analysis and writing.

Reopen a physical research route for a named independent input or a demonstrated material defect:

1. L07/L17/L28/Q10/Q14/Q15/Q31: independently defined control/order/conjugate fields, correlation/clock definitions and controlled size/budget limits against crossover alternatives.
2. L37: a native admissible coarse map with autonomous closed couplings, composition and stability/relevant perturbation evidence.
3. Q06/Q19/Q20: native Hamiltonian/work/heat/reservoir calibration and independently implemented reverse protocol with physical closure.
4. Q43: independently calibrated absolute action/phase standard and phase-sensitive readout of identified native degrees of freedom.
5. MEM-CLOSURE-04: controlled multistep transfer and autonomous memory closure. Q-UTILITY-04 remains a subordinate application question under the R69 physics-first charter.

The twelve item obligations and four OPEN claims overlap. Read SCIENCE_OBLIGATIONS134.json and SCIENTIFIC_CLOSURE_KO.md for exact unchanged criteria. Existing scoped negative dispositions remain bounded. No new generic model sweep, acceptance quota or plot-count target is implied.
''')
(S/'DRIFT_WATCHDOG.md').write_text('''# RESTORE134 drift watchdog — closed within the selected scope

Objective: upgrade and reproduce the original three ZIP / mcts_study output set, then close the canonical artifact phase. Authority: immutable RESTORE69 plus R130 HARNESS_CORRECTION. Original physical criteria are preserved.

| Object | Observed issue | Impact | Minimal correction and result |
|---|---|---|---|
| Live DAG metadata | entry REPLAN-04.C and execution_update RESTORE39 remained stale | Current navigation misrepresented the final stage | entry/next_stage null, current scoped closure; old history and scientific node states preserved |
| Canonical selection | Latest files alone do not encode acceptance | Could substitute an unaccepted diagnostic |105 accepted R109 records +16 explicit accepted overrides; exact121 ID bijection validated |
| Source identities | Guide labels, sidecars, bare references and archive namespaces have distinct kinds | Generic path assumption could falsely report missing evidence | Explicit source-kind/path maps plus SHA; no fabricated source or weakened criterion |
| Restore ancestry | A stage may contain more than one Git commit | Immediate-parent assertion rejected valid R125 history | Bundle prerequisite/ancestry preserved actual two-commit segment |
| Completion semantics | Report acceptance, recovery and physical identification differ | Count-only closure could promote unmeasured physics |138 accepted scoped claims,12 obligations,4 OPEN,2 bounded negatives retained;0 physical certifications |
| UI runtime | Existing Puppeteer cache outside module lookup | Visual execution could not start | Explicit local module path,12 real DOM checks and5 rendered views |

No new scientific claim, native campaign or scientific plot was added. Actual scope ends after validated canonical output, recovery/replay, publication and verified preservation. The latter operations have separate postcommit receipts. Resolved findings are closed. Future physical routes require preserved new-input conditions; no automatic next loop.
''')
stages=[
('R1','목표·권한·출발identity 고정','REGISTRATION.json'),
('R2','원래121항목·R79조건·승인·백업구조 근거 재사용','atlas_sources134.json'),
('R3','산출물 수용·물리기준·복원·수치동일성 구분','THEORY.md'),
('R4','105+16 정본사상·source-kind 구성','THEORY.md'),
('R5','coverage 조건·equal-diagonal/scale 예 유도','THEORY.md'),
('R6','별도nativeagent의 의미·원래수용문장 검토','REVIEW134.json'),
('R7','유한행렬·위상·실제집합·파일 존재 검산','REVIEW134.json'),
('R8','새과학승격 없는 범위내종료 판정','CONVERGENCE134.json'),
('R9','정본·복원 알고리즘·identity·허용오차 계약','THEORY.md'),
('R10','고정계약과 불변근거의 코딩 인계','REGISTRATION.json'),
('C1','R133baseline·디스크·sourceidentity 확인','PRIOR_SNAPSHOT_VERIFY134.json'),
('C2','원전→보고서→그림·데이터·주장 경로','deliverable/tables/ITEMS134.json'),
('C3','acceptance기반 선택·namespace·범위 보존','atlas134.py'),
('C4','분리작업과20GiB 복원한도','RESTORE134.json'),
('C5','121page·offlinefilter·자체검증기·복원 구현','atlas_render134.py'),
('C6','hash/link/decode/복원Gitblob·관찰오류교정','atlas_validation134.json'),
('C7','복원입력의 기존수치명령 실제실행','RESTORE_AUDIT133_REPLAY.json'),
('C8','고정허용오차·정수count·잔차 비교','RESTORE_REPLAY_COMPARISON134.json'),
('C9','한차례 독립semanticreview·실제browser검사','REVIEW134.json'),
('C10','정본·재개조건·sealedrelease·백업·중복정리','Postcommit publication/backup/cleanup/closeout receipts')]
(S/'STAGE_LEDGER.md').write_text('# RESTORE134 R1–R10 / C1–C10\n\n이론의 고정 계약 뒤 코딩을 수행했다. 과학·구현 검증은 실제 산출물에 연결된다. C10 저장·증분복원·정리는 postcommit 영수증의 실제 상태로 판정한다.\n\n| 단계 | 실제 작업 | 근거 |\n|---|---|---|\n'+''.join('|'+x+'|'+y+'|'+z+'|\n' for x,y,z in stages))
(S/'CHECKPOINT.md').write_text('# RESTORE134 release checkpoint\nValidated canonical 121-item release, actual R133 backup-only recovery/replay, independent semantic review and real-browser UI check complete. No scientific admission added. Publication, R134 bundle extension, verified backup and duplicate cleanup follow in postcommit receipts. No automatic next scientific cycle.\n')
print(json.dumps({'status':'FINAL_RELEASE_CONTENT_PREPARED','items':121,'plot_pairs':932,'dag_sha256':sha(S/'DAG.json'),'review':v['status']},ensure_ascii=False))
