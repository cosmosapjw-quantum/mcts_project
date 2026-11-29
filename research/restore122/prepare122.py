from pathlib import Path
import json,csv,hashlib,html
S=Path(__file__).resolve().parent
read=lambda f:json.loads((S/f).read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def dump(f,x):(S/f).write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')
c=read('CONTROL122.json');n=read('NATIVE122.json');b=read('BONUS122.json');a=read('C9_AUDIT122.json');p=read('PLOT_MANIFEST122.json');r=read('REGISTRATION.json')
assert c['status']=='PASS_BOUNDED' and n['status']=='PASS_IMPLEMENTATION_AND_FINITE_NATIVE_IDENTITIES' and b['status']=='COMPLETED_VERIFIED_SCOPED_CONTROL' and a['status']=='PASS_SCOPED_C9'
assert p['count']==4 and p['status']=='GENERATED_STRUCTURALLY_CHECKED_AND_VISUALLY_REVIEWED'
assert (c['scaling_cases'],c['critical_cases'],c['native_sized_controls'],c['geometric_samples'],c['hitting_moment_cases'])==(144,120,15,122880,36)
assert n['counts']==dict(histories=240,events=66240,waves=17040)
assert b['counts']==dict(lanes=8,paths=8192,draws=2621440,factorization_cases=192)
assert all(sha(S/k)==h for k,h in {**a['inputs'],**a['additional_inputs']}.items())
assert sha(S/'audit122.py')==a['auditor_sha256']
for outputs in (c['outputs'],n['outputs']):
 assert all(sha(S/k)==h for k,h in outputs.items())
q=dict(stage=122,date_kst='2026-11-30',status='PASS_SCOPED_CONVERGENCE',scientific_authority='RESTORE69',execution_parent=r['parent'],
 counts=dict(exact_distributions=279,scaling_cases=144,critical_cases=120,native_sized_controls=15,hitting_moment_cases=36,
 geometric_samples=122880,geometric_waiting_draws=c['geometric_waiting_draws'],bonus_paths=8192,bonus_draws=2621440,
 reused_native_histories=240,native_events_replayed=66240,native_waves=17040,fresh_native_histories=0,cumulative_fixed_root_histories=96664,
 new_plot_pairs=4,cumulative_plot_pairs=889,cumulative_paired_files=1778,new_scoped_claims=2,accepted_scoped_claims=111,
 original_items=121,corrected_original_artifacts=109,new_corrected_original_artifacts=0,residual_original_items=12,
 original_open_claims=4,prior_negative_dispositions=2,final_original_physical_certifications=0,nodes_with_evidence=13,
 nodes_scope_complete=1,nodes_scoped_verified=7,nodes_partial=5),
 theorem=dict(model='n legal actions; initially unseen Q=0, every visited Q=q>0 fixed, score inverse beta, r=exp(beta*q); B=floor(rho*n), native singleton startup, fixed frozen-wave width',
 sequential_birth_probability='(n-k)/(n-k+r*k)',
 subcritical='0<alpha<2, r=n**alpha: K_B/n**(1-alpha/2) -> sqrt(2*rho) in probability',
 critical='alpha=2: finite random continuous-time pure birth starting at1, rate1/k at rescaled time rho',
 critical_window='theta=beta*q-2*log(n); rates exp(-theta)/k; P(K_B=1)->exp(-rho*exp(-theta))',
 supercritical='alpha>2: K_B->1 in probability',
 finite_survival='(r/(r+n-1))**(B-1), B>=1',
 budget_dependence='general first-new-action suppression scale r~n*B, not a spatial critical exponent',
 wave_bound='K_seq <= K_wave <= K_seq+w-1 under common discovery uniforms; critical convergence additionally uses rare-double-birth and singleton startup',
 diffuse_bonus='max prior <= C/n, C and c bounded, beta=O(log n): delta_n=beta*c*C*sqrt(B)/n->0; comparison rates r*exp(+/-delta_n)',
 units='Scores and beta are algorithmic score coordinates with beta*score dimensionless; no beta=1/(k_B*T), no physical hbar identification'),
 native_observables=dict(mean_discovery='sum_unseen(1-(1-p_i)**w)',variance='Exact finite multinomial pair/power-sum identity; positive-pair independent review',
 effective_ratio='State-conditional identity for unseen mass, not a free predictive closure',
 transfer_limit='Native variable/negative backup marks and concentrated priors with finite non-small bonus do not satisfy constant-positive-mark/diffuse-small-bonus assumptions in reviewed finite conditions; no universal/asymptotic no-go'),
 control_checks=c['checks'],native_checks=n['checks'],
 bonus_checks={k:b[k] for k in ('max_normalization_error','max_factorization_error','max_longdouble_error','coupling_violations')},
 independent_review=dict(status=a['status'],checks=a['checks'],scope=a['scope'],report='C9_AUDIT122.md'),
 native_groups=n['groups'],native_uncertainty=n['group_uncertainty'],
 thermal_intake=dict(report='THERMAL_SOURCE_AUDIT122.md',result='Bounded source audit found proposals for external power metrology but no preserved independent native physical energy/channel heat/reversal calibration in reviewed inputs. Remains external measurement blocker; no universal impossibility asserted.'),
 source_interpretation_repair='Q15 original 3D describes visualization; do not require physical three-dimensionality solely from that label. Original universality/physical critical claim remains unestablished.',
 accepted_claim_ids=['SCALE-ADAPTIVE-DISCOVERY-86','SCALE-NATIVE-DISCOVERY-87'],
 residual_ids=['L07','L17','L28','L37','Q06','Q10','Q14','Q15','Q19','Q20','Q31','Q43'],
 open_claim_ids=['Q-UTILITY-04','THERMO-PHYSICAL-04','MEM-CLOSURE-04','SCALE-CRITICAL-03'],
 no_go='No new strong no-go; earlier bounded negative dispositions preserved unchanged.',
 drift_watchdog='DRIFT_WATCHDOG.md',
 publication_state='Science complete; actual publication/backup/cleanup outcomes are recorded separately in post-commit receipts.',
 evidence={f:sha(S/f) for f in ['REGISTRATION.json','THEORY_REGISTERED122.md','CONTROL122.json','NATIVE122.json','BONUS122.json','C9_AUDIT122.json','REVIEW122.json','THERMAL_SOURCE_AUDIT122.json','EXTERNAL_EVIDENCE122.json','PLOT_MANIFEST122.json']})
dump('SUMMARY122.json',q)
ledger="""# RESTORE122 이론 10단계 → 코딩 10단계

과학적 SSOT는 RESTORE69이고 실행 계보는 RESTORE121 main에서 이어진다. 이론 등록 checkpoint 뒤에 production coding을 실행했다. 아래의 완료는 기록된 범위에 한정되며 원래 물리 주장 전체의 인증과 구분한다. 세 native subagent가 서로 다른 구성·원자료·독립검증 역할을 실제 수행했다.

| 단계 | 수행 내용과 실제 근거 | 판정 |
|---|---|---|
| R1 | 원래 ZIP·mcts_study, R69 정책, 121개 원산출물과 12개 잔여 의무로 목표 고정 | 완료 |
| R2 | thermal metrology 원자료와 이전 근거 재사용; 3 ZIP, 10개 주요 문서/코드 spans, 347 archive members inventory/325 text scans; Exa·SciSpace·Parallel·원문 교차확인 | 완료, 물리 계측 입력 부재는 범위 한정 blocker |
| R3 | n, K, B, q, beta, frozen wave와 singleton startup 정의; algorithmic score 단위 보존 | 완료 |
| R4 | 일정 양의 mark를 갖는 adaptive discovery 대안과 nonzero diffuse-prior bonus 구성 | 완료 |
| R5 | geometric holding times, 정확한 유한 확률, mesoscopic limit·critical window·supercritical suppression 유도 | derived |
| R6 | 실제 독립 subagent의 75,825 exact action-word controls, coupling 경계, 가정·극한 검토 | REVIEW122 완료 |
| R7 | 고정 wave critical limit의 rare-double-birth 보강, prior 조건과 entropy/occupancy 구분; strong no-go 미주장 | 교정 반영 |
| R8 | Wolfram exact rational PMF·moments·critical survival와 원문 pure-birth 구조 대조 | 교차검산 완료 |
| R9 | native quiescent wave의 novelty mean/variance, Jensen gap, effective odds·gap partition 유도 | derived, closure와 구분 |
| R10 | THEORY_REGISTERED122.md 및 REGISTRATION.json으로 계산 계약 고정, 원래 산출물 연결·다음 claim gate 명시 | 이론 checkpoint 완료 |
| C1 | 원본 hash·부모 commit·DAG·seed·279 exact cases·8,192 bonus paths 등록 | 완료 |
| C2 | R116 원본 240 histories의 byte identity와 66,240 events·17,040 frozen waves 재생 | 실제 native 기록 검증 |
| C3 | 양의 finite wave DP와 geometric holding-time sampler, native conditional moment 구현 | 실행 가능한 구현 |
| C4 | 명시한 독립 sampling streams와 8 geometry blocks×2 replicas 불확실성 구분 | 완료 |
| C5 | control122.py, bonus122.py, native122.py production 실행 및 원시 결과 저장 | 종료 코드 0 |
| C6 | 작은 n에서 DP increment slicing 및 적용 밖 mesoscopic label 교정; rendering mathtext 교정과 실패 로그 보존 | 최종 구현 검증 |
| C7 | 정규화·uniform null·exact survival·Wolfram PMF·native score/probability·moment ledger 비교 | 수치 기준 충족 |
| C8 | 279 exact distributions, 122,880 geometric samples, 8,192 bonus paths/2,621,440 draws; 4 PNG/PDF pairs | 산출 완료·시각 확인 |
| C9 | 동일 bounded review의 독립 구현검토: 50,550 action words, 80-digit CT, 702,391 native action pairs, bonus endpoint/marginal 검증 | PASS_SCOPED_C9 |
| C10 | DAG/원산출물 crosswalk/111 scoped claims/889 plot-pair inventory 통합, reproducibility manifest와 atlas 구성 | 과학·패키지 완료; Git·백업·정리의 실제 결과는 후속 receipts |

## 판정의 경계

- 원산출물 109/121의 corrected scoped acceptance를 유지한다. 이번 두 claim은 추가적인 수학·native 조건부 계산 결과이며 12개 잔여 산출물을 완료로 올리지 않는다.
- 생산 실행과 독립 검토의 coverage를 합쳐 동일 계산을 두 번 한 것으로 세지 않는다. bonus 매 draw coupling은 producer evidence이고 C9는 저장 endpoint 전체와 exact marginals를 별도로 점검했다.
- 새로운 native search는 0회다. 240개 과거 native history 재생과 소프트웨어 모형 sampling을 누적 native search에 더하지 않는다.
- Git push 결과는 PUBLICATION_RECEIPT.json, 백업 결과는 BACKUP_RECEIPT.json, 허용된 중복 삭제는 CLEANUP_RECEIPT.json이 권위를 가진다. 이 세 파일은 자신을 포함하는 commit의 hash를 주장하지 않도록 게시 이후에 기록된다.
"""
(S/'STAGE_LEDGER.md').write_text(ledger)
intro="""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>MQFT RESTORE122 — Adaptive discovery</title>
<style>body{font:16px/1.65 system-ui,sans-serif;color:#152b42;background:#f4f7fb;margin:0}main{max-width:1200px;margin:auto;padding:38px 24px}h1{font-size:2rem;line-height:1.2}h2{margin-top:2.3rem}p{max-width:95ch}a{color:#125c9c}header,.card{background:white;border:1px solid #dce5ee;border-radius:12px;padding:24px;margin:20px 0}.badge{font-size:.88rem;color:#3a536c}table{border-collapse:collapse;width:100%;background:#fff}th,td{border-bottom:1px solid #dce5ee;padding:10px;text-align:left;vertical-align:top}img{width:100%;height:auto}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:18px}.stat{padding:20px;background:#e6eef7;border-radius:9px}.stat b{font-size:1.65rem;display:block}code{overflow-wrap:anywhere}footer{margin:40px 0;color:#425b70}.scope{border-left:4px solid #ad6d1b;padding-left:15px}</style>
<main><header><div class="badge">MQFT · 2026-11-30 KST · CONVERGENCE · RESTORE69 scientific SSOT</div><h1>RESTORE122: 적응적 발견 과정의 임계 스케일과 native 적용 조건</h1><p>일정 양의 mark를 가정한 적응적 발견 모형을 유도하고 정확한 유한 분포를 재산출했다. 실제 native 기록에는 별도의 조건부 발견량 공식을 적용해 모형의 가정이 성립하는 범위를 확인했다.</p><p class="scope">새 결과는 원래 ZIP·mcts_study 산출물의 업그레이드를 위한 중간 성과다. native 공간 임계성, 물리적 온도·열·작용의 식별을 완료한 것으로 해석하지 않는다.</p><p><a href="RESULTS_KO.md">상세 결과</a> · <a href="THEORY.md">정의와 유도</a> · <a href="STAGE_LEDGER.md">20단계 기록</a> · <a href="DAG.json">갱신 DAG</a> · <a href="NEXT_DYNAMICS.md">다음 연구</a></p></header>
<div class="grid"><div class="stat"><b>111</b>범위가 명시된 세부 성과 · +2</div><div class="stat"><b>889 pairs</b>누적 PNG/PDF 그림 · +4</div><div class="stat"><b>109 / 121</b>교정된 원산출물 · 변화 없음</div><div class="stat"><b>12 residual</b>잔여 원산출물 · 4 OPEN claims</div></div>
<h2>판정과 데이터</h2><table><tr><th>층위</th><th>이번 산출</th><th>범위</th></tr><tr><td>Derived</td><td>r=exp(beta q)=n^alpha; B=rho n. alpha&lt;2의 mesoscopic growth, alpha=2의 finite random pure birth, alpha&gt;2의 suppression.</td><td>q&gt;0 일정 mark, singleton startup, 고정 wave width. beta는 score 좌표.</td></tr><tr><td>Numerically checked</td><td>279 exact PMFs, 36 hitting-moment cases, 122,880 holding-time samples; 8,192 diffuse-bonus paths.</td><td>유한 크기 보정과 큰 bonus residual을 보존.</td></tr><tr><td>Implementation-verified native</td><td>240 과거 histories, 66,240 events, 17,040 waves; 조건부 novelty mean/variance와 martingale.</td><td>새 native search 0. 가변·음수 marks와 concentrated prior 때문에 단순 모형의 자동 이식 불가.</td></tr><tr><td>Unresolved / blocked</td><td>원래 임계·RG·물리 thermal/action claim.</td><td>물리 계측과 reversal 자료는 조사된 입력에서 부재. 전역 불가능성 주장이 아님.</td></tr></table>
<p><a href="SUMMARY122.json">정량 요약</a> · <a href="C9_AUDIT122.md">독립 검증</a> · <a href="THERMAL_SOURCE_AUDIT122.md">원자료 계측 점검</a> · <a href="DRIFT_WATCHDOG.md">Drift watchdog</a> · <a href="EXTERNAL_EVIDENCE122.json">문헌·CAS 근거</a></p>
<h2>재산출한 그림</h2>
"""
captions={
'adaptive_discovery_scaling':('발견 수의 유한 크기와 점근 스케일','정확한 wave DP와 독립 geometric sampling. alpha=0.5의 느린 유한 크기 보정을 숨기지 않는다. 표본 error bar는 2 SE.'),
'discovery_critical_window':('정의한 critical window의 분포 수렴','theta=beta q−2 log n, B=n. singleton startup을 고정한 모형의 limit이며 공간 임계 지수 fitting이 아니다.'),
'diffuse_bonus_control':('0이 아닌 diffuse-prior bonus의 구성적 비교','8,192 categorical paths에서 2,621,440 draws의 discovery coupling을 확인했다. 유한 n의 delta가 아직 작지 않아 c=0 결과와 차이가 남는다.'),
'native_discovery_transfer':('실제 native 기록으로 본 적용 조건','8 geometry blocks, 각 2 replicas. 대부분 1 SE, martingale panel은 pointwise t7 95% interval. state-dependent q_eff는 항등식이며 독립 예측 closure가 아니다.')}
body=[]
for f in p['figures']:
 title,cap=captions[f['figure']]
 body.append('<section class="card"><h3>'+html.escape(title)+'</h3><img src="plots/'+f['figure']+'.png" alt="'+html.escape(title)+'"><p>'+html.escape(cap)+'</p><p>원산출물 연결: '+', '.join(f['items'])+' · <a href="plots/'+f['figure']+'.pdf">PDF</a></p></section>')
tail="""<h2>원래 산출물과 다음 결정</h2><p>L07·L17·L28·Q14·Q15·Q31에 새로운 discovery 근거를 연결한다. Q15의 ‘3D’는 원자료에서 시각화 방식이며 그것만으로 물리 공간 차원을 요구하지 않는다. thermal/action 항목 Q06·Q19·Q20·Q43은 계측 입력의 조건을 갱신한다. L37·Q10의 autonomous closure 의무도 유지한다.</p><p>다음 RESTORE123은 heterogeneous return과 prior를 포함하는 발견량 예측을 고정된 검증 분할에서 심사한다. 같은 상태에서 읽어낸 q_eff 항등식이나 같은 finite-size scan을 새 예측으로 세지 않는다.</p><p><a href="CONVERGENCE122.json">Claim ledger</a> · <a href="SCIENCE_OBLIGATIONS122.json">12개 잔여 의무</a> · <a href="ORIGINAL_OUTPUT_PROGRESS122.csv">121개 원산출물 진행</a> · <a href="PLOT_INVENTORY122.csv">889개 그림 목록</a> · <a href="RUN_MANIFEST122.json">재현 manifest</a></p><footer>원래 R109 통합 atlas와 R117 L44 canonical은 보존되며 저장소의 docs/RESTORE122_ATLAS.md에서 연결된다. 이 페이지의 수학·계산 성과와 물리적 식별의 남은 의무를 분리해 읽어야 한다.</footer></main></html>"""
(S/'ATLAS_SUPPLEMENT122.html').write_text(intro+''.join(body)+tail)
with (S/'CHECKPOINT.md').open('a') as f:f.write('\nProduction control/native/bonus execution and bounded independent C9 review complete. All four scientific plot pairs visually reviewed. Root integration underway; publication, backup and cleanup remain receipt-gated. No original final physical certification added.\n')
print(json.dumps(dict(status='SCIENCE_DOCUMENTS_PREPARED',summary_sha=sha(S/'SUMMARY122.json'),atlas_sha=sha(S/'ATLAS_SUPPLEMENT122.html'),counts=q['counts'])))
