# RESTORE123 results (Korean)

RESTORE69 과학적 SSOT; RESTORE122 실행 부모. 중단 전 완료된 추출·fit·forecast artifact를 확인하고 평가 및 별도 계산 검증을 재개했다. 미래 target과 적합/예측 파일은 분리했다. 240 native 이력, 66240 events, 17040 waves, 480 prefixes; development 120 histories/33120 marks, validation 120 histories/240 prefixes/720 horizon comparisons. 정확 frozen PMF 1440개, 1310720 surrogate paths,20971520 sampled marks/actions. Native 새 search 0.

## 수렴 판정

| beta index | waves | signed bias | bias geometry SE | paired log loss | loss geometry SE | MC loss SE | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| 0 | 1 | 0.033250107 | 0.024642378 | 0.000000000 | 0.000000000 | 0.000000000 | EXACT_CONTROL |
| 0 | 2 | 0.012514119 | 0.023368718 | 0.000000000 | 0.000000000 | 0.000000000 | EXACT_CONTROL |
| 0 | 4 | 0.005649635 | 0.014432177 | 0.000000000 | 0.000000000 | 0.000000000 | EXACT_CONTROL |
| 1 | 1 | -0.036580123 | 0.016306501 | 0.000000000 | 0.000000000 | 0.000000000 | EXACT_CONTROL |
| 1 | 2 | -0.004010391 | 0.008709864 | 0.004962576 | 0.042207364 | 0.003880332 | FAIL_FINITE_GATE |
| 1 | 4 | 0.000753021 | 0.006169753 | -0.000801905 | 0.155129336 | 0.007159090 | FINITE_COHORT_ONLY |
| 2 | 1 | 0.000275976 | 0.008464327 | 0.000000000 | 0.000000000 | 0.000000000 | EXACT_CONTROL |
| 2 | 2 | -0.044119644 | 0.026100231 | 0.259461130 | 0.173426480 | 0.004008700 | FAIL_FINITE_GATE |
| 2 | 4 | -0.077742195 | 0.047304752 | 0.756318831 | 0.547891549 | 0.012934068 | FAIL_FINITE_GATE |

양의 beta 2/4-wave 4조건 중 finite1, robust0. beta=log n h4는 모든 5개 크기에서 log loss 악화. 고정 비교보다 평균 편향의 크기 및 MAE 악화. beta10/3 h4의 음의 logloss 차이는 수치 및 geometry 불확실성보다 작다. 1-wave/beta0는 정확 기준이므로 개선으로 세지 않는다.

## mark 진단

| beta index | unseen at wave start | actual mean | expected mean | mean residual | block SE | observed negative | kernel negative |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | -0.193529 | -0.374079 | -0.180550 | 0.127794 | 0.568213 | 0.693548 |
| 0 | 1 | -0.105323 | -0.208467 | -0.103144 | 0.044538 | 0.529571 | 0.548856 |
| 1 | 0 | 0.691661 | 0.663412 | -0.028249 | 0.070857 | 0.112756 | 0.102347 |
| 1 | 1 | -0.092364 | -0.119319 | -0.026955 | 0.070313 | 0.520189 | 0.494139 |
| 2 | 0 | 0.830979 | 0.831420 | 0.000441 | 0.041629 | 0.057321 | 0.030759 |
| 2 | 1 | -0.033380 | 0.221692 | 0.255072 | 0.227557 | 0.478047 | 0.326119 |

이는 실제 미래 선택/상태를 열어본 사후 진단이며 예측 입력이 아니다. 높은 beta의 새 action mark 과대평가는 이후 방문 집단 가중치를 증가시킬 수 있으나 원인 식별이나 유의성 주장으로 해석하지 않았다. 4 geometry block; retrospective heldout. 한 raw candidate zero-hit를 보존하고 같은 epsilon .002 feasible-support smoothing 적용. R122의 M²-A 표본 잔차는 별도 미해결.

## 수치 검증

Native FP32 score 잔차0, 선택확률 최대 절대 차이4.885e-15. Exact one-wave mean/var 최대 1.332e-14/1.28e-14. Batch PMF TV 평균 [0.0189910888671875, 0.0252471923828125, 0.031317138671875]; 최대 [0.05712890625, 0.05859375, 0.06787109375]. 960 pools, 480 uniform controls,36 exact cases/576 words,15 convolution prefixes,15 raw prefix/endpoint readbacks,3400 scalar CDF choices,65536 constant-mark controls (TV [0.002290161132812509, 0.0020890216456537713, 0.00418995882848804]). Same-agent 별도 계산; native subagent NOT_RUN. 4 PNG/PDF pairs, 구조 검증; 독립 시각 검토 미수행.

## 결론

두 신규 scoped claims: exact heterogeneous frozen occupancy coefficient law 및 finite predictive discriminator(실패 포함). 109/121 교정 산출물 유지, 잔여12, OPEN4, prior negatives2, 원본 최종 물리 인증0. 기존 13 DAG node 증거,1 scope complete/7 scoped/5 partial 유지. 893 plot pairs /1786 paired files,113 scoped claims 예정. R124: pre-outcome first-discovery mark field, source-matched control and genuinely prospective discriminator, no tuning of failed candidate.
