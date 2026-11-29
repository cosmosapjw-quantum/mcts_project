# MQFT RESTORE122 연구 결과 — adaptive discovery 수렴과 native 이전 조건

기준일: 2026-11-30 KST. 과학적 SSOT는 RESTORE69이며, 실행 부모는 RESTORE121의 main `29d2eea8976ff47b4d17efd6d184a44881ca5573`이다.

이번 단계에서는 **새 action을 방문하면 그 action의 선택 가중치가 바뀌는 피드백의 수렴 법칙**을 유도하고 계산했다. 동일한 양의 backup mark를 주는 명시적 제어모형에서 발견 action 수의 경계는 \(\beta q\simeq2\log n\)에 놓이며, 임계 창의 확률분포까지 계산할 수 있었다. 이어 실제 native 240개 이력을 다시 읽어 이 결과의 이전 조건을 검사했는데, 실제 mark의 이질성과 집중된 prior 때문에 제어모형을 native의 임계이론으로 그대로 사용할 수 없다는 점이 수치적으로 드러났다.

이론 R1–R10과 구현·과학 검증 C1–C9의 근거를 이 C10 인계문서에 모았다. 최종 독립 구현 검토는 **PASS_SCOPED_C9**이다. 아래 누적 수치는 이번 결과를 통합했을 때의 연구 집계이며, 커밋·게시·백업·정리의 성공 여부는 이후 생성되는 각각의 실제 영수증으로 판정한다. 이 문서는 아직 생성되지 않은 게시·백업 성공을 주장하지 않는다.

## 1. 원래 목표와 이번 단계의 위치

원래 ZIP과 `mcts_study`가 요구한 121개 산출물, 그중 109개 corrected scoped artifact의 승인과 12개 잔여 의무를 유지했다. 이번 결과는 원래 critical/scaling 관련 L07, L17, L28, Q14, Q15, Q31에 연결된다. discovery 수를 공간 상관길이, 양자 에너지 간격 또는 물리적 온도로 바꾸어 부르지 않았다.

R121의 다음 지시대로 물리적 열역학 입력부터 확인했다. [THERMAL_SOURCE_AUDIT122.md](THERMAL_SOURCE_AUDIT122.md)와 그 JSON은 세 원본 ZIP 및 관련 study 문서에서 다음을 구분한다.

- 원본 thermodynamics/변동정리 코드의 \(-\log\) policy, Q-value, entropy, visit 수로부터 정의한 에너지·온도·열 proxy.
- Gaussian fallback, forward work에 잡음을 더한 reverse, 시간을 네 구간으로 나눈 cycle 표시.
- RAPL·power meter·NVML을 쓰자는 실제 연구 제안.
- 독립적으로 교정된 물리적 계·controller energy, reservoir별 열 교환, 실제 forward/reverse protocol의 측정 데이터.

검토한 입력에는 마지막 종류의 데이터가 없었다. RAPL 예시의 fallback은 실행시간인 초를 반환하면서 출력명이 `info_per_joule`인 단위 불일치도 포함한다. 이것은 검토한 소스에 한정된 외부 입력 blocker이다. 장치 측정이 일반적으로 불가능하다는 정리도 아니고, 유용한 계산 효율 측정을 부정하는 결론도 아니다. Q06/Q19/Q20 및 Q43의 원래 물리적 교정 의무는 그대로 남겼다.

이 상태에서 software Jarzynski 시험을 다시 반복하는 대신, R116이 열어 둔 \(\beta\sim\log n\) 영역에 새로운 구성적 계산을 적용했다.

## 2. 새 이론: 가중치가 높은 집단 자체가 발견을 통해 늘어난다

action 수를 \(n\), 선택 예산을 \(B\), 방문한 서로 다른 action 수를 \(K_b\)라고 두었다. 각 backup mark가 사전에 정한 동일한 \(q>0\)인 제어모형에서는 미방문 action의 \(Q=0\), 방문한 action의 \(Q=q\)이다. \(\beta\)는 inverse-score 단위를 갖는 selector parameter이고, \(\beta q\)가 무차원이다. \(1/(k_BT)\)로 물리적으로 교정하지 않았다.

exploration bonus가 없고 매 draw 후 즉시 갱신하면, \(r=e^{\beta q}\)에 대해

\[
\Pr(K_{b+1}=k+1\mid K_b=k)=
\frac{n-k}{n-k+rk}
\]

이다. 즉 \(K\) 자체가 exact pure-birth state가 된다. \(k\)번째 발견까지의 시간은 독립 geometric holding time의 합이며

\[
T_k=1+\sum_{j=1}^{k-1}G_j,
\]

\[
\mathbb E T_k=k+r\sum_{j=1}^{k-1}\frac{j}{n-j},\qquad
\operatorname{Var}T_k=
\sum_{j=1}^{k-1}
\left[\frac{rj}{n-j}+\left(\frac{rj}{n-j}\right)^2\right].
\]

이 표현을 사용해 \(B=\lfloor\rho n\rfloor\), \(\beta q=\alpha\log n\)에서 다음을 유도했다.

| 범위 | 유도된 발견 수의 극한 |
|---|---|
| 고정된 유한 \(r\) | \(K_B/n\to x\), \(\rho=(1-r)x-r\log(1-x)\)의 유일한 해 |
| \(0<\alpha<2\) | \(K_B/n^{1-\alpha/2}\to\sqrt{2\rho}\), 확률수렴 |
| \(\beta q=2\log n+\theta\) | 초기값 1, rate \(e^{-\theta}/k\)인 pure-birth process의 시간 \(\rho\) 분포 |
| \(\alpha>2\) | \(K_B\to1\), 확률수렴 |

임계 창에서 특히

\[
\Pr(K_B=1)\longrightarrow
\exp[-\rho e^{-\theta}]
\]

이므로 collapse 변수 \(\theta=\beta q-2\log n\)를 결과에 맞춰 피팅할 필요가 없다. 유한 \(n,B\)에서는

\[
\Pr(K_B=1)=
\left(\frac{r}{r+n-1}\right)^{B-1}
\]

가 정확하다. 예산을 바꾸면 억제 경계도 \(r\sim nB\)로 바뀐다.

고정된 high-score action 한 개만 보는 frozen softmax는 \(r\sim n\)에서 경쟁하지만, 실제 제어과정은 새 action을 발견할 때마다 high-score 집단을 늘린다. 이 피드백이 \(B\propto n\)에서 발견 억제 경계를 \(r\sim n^2\)로 바꾼다. 이 결과의 지수는 action discovery의 지수이며 Ising 지수나 공간 임계점은 아니다.

일반적인 pure-birth first-passage 표현은 Jim van Mechelen의 [원 논문 PDF](https://arxiv.org/pdf/2307.01223), §3.2 Eq. (3.7), §3.3.2 Proposition 5와 대응시켰다. 이번 전이식과 logarithmic feedback 극한은 [THEORY.md](THEORY.md)에서 직접 유도했다. 문헌상 신규성이나 우선권은 주장하지 않는다. Exa·SciSpace·Parallel·Wolfram 및 원 PDF 확인 내역은 [EXTERNAL_EVIDENCE122.json](EXTERNAL_EVIDENCE122.json)에 있다.

## 3. Wave chronology와 exploration bonus까지 어디까지 포함했나

실제 source처럼 한 wave 동안 root state를 고정하면, wave 시작의 발견 수 \(k_0\)와 현재 수 \(K\)에 대해 다음 발견 확률은

\[
\frac{n-K}{n+(r-1)k_0}
\]

이다. 동일한 discovery uniform을 사용한 coupling으로 매 draw마다

\[
K_{\rm seq}\le K_{\rm wave}\le K_{\rm seq}+w-1
\]

을 보였다. bounded width에서는 \(0<\alpha<2\)의 leading scale이 변하지 않는다. 임계 창에서는 한 wave에 두 번 이상 발견할 확률이 \(O(n^{-2})\)이고, 전체 \(O(n)\) draws에서 그 사건이 사라진다. 갱신 지연도 rescaled time에서 사라지므로 같은 pure-birth limit을 얻는다.

초기부터 width 4로 시작하면 초기조건이 달라진다. 모든 구현은 실제 startup **1,1,2,4,…**를 사용했다.

또 normalized prior가 \(\max_i\pi_i\le C/n\)이고 \(C\)가 \(n\)에 무관하면,

\[
\delta_n=\frac{\beta c_{\rm sel}C\sqrt B}{n}\to0
\]

이다. 탐색 보너스를 포함한 discovery hazard를 \(r e^{\pm\delta_n}\)의 birth chain으로 감싸서 같은 극한을 이전했다. 여기서 \(c_{\rm sel}\)은 exploration coefficient이다. **이 결과는 discovery count의 비교이며, 전체 경로분포의 TV 수렴 주장은 아니다.** 동일 양수 mark와 diffuse prior는 실제로 확인해야 하는 충분조건이다.

## 4. 제어모형의 실제 수렴 계산

[CONTROL122.json](CONTROL122.json), [CONTROL_CASES122.csv](CONTROL_CASES122.csv), [CONTROL_DISTRIBUTIONS122.npz](CONTROL_DISTRIBUTIONS122.npz)에 다음 계산을 보존했다.

| 계산 | 실제 범위 |
|---|---:|
| scaling exact DP | 144개 조건 |
| critical-window exact DP | 120개 조건 |
| native와 같은 \(n,B,\beta\)의 \(q=1\) control | 15개 조건 |
| 독립 geometric 경로 | 122,880개 |
| geometric holding-time 난수 | 54,187,250개 |
| hitting-time moment 조건 | 36개 |

exact DP는 양의 전이 재귀를 사용했다. \(n=32,128,512,2048\), \(\rho=.5,1,2\), 순차 및 native startup wave를 포함한다. 별도 geometric 계산은 \(n=256,4096,65536\)에서 각 조건 8,192개 표본을 사용했다.

\(\rho=1,\theta=0\)에서 순차 DP와 limiting pure-birth law의 전체 확률분포 TV 차이는 다음과 같이 감소했다.

| \(n\) | \(\Pr(K_B=1)\), exact finite | limiting law와 TV |
|---:|---:|---:|
| 32 | 0.3967093233 | 0.0288298821 |
| 128 | 0.3750708914 | 0.0071914502 |
| 512 | 0.3696761330 | 0.0017966918 |
| 2048 | 0.3683285383 | 0.0004490971 |

극한 survival은 \(e^{-1}=0.3678794412\)이다. 이 비교는 전체 분포를 대상으로 하며, 단순한 평균 곡선 collapse만으로 판정하지 않았다.

\(n=2048,\rho=1\)의 순차 exact DP에서 \(E K_B/n^{1-\alpha/2}\)는 \(\alpha=.5,1,1.5\)에 대해 각각 **1.2025963, 1.3855189, 1.4594642**였다. 목표 점근값은 \(\sqrt2\)지만, 특히 \(\alpha=.5\)의 유한 크기 보정은 여전히 크다. \(n=65536\) geometric 표본에서도 각각 **1.3167933±0.0001104, 1.4087167±0.0004641, 1.4362717±0.0019173**였다. 작은 표본 오차를 작은 점근 오차로 오인하지 않았다.

생산 계산의 정규화 오차는 최대 \(2.3381\times10^{-13}\), exact survival과의 차이는 \(2.3115\times10^{-13}\)였다. uniform occupancy 평균과의 절대 차이는 \(2.2737\times10^{-12}\)로 등록 tolerance \(10^{-10}\) 안에 있었다.

## 5. Diffuse bonus를 포함한 categorical 경로

[BONUS122.json](BONUS122.json)과 [BONUS_PATHS122.npz](BONUS_PATHS122.npz)는 \(q=1,c_{\rm sel}=1.4,B=n\), 두 prior, \(n=128,512\), \(\alpha=1,2\)의 **8,192개 software control 경로**를 담는다. 전체 **2,621,440회 draw**에서 하한·상한 coupling을 검사했다. 새 native engine 실행은 아니다.

| \(n\) | \(\alpha\) | prior | \(\delta_n\) | 평균 \(K_B\) ± SE | 표본 \(\Pr(K_B=1)\) |
|---:|---:|---|---:|---:|---:|
| 128 | 1 | uniform | 0.600408 | 17.25195 ± 0.07034 | 0 |
| 128 | 1 | cosine | 0.900612 | 17.29785 ± 0.06745 | 0 |
| 128 | 2 | uniform | 1.200816 | 2.43457 ± 0.02700 | 0.113281 |
| 128 | 2 | cosine | 1.801224 | 2.50684 ± 0.02693 | 0.085938 |
| 512 | 1 | uniform | 0.385977 | 34.32129 ± 0.10392 | 0 |
| 512 | 1 | cosine | 0.578965 | 34.42773 ± 0.10083 | 0 |
| 512 | 2 | uniform | 0.771953 | 2.18652 ± 0.02606 | 0.191406 |
| 512 | 2 | cosine | 1.157930 | 2.20996 ± 0.02640 | 0.189453 |

같은 discovery uniform이 비교 chain을 구동했고, 별도 uniform이 선택 집단 안의 실제 category를 뽑았다. 이 factorization은 원래 categorical law를 보존한다. 192개 상태의 factorization 오차는 최대 \(5.55\times10^{-17}\), normalization 오차는 \(2.44\times10^{-15}\)였다. **매 draw의 coupling 위반은 0건**이었다.

현재 \(\delta_n\)가 작은 상수는 아니므로 이 표를 \(c=0\)의 점근값과 즉시 같아야 하는 데이터로 취급하지 않았다. finite bonus 차이는 실제 결과로 보존했다. NPZ에는 각 경로의 최종 actual/lower/upper \(K\)를 저장했으며, 전체 event history를 저장했다는 주장은 하지 않는다.

## 6. 실제 native 이력: 정확한 조건부 식과 적용 실패의 위치

새 native search를 하지 않고, 등록된 R116의 **240개 이력, 66,240개 event, 17,040개 wave**를 재사용했다. \(L=13,15,17,19,21\), legal action 수 \(n=159,211,271,339,415\), joint budget \(B=156,208,268,336,412\), \(\beta=0,10/3,\log n\)을 포함한다. 각 조건은 8개 geometry block과 block당 2개 replica로 구성된다. 조건 사이에 같은 geometry와 stream을 공유하므로 서로 독립인 15개 실험으로 세지 않았다.

실제 frozen wave에서 새로 발견되는 서로 다른 action 수 \(D\)의 평균은

\[
E[D\mid\mathcal F]=
\sum_{i\in U}[1-(1-p_i)^w]
\]

이고, 분산은 exact pair-hit 확률 또는 power-sum polynomial로 계산했다. 실제 float32 score 재현 오차와 wave-frozen chronology 오차는 0이었다. softmax·gap partition·effective-sector ratio 항등식 오차는 \(1.1\times10^{-14}\) 이하였고, 직접 pair 계산과 분산 차이는 \(1.7\times10^{-14}\) 이하였다. [NATIVE122.json](NATIVE122.json)과 두 CSV가 전체 결과를 보존한다.

하지만 **정확한 조건부 식을 계산할 수 있다는 사실이 \(K\) 하나로 미래가 닫힌다는 뜻은 아니다.** 실제 이력에서는 다음이 관찰됐다.

- 240개 이력 모두 mark 표준편차가 0보다 컸다. 범위는 **0.02283–0.93928**이었다.
- 230개 이력에는 음의 mark가 있었다. 모든 mark가 동일 양수라는 가정은 성립하지 않는다.
- \(n\max\pi_i\)의 group 평균은 \(L13\)에서 **61.9267**, \(L21\)에서 **223.7590**이었다. 실제 240개 이력의 범위는 **21.1574–414.3331**이다.
- 양의 \(\beta\) 조건에서 사용한 보수적 unsuppressed bonus logit 상한은 작지 않다. \(L21,\beta=\log n\)의 group 평균은 **91.9144**, 전체 경로 최댓값은 **170.1974**였다.
- 이 유한 범위는 uniform-in-\(n\) diffuse 가정을 입증하지 못한다. 반대로 모든 가능한 큰 \(n\)에서 그 가정이 불가능하다고 증명한 것도 아니다.

같은 \(n,B,\beta\)의 \(q=1,c_{\rm sel}=0\) exact control과 실제 발견 수를 비교하면 차이가 구체적이다.

| native 조건 | 실제 평균 \(K_B\) ± geometry-block SE | \(q=1,c_{\rm sel}=0\) exact control |
|---|---:|---:|
| \(L13,\beta=0\) | 98.7500 ± 1.1060 | 99.5774 |
| \(L13,\beta=10/3\) | 62.4375 ± 8.0901 | 34.8881 |
| \(L13,\beta=\log n\) | 35.1250 ± 6.5183 | 16.6194 |
| \(L21,\beta=0\) | 261.1875 ± 1.3853 | 261.4065 |
| \(L21,\beta=10/3\) | 223.1250 ± 27.4239 | 90.7191 |
| \(L21,\beta=\log n\) | 126.1250 ± 38.2601 | 27.5782 |

\(\beta=0\)에서는 score와 bonus가 선택법칙에서 사라져 uniform null을 회복한다. 양의 \(\beta\)에서의 차이는 임의의 \(q_{\rm eff}\) 피팅으로 지우지 않았다. 실제 state로부터 계산한 \(r_{\rm eff}\)는 그 순간의 discovery mass를 정확히 재표현하지만, 다음 state의 \(r_{\rm eff}\)까지 예측하는 자율 closure는 아니다.

같은 unseen total mass라도 그 내부가 불균일하면 한 wave에서 중복 방문이 늘어난다. Jensen 상한과 실제 조건부 평균의 누적 차이는 예를 들어 \(L21,\beta=\log n\)에서 **1.03572 ± 0.40318**이다. 이 항은 one-draw mass만 맞춘 모델의 부족한 부분을 별도로 보여 준다.

### 보존한 유한 표본 잔차

\(M=K_B-\sum_{\rm wave}E(D\mid\mathcal F)\)와 predictable bracket \(A=\sum_{\rm wave}\operatorname{Var}(D\mid\mathcal F)\)를 저장했다. \(E M=0,\ E M^2=E A\)는 ensemble 항등식이지 개별 표본의 등식이 아니다.

15개 조건의 \(M\) 평균은 각 8개 geometry block에 대한 pointwise \(t_7\) 95% 구간 안에서 0과 양립했다. 그러나 \(L21,\beta=0\)의 \(M^2-A\)는 **−48.56794 ± 8.62900 SE**로 해당 pointwise 구간에서 0을 포함하지 않았다. 이 불일치는 삭제하지 않았다. 적은 block 수에서 정상근사나 보장된 동시 coverage를 주장하지 않으며, exact conditional formula와 독립 코드 검증이 통과했다는 사실을 모든 표본 moment가 맞았다는 주장으로 확대하지 않았다.

## 7. 독립 검토가 실제로 확인한 범위

최종 [C9_AUDIT122.md](C9_AUDIT122.md)의 verdict는 **implementation and finite assertions verified in the registered ranges**이다. 실제 실행은 exit 0이었다.

| 독립 검사 | 범위·결과 |
|---|---|
| finite wave kernel | 252개 exact Fraction 행; 최대 차이 \(2.22\times10^{-16}\) |
| full path law | 10개 조건, 50,550개 action word 직접 곱; 최대 차이 \(1.67\times10^{-16}\) |
| edge cases | \(n=1,2,3\), \(B=0,1,2,3,8\), 폭 1/4의 30개 조건 |
| continuous-time reference | 15개 조건, 80-digit positive uniformization 대 SciPy expm; 최대 차이 \(1.31\times10^{-14}\) |
| geometric 표본 | 122,880개 저장 결과 전부 재집계; \(n256\) 5조건 최대 mean \(|z|=0.7571\) |
| native novelty | 원본 15개 이력 재개봉·rehash, 20개 wave, 702,391개 unordered pair의 독립 positive 계산 |
| bonus | 저장된 8,192개 endpoint 모두 및 비교 chain 16개 exact marginal; 최대 mean \(|z|=1.3301\) |

small-\(n\) wave support 처리와 부적절한 행에 붙은 mesoscopic-limit 표기를 수정하고 해당 부분만 재검사했다. 등록된 production 범위 \(n\ge32\)의 계산식을 결과에 맞추어 변경한 것이 아니다. 독립 reviewer의 고정밀 참조에서 발생한 rounding 처리 문제도 별도로 분류해 해결했다. 실패·수정 내역은 C9 문서와 JSON에 남아 있다.

## 8. 생성한 plot과 원본 산출물 연결

[PLOT_MANIFEST122.json](PLOT_MANIFEST122.json)에 네 개 PNG/PDF pair의 hash와 source를 기록했다.

| 새 plot pair | 원본 연결 | 담는 결과 |
|---|---|---|
| `adaptive_discovery_scaling` | L07, L28, Q14 | exact finite law와 독립 holding-time 표본, 점근 보정 |
| `discovery_critical_window` | L07, L17, Q15 | 사전에 유도한 \(\theta\) 창과 확률분포 수렴 |
| `diffuse_bonus_control` | L07, Q14, Q31 | categorical 보너스 제어와 discovery coupling |
| `native_discovery_transfer` | L07, L17, L28, Q14, Q15, Q31 | 실제 native 적용 조건, 이질성, moment 잔차 |

Q15 원문의 “3D”는 3차원으로 그리는 scaling visualization이다. 이를 3차원 물리공간을 반드시 구현해야 한다는 추가 의무로 바꾸지 않았다. 다만 native critical collapse·universality 판별의 미해결 부분은 유지했다.

## 9. 통합 판정과 누적 집계

두 신규 scoped claim을 통합 대상으로 판정했다.

- **SCALE-ADAPTIVE-DISCOVERY-86:** 동일 양수 mark control의 exact birth law, logarithmic discovery 극한, native startup wave 및 diffuse-bonus 조건부 확장. 근거 상태는 derived / numerically checked / implementation-verified이며 독립 검토가 있다.
- **SCALE-NATIVE-DISCOVERY-87:** 실제 native 조건부 novelty moment와 gap/sector identity의 구현 검증 및 constant-mark 자동 이전의 부적합성을 보여 주는 유한 자료. 일반적인 native 임계현상의 불가능성 정리는 아니다.

| 항목 | RESTORE122 통합 예정 집계 |
|---|---:|
| evidence가 있는 DAG 노드 | **13/13** |
| 노드 상태 세부 | **scoped complete 1, scoped verified 7, partial 5** |
| accepted scoped subclaim | **111**: 기존 109 + 신규 2 |
| 누적 distinct plot pair | **889**: 기존 885 + 신규 4 |
| paired PNG/PDF 파일 | **1,778** |
| corrected original artifact | **109/121, 변화 없음** |
| 원본 잔여 artifact 의무 | **12** |
| original OPEN claim | **4** |
| 보존한 기존 negative disposition | **2** |
| original final physical certification | **0** |
| 이번 새 native search | **0** |
| 이번 재사용 native 이력 | **240** |
| 누적 native 이력 | **96,664, 증가 없음** |

**13개 노드에 근거가 있다는 것은 13개가 최종 완결됐다는 뜻이 아니다.** 또한 plot 수나 subclaim 수가 늘었다고 원본 121개 산출물 전체가 완료된 것으로 계산하지 않았다. 커밋·백업·중복 정리 상태는 부모가 통합 후 검증해 기록하는 영수증의 내용으로 확인한다.

잔여 12개는 L07/L17/L28/Q14/Q15/Q31의 critical/scaling 6개, L37/Q10의 자율 scale/closure 2개, Q06/Q19/Q20의 물리적 열역학 3개, Q43의 독립 action/phase 교정 1개이다. 4개 original OPEN claim은 `SCALE-CRITICAL-03`, `MEM-CLOSURE-04`, `THERMO-PHYSICAL-04`, `Q-UTILITY-04`로 유지한다.

## 10. 다음 수렴 작업과 drift watchdog

다음 계산의 핵심은 **실제 mark 이질성과 prior 집중을 포함한 미래 discovery law**이다. [NEXT_DYNAMICS.md](NEXT_DYNAMICS.md)에 따라 첫 bridge는 action별 실제 prior와 정확한 root update를 유지하고, 미래 return의 조건부 law만 명시적으로 근사한다. 완결 clock 16/64에서 1·2·4 wave를 예측하며 같은 prefix의 frozen-state continuation과 비교한다. core 0–3으로 모형을 고정하고 4–7을 fit에서 제외한 검증에 사용한다. 이 자료의 집계는 이미 R122에서 보았으므로 새로 취득한 prospective 검증이라고 부르지 않는다. 관측한 미래 \(r_{\rm eff}\), Q 또는 return을 예측에 대입하지 않는다. 예측 draw 수의 0.05를 오차 목표로 두고 beta·horizon별 proper-score 개선도 따로 판정한다. 한 후보와 baseline을 검증한 뒤 실패 원인을 보존하고 멈춘다.

물리적 열역학·action branch는 독립적인 energy/action scale, reservoir별 측정과 physical reverse protocol이 확보될 때 해당 입력에 맞춰 재개할 수 있다. 실제 장치 energy profiling을 한다면 계산 효율의 측정이라는 범위에서 시작해야 하며, 그것만으로 MCTS의 물리적 Hamiltonian이나 bath heat를 식별했다고 해서는 안 된다.

이번 drift watchdog은 다음의 구체적 혼동을 차단했다: software metrology와 물리 측정의 혼동, 고정 favored 집단과 발견에 따라 증가하는 집단의 혼동, 제어모형과 실제 native law의 혼동, discovery scaling과 공간 universality의 혼동. 수정은 추가 감사 체계가 아니라 정확한 birth model, actual native 조건부 식, 적용 조건의 직접 검사였다. 원래 ZIP·`mcts_study`가 산출하려던 물리·수학 결과를 업그레이드해 재산출한다는 최종 목표는 그대로이며, RESTORE122는 그 목표를 위한 검증된 중간 단계다.
