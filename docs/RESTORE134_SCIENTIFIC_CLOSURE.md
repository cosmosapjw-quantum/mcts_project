# MQFT 마지막 수렴 단계: 과학적 결론과 재개 조건

상태: 정본 통합·범위 한정 복원·수치 재실행과 C9 검토 완료. 이 문서는 검증된 과학적·산출물 종료 판정이며, Git 게시·새 백업·중복 정리의 완료는 부모 실행자의 최종 보존 영수증에서 별도로 기록한다.

## 종료하는 범위

원래 세 ZIP과 mcts_study가 의도했던 121개 항목에는 모두 범위가 명시된 교정 산출물이 있다. 최종 수렴의 목적은 이 산출물을 정확한 원전, 실제 계산 자료, 승인된 보고서와 연결하여 하나의 재현 가능한 정본으로 제공하는 데 있다. 과학적 기준은 RESTORE69와 RESTORE130의 하네스 교정결과이며, 실행 출발점은 RESTORE133의 commit `036ab1b08c86f2a204c5550b5272e243c83777cf`이다. 이번 단계에서 검증한 대상은 이 정본 대응과 복원된 실행 근거다. [THEORY.md](THEORY.md)와 [REVIEW134.json](REVIEW134.json)에 정확한 판정 조건을 기록했다.

121개의 보고서 수용과 원래 물리 가설의 참은 서로 다른 판정이다. 원래 최종 판정 기준은 보존되어 있고, 모든 항목의 `final_completion`은 `NOT_CERTIFIED`다. 기존 승인 주장은 실제 native 기록, 정의된 유한 모형, 조건부 수학적 결과 또는 제한된 수치 검산의 범위를 갖는다. 이 구별 덕분에 음의 결과도 원래 질문에 대한 유효한 산출물로 남으며, 아직 측정하거나 식별하지 않은 물리량은 미해결로 보존된다. [원래 항목별 진행표](https://github.com/cosmosapjw-quantum/mcts_project/blob/036ab1b08c86f2a204c5550b5272e243c83777cf/research/restore133/ORIGINAL_OUTPUT_PROGRESS133.csv)

## 보존되는 과학적 결과

원래 분석의 임의 생성 자료와 이미 정해진 결론은 실제 경로·마크·탐색 이력, 정규화된 조건부 법칙, 명시적으로 선언한 모형과 비교 대조로 교체되었다. 따라서 경로 작용, 응답, coarse-graining, 복소 기록, 열역학적 참조 및 유한 크기 분석은 각각 자신이 정의되는 대상과 범위에서 읽을 수 있다. native 점수 단위의 에너지 대용량, 선택 확률의 척도, 물리적 에너지와 온도는 계속 구별된다. 정의된 복소 상태와 채널은 해당 모형의 계산 대상으로 유지되며, native 고전 기록만으로 그 물리적 실재가 확정되지는 않는다. [보존된 연구 규약](https://github.com/cosmosapjw-quantum/mcts_project/blob/036ab1b08c86f2a204c5550b5272e243c83777cf/research/restore133/CORE_POLICY.md)

마지막 Q43에서는 인증된 유한 기록의 복소 Gram 재구성, 독립 소프트웨어 phase/action 비율 교정, coherent readout의 미분, 공통 위상과 독립 위상 평균의 차이, 명시적 스칼라 적분의 Laplace 보정을 계산했다. 공통 위상 평균은 같은 작용을 갖는 경로 사이의 coherence를 남기고, 시점별 독립 위상 평균은 이 유한 기록에서 완전한 대각화를 준다. 이 결과와 계산 오차는 선언한 기록 모형에 속한다. 독립적인 절대 작용 표준, native 물리적 coherence와 연속체 극한은 해당 계산으로 식별되지 않았다. [Q43 보고서](https://github.com/cosmosapjw-quantum/mcts_project/blob/036ab1b08c86f2a204c5550b5272e243c83777cf/research/restore133/reports/Q43.md)

R134에서는 144개 기존 주장 ID를 독립적으로 집계했다. 그 가운데 133개는 `ACCEPTED_DERIVED_AND_CHECKED`, 5개는 `ACCEPTED_CORRECTED_SCOPED`이고, 4개는 OPEN, 2개는 이전의 제한된 반증 판정이다. 따라서 보존되는 승인 주장은 138개다. 이 수치는 기존 주장 원장의 검증된 집계이며, 이번 단계에서 138개 주장을 전부 다시 증명하거나 새로운 물리 성과를 추가했다는 의미가 아니다. 원래 항목은 121개, DAG는 13노드·13간선, plot 목록은 932개의 고유 PNG/PDF 쌍이다. 새 과학 claim과 plot을 통합 작업의 수량 지표로 만들지 않는다. [주장 원장](https://github.com/cosmosapjw-quantum/mcts_project/blob/036ab1b08c86f2a204c5550b5272e243c83777cf/research/restore133/CONVERGENCE133.json)

## 재현성과 물리적 식별의 구별

같은 대각 확률을 갖는 두 상태
$$
\rho_c=\frac12\begin{pmatrix}1&1\\1&1\end{pmatrix},
\qquad
\rho_d=\frac12 I_2
$$
는 모두 양의 준정부호이고 trace가 1이다. 계산 기저에서 두 상태의 관측 확률은 같지만, $P_+=|+\rangle\langle+|$에 대한 확률은 각각 1과 1/2이다. 그러므로 대각 자료의 완전한 보존과 재현만으로 native 비대각 성분을 선택할 수 없다. R134의 작은 독립 검산은 고윳값과 이 두 readout을 확인했다. 이는 기존 R114 결과의 식별 문제를 설명하는 유한 예이며, 모든 양자 확장을 배제하는 새 정리가 아니다.

또한 $U=\exp(iS/\hbar)$는 $a>0$에서 $(S,\hbar)\mapsto(aS,a\hbar)$에 불변이다. 소프트웨어가 이 비율을 재현하는 일과 절대 물리 작용 척도를 보정하는 일에는 서로 다른 입력이 필요하다. 파일 identity, 수치적 재현성, 물리적 동일시를 나누는 이유가 여기에 있다. [유한 예의 실제 검산](REVIEW134.json)

## 실제 정본·복원 검증

현재 아틀라스는 121개의 정본 페이지에 원전 94개 함수 범위와 27개 가이드 표지를 대응시킨다. 정본으로 선택한 그림은 174개의 PNG/PDF 쌍과 11개의 기존 GIF이며, 누적 생성 plot 932쌍과 구별된다. 생성자는 1,995개 manifest 파일, 8,568개 내부 링크와 1,123개 fragment를 검증했다. 별도 검토에서는 전체 121개 원래 수용 조건·정본 선택·원전 종류, 144개 주장 원문, 13개 노드의 상태와 소유 항목 대응을 확인하고, 14개 페이지의 1,751개 내부 링크 및 79개 선택 파일의 바이트 identity를 검사했다. [아틀라스 검증](atlas_validation134.json)과 [C9 표면 검토](closure_review_surface134.json)에 실제 범위를 기록했다.

별도 복원 디렉터리에서 R117 전체 mainline Git 번들과 R118–R133 증분 번들만으로 R133 커밋과 tree를 복구했다. 복구한 7,738개 추적 파일의 Git blob identity, 196개의 과학 입력과 1,905개의 선택 정본·원전 근거가 확인되었다. 복원된 원래 코드로 audit133.py를 실행했으며, 144개 기록·Hessian, 864개 noise 설정, 3,538,944개 기존 simulated shot의 seed replay, 864개 Euclidean 행과 36개 독립 적분 검산을 포함하는 원래 수용 조건이 통과했다. 원래 감사 기록과 재실행 기록의 정수 집계·입력 해시는 같고, 보고된 수치 residual의 최대 변화는 0이었다. 실행 시간 메타데이터까지 같은 JSON 바이트라고 주장하지 않는다. [복원 영수증](RESTORE134.json)과 [실제 수치 비교](RESTORE_REPLAY_COMPARISON134.json)

이 복원은 mainline Git 이력·현재 추적 tree·선택된 근거와 지정 감사의 재실행을 검증한다. 과거의 모든 중첩 ZIP 전량 추출, 모든 역사적 캠페인의 재실행, 새 native 엔진 빌드와 외부 가중치의 복원, Dropbox cloud sync는 이 검증 범위에 포함되지 않는다. 원래 과학적 기준과 138개 범위 주장에는 수용 상태 변경이 없다.

## 남아 있는 물리적 의무

다음 12개 항목은 우선 관리하는 물리적 잔여 목록이다. 모든 항목의 원래 수용 조건은 R79 문장과 정확히 일치함을 확인했다. 표의 재개 조건은 더 많은 같은 유형의 그림을 요구하는 조건이 아니라, 현재의 식별·극한·closure 한계를 실제로 바꾸는 입력이다. [원래 조건과 재개 근거](https://github.com/cosmosapjw-quantum/mcts_project/blob/036ab1b08c86f2a204c5550b5272e243c83777cf/research/restore133/SCIENCE_OBLIGATIONS133.json)

| 항목 | 남은 물리적 조건 | 재개를 정당화하는 첫 입력 |
|---|---|---|
| L07 | 내부 전이와 controlled scaling limit | 독립 order field·control과 크기/예산 극한, 비임계 대조 |
| L17 | 물리적 phase 경계·상관 길이·엔트로피 생성 | 공액장, 정의된 공간 척도, 계·제어기 엔트로피 수지와 시간 교정 |
| L28 | 대체 universality class | 식별된 임계 극한과 독립 지수·유한 크기 보정 및 다른 class와 비교 |
| L37 | 자율적으로 닫힌 coarse coupling 흐름 | native 상태와 coarse map, 합성·안정성·relevant perturbation의 독립 검증 |
| Q06 | native와 ideal cycle의 공통 물리 상태량 | 계·제어기 Hamiltonian, reservoir별 열, 독립 closure |
| Q10 | 물리적 control에 대한 phase map | 독립 control·order field, 크기/예산 극한과 phase/crossover 비교 |
| Q14 | 독립 finite-size exponent | 분해된 전이, 공액장·상관 관측량·시계와 held-out 예측 |
| Q15 | 검증된 critical ansatz에 따른 3D collapse | 정의된 물리 관측량·공통 support, 불확실성과 비임계 경쟁 모형 |
| Q19 | native work 및 물리적 역과정 | Hamiltonian·work meter, Gibbs 준비, 독립 reverse protocol과 bath 수지 |
| Q20 | native work fluctuation·응답 | 교정된 work/control/time와 공액 응답, reservoir·event 표지 |
| Q31 | susceptibility·상관 길이·gap의 물리적 scaling | 독립 크기/예산 계열, spectral operator·에너지 단위·공간 상관 척도 |
| Q43 | 절대 action/phase 척도와 native coherent readout | 독립 작용 또는 에너지–시간 표준, 식별된 자유도의 phase-sensitive 측정 |

네 OPEN 주장은 이 항목 목록과 겹친다. `Q-UTILITY-04`는 실제 탐색 의사결정 또는 동일 비용 대국 효용, `THERMO-PHYSICAL-04`는 물리적 에너지·온도·열·역과정 식별, `MEM-CLOSURE-04`는 통제된 유한 기억의 다단계 transfer와 자율 closure, `SCALE-CRITICAL-03`는 native 적응 동역학의 controlled critical limit에 관한 주장이다. 12개 항목과 4개 OPEN을 16개의 독립 잔여 과제로 더하지 않는다.

기존 두 반증은 범위를 유지한다. `Q-RECORD-03`의 판정은 native 고전 trajectory만으로 coherent record·objectivity·entanglement를 식별한다는 주장에 적용된다. 독립적인 비가환 준비·readout이 추가되면 다른 식별 문제가 된다. `STAT-TRANSFER-04`의 판정은 제한 없는 root-independent 정확 예측 또는 임의 정밀 예측에 적용되며, 조건부 geometry 모형이나 제한된 오차의 예측까지 배제하지 않는다. [두 판정의 정확한 범위](https://github.com/cosmosapjw-quantum/mcts_project/blob/036ab1b08c86f2a204c5550b5272e243c83777cf/research/restore133/CONVERGENCE133.json)

## 종료 후의 상태

최종 정본·복원 검증이 성립했으므로 현재 산출물 수렴 단계에는 다음 자동 실행 노드를 두지 않는다. 13개 연구 노드의 과학적 상태인 scope-complete 1, scoped 7, partial 5를 보존하고, 과거 활성 항목 `REPLAN-04.C`는 역사적 기록으로 남긴다. 새 연구는 위 물리적 조건을 바꾸는 명시적인 입력과 검증 가능한 질문이 있을 때 다시 연다. 동일한 보조 모형 sweep, 해시 재봉인 또는 plot 수량 증가는 그 자체로 재개 근거가 되지 않는다.

이번 종료 기록은 원래 목표에 대한 산출물 재구성과 그 근거의 재현 가능성을 정리한다. 원래 물리 가설의 미해결 부분은 정확한 재개 조건과 함께 보존한다.
