# MQFT RESTORE134: 마지막 산출물 수렴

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
