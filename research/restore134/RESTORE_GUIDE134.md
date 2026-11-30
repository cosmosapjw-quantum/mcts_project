# RESTORE134 복원 검증과 재실행

## 실제 수행한 범위

백업의 R117 전체 Git bundle과 R118–R133 증분 bundle만 사용해 독립 경로 `/home/cosmosapjw/quantum/research/reboot_20261120/mqft_restore134_drill_20261130`에 R133을 복구했다. Git HEAD `036ab1b08c86f2a204c5550b5272e243c83777cf`, tree `77395647acdb0d747d76e90839eda24436aed5ad`가 고정 기준과 일치했고, 추적 파일 7,738개(1,682,442,036 bytes)의 실제 작업 파일 바이트를 Git blob과 모두 대조했다. 객체 alternates와 live checkout의 객체 대여는 사용하지 않았다.

백업 체인의 71개 manifest와 73개 ZIP, 총 38,530,379,924 bytes를 SHA-256으로 검사했다. `PRIOR_SNAPSHOT_VERIFY134.json`의 144개 파일 identity는 새 백업의 원자적 predecessor 이동 검증에서 재사용할 수 있다.

R133의 고정 과학 입력 196개와 최종 canonical/corpus 파일 1,905개를 복원했다. Canonical 입력의 바이트 합계는 947,007,336이고, canonical_report의 ID 집합은 원래 카탈로그의 121개 ID와 일치한다. 전체 추출 payload의 고유 파일은 2,141개이며 현재 drill의 논리적 크기는 4,081,338,664 bytes다. 같은 파일이 여러 용도로 참조되므로 두 입력 수를 단순 합산하지 않는다.

## 문서화된 과학 검증의 실제 재실행

복원한 `evidence/mqft_restore133_20261130`에서 다음 원래 명령을 실행했다.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 audit133.py
```

원래 수치 허용오차와 검증 코드를 변경하지 않았다. 42개 published input, 144개 raw receipt, 144개 Hessian, 4,752개 phase-grid 행, 864개 noisy setting의 3,538,944 shot seed 재생, 36개 독립 quadrature 및 864개 Euclidean 행 검사가 통과했다. 원래 결과와 정수 count·입력 SHA·검사 항목이 같고, 보고된 수치 residual의 최대 변화는 0이다. 실행 시간은 10.311686초다.

`RESTORE_AUDIT133_REPLAY.json`은 이번 실제 출력이고, `RESTORE_REPLAY_COMPARISON134.json`은 비교 결과다. 원래 `AUDIT133.json`은 재실행 전 바이트를 보존한 뒤 복원했다. 실행 시간 metadata가 달라지므로 재생 JSON 전체의 바이트 동일성을 요구하지 않는다. Python 3.12.3, NumPy 2.4.2, SciPy 1.17.0, Git 2.43.0에서 수행했다.

## 경로 변환과 실제 수정

R109의 1,341개 파일은 `MQFT_UPGRADED_RESEARCH_R109_20261129.zip` 루트의 portable 경로를 원래 `mqft_restore109_20261129/deliverable/` 이름공간으로 복원했다. L37의 네 sidecar 파일은 이미 백업으로 복구한 Git tree의 `research/mqft_r116_l37_cumulant_sidecar_20261129/`에서 가져와 원래 SHA와 대조했다. R132 closeout은 R133 delta의 `prior_receipts/R132/` 경로에서 복원했다. 각 변환은 `RESTORE_INPUTS134.json`에 명시되어 있다.

R125는 과학 결과 commit과 상태 표기 교정 commit 두 개를 포함한다. 이전 연구 단계가 바로 한 개의 Git 부모라는 추가 가정은 제거하고, bundle의 정확한 prerequisite와 Git 조상 관계 및 가져온 모든 commit을 확인했다. 당시 실패 로그와 수정 사유를 `restore_implementation_repairs134.json`에 보존했다. 과학적 입력과 기준은 변하지 않았다.

## 재현 도구

현재 결과를 덮어쓰지 않는 별도 control 복사본과 빈 drill 경로에서 실행한다. `REGISTRATION.json`, `THEORY.md`, `atlas_sources134.json`, `restore_preverify134.py`, `restore134.py`를 같은 control 디렉터리에 둔다. 백업 이동 후에는 실제 새 snapshot의 `prior_snapshot`을 R133 기준으로 지정한다. 해당 디렉터리의 manifest SHA는 `334a9e8bbd4ac492878c59ac4baaa6a80d518a3cc93117cb2eb664d20ef1e005`여야 한다.

```bash
export MQFT_RESTORE134_BASE_SNAPSHOT=/absolute/path/to/R133/snapshot
export MQFT_RESTORE134_DRILL_ROOT=/absolute/path/to/new/empty/drill
python3 restore_preverify134.py
python3 restore134.py core
python3 restore134.py assets /absolute/path/to/control/atlas_sources134.json
```

위 도구는 20 GiB의 논리적 disk ceiling과 10 GiB의 여유 공간 조건을 확인한다. 기존 drill 디렉터리에는 새 core 실행을 진행하지 않는다. `core-resume`은 기록된 구현 오류를 진단하고 이미 복구한 상태를 확인한 후에만 사용한다.

R134 publication 뒤 같은 복구 checkout에 새 증분 bundle을 적용하는 명령은 다음과 같다.

```bash
python3 restore134.py extend /absolute/path/to/R134.bundle R134_COMMIT R134_TREE
```

이 실행은 `RESTORE_EXTENSION134.json`에 status, commit, tree, 실제 imported commit 및 모든 추적 파일의 검증 결과를 남긴다. 원래 R133 blob manifest는 보존하며 R134의 manifest는 `RESTORE_RELEASE_GIT_BLOBS134.json`에 둔다. 이 절차의 완료 여부는 실제 postpublication receipt로 판정한다.

## 해석과 남은 경계

이번 결과는 전체 R133 Git mainline history와 추적 파일, 선택한 원래 산출물/corpus 자료 및 문서화된 R133 검증 명령의 복원이다. 모든 구버전 중첩 ZIP의 재귀적 전량 추출, 모든 과거 연구 campaign 재실행, Dropbox 원격 cloud sync의 별도 관측은 수행하지 않았다. 외부 NNUE release/model weight와 새로운 native engine build·campaign도 이번 재실행에 포함하지 않았다. 원래 물리적 certification 상태와 12개 의무를 보존한다.

drill에서 발생한 유일한 새 과학 검증 출력과 명령 기록은 이 단계의 `RESTORE_*` 파일 및 `restore_*.log`로 옮겨 보존했다. 새 최종 백업이 검증된 뒤, 별도로 생성한 drill과 그 안의 검증된 중복 payload를 정리할 수 있다. 복원 원본 snapshot과 역사적 고유 자료는 보존한다.
