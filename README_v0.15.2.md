# v0.15.2 — Research workspace

## 빠른 시작 (Windows)
기존 v0.12 폴더와 이 버전의 폴더를 같은 PROJECT 3 폴더에 두고, `START_STUDIO_WINDOWS.bat`를 실행하세요. 또는 PowerShell에서 이 폴더로 이동한 후:

```powershell
& "..\Interface_Research_Studio_v0.12\.venv312\Scripts\python.exe" -m streamlit run streamlit_app.py
```

Streamlit이 기존 가상환경에 없으면 그 환경에서 `-m pip install -r requirements.txt`를 실행하세요. 로컬 앱은 http://localhost:8501 입니다. 수치 엔진은 이전 버전과 동일합니다.

## 처음 사용하는 방법
1. 왼쪽 Project / 연구 프로젝트 선택 또는 Home의 Open research workspace 클릭.
2. ① Material library: 전해액, 양극, 음극 물성을 등록합니다. 기존 물성을 복제하여 새 레코드를 만들 수 있습니다. 출처, 기준 온도, 방법, 불확실성, 샘플 ID는 사용자가 기록합니다. 기본값은 합성 데이터입니다. 양/음극은 `theta,U_V` CSV를 선택적으로 등록할 수 있습니다 (theta는 SOC가 아니라 Li filling fraction).
3. ② Build & simulate: 저장된 전해액 및 양/음극을 선택하고 구동 조건을 저장합니다. `Run the two synthetic demo scenarios`로 예제를 즉시 실행할 수 있습니다. 새 조건에는 물성의 스냅샷과 실제 입력을 함께 기록합니다. 전해액이 바뀌면 계면 j0 등도 달라질 수 있으므로 임의로 전이하지 마세요. 온도 의존 물성은 자동 환산되지 않습니다. 변경한 조건은 해당 물성의 출처가 아니라 별도의 override로 취급하세요.
4. ③ Compare & report: Run A와 Run B를 선택해 전압, 농도, 변경 입력, 경고를 확인합니다. 동일한 구동 조건에서 기본 상태 검사를 통과한 경우에만 공통 시간에서의 전압 차이와 window capacity 차이를 출력합니다. 서로 다른 종료 시점의 공간 분포는 개별 표시합니다. 비교 결과는 인과적 기여율이 아닙니다. Markdown 보고서, 정확 입력 JSON, history/profile/radial CSV를 ZIP으로 내려받을 수 있습니다.
5. ④ Save / restore: 프로젝트 JSON을 내려받고 다음 세션에 업로드하여 복원합니다. 브라우저 세션 종료/새로고침 전에 반드시 저장하세요. 서버 영구 저장이나 사용자 계정 동기화는 없습니다. 5 MB 복원 제한 및 각 분류 100개 기록 제한. 큰 프로젝트는 보고서 ZIP으로 먼저 보존한 뒤 기록을 정리하세요. 가져온 결과는 다시 계산하여 검증한 것이 아닙니다. SHA-256은 config 변경 확인용이며 결과의 진위나 보안을 보증하지 않습니다.

## 분석 모듈 연결
Build & simulate에서 저장된 조건을 Full-cell, Dimensionless, Global sensitivity, Calibration & holdout 중 하나로 전달할 수 있습니다. 복사본이므로 기존 조건은 변경되지 않습니다. Sensitivity는 분석할 범위/분포를 직접 검토해야 하고, Calibration은 실제 train/holdout 파일을 추가해야 합니다. Full-cell 결과 화면에서 정확 입력과 결과를 프로젝트에 저장할 수 있습니다 (별도 출처 미등록으로 표시). EIS/CA 피팅 결과를 물성으로 자동 변환하지 않습니다. 나머지 분석 결과의 자동 저장은 미구현입니다.

## 검증
- `python test_workspace.py` — 실제 합성 BV full-cell 계산, A/B 비교, cutoff 분리, JSON 왕복, 스냅샷 불변성, 입력 검사, ZIP 무결성 검증.
- `python test_workspace_ui_mock.py` — 모의 Streamlit API로 네 단계의 기본 렌더링과 네 모듈 전달 경로 확인. 실제 UI 동작/브라우저 검증은 아닙니다.
- `examples/workspace_demo.json` — 두 합성 조건과 실제 계산 결과의 저장/복원 예제.
- `examples/workspace_demo_report.zip` — 보고서 출력 예제.

기존 수치 엔진 파일은 v0.15.1과 동일합니다. 실제 Streamlit 브라우저, Windows BAT, 온라인 배포는 이 환경에서 실행하지 못했습니다. 공개 앱에 미공개 연구데이터를 업로드하지 마세요. 실험 검증, kinetics 파라미터 식별성 및 CIET 적용범위 문제는 여전히 남아 있습니다.
