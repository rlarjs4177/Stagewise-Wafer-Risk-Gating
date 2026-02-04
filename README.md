Stagewise-Wafer-Risk-Gating

설비 센서 → 인라인 계측 → 파생 변수 계산으로 이어지는 단계적 위험도 기반 웨이퍼 선별 파이프라인

📘 개요 (Overview)

본 저장소는 반도체 제조 공정에서 제한된 검사 자원(예산·처리량) 하에
고위험(저수율) 웨이퍼를 조기에 선별하기 위한
Stage-wise 위험도 게이팅(Risk Gating) 파이프라인을 구현한 프로젝트입니다.

본 프로젝트는 단순한 수율 예측 정확도 향상이 아니라,
다음과 같은 현장 의사결정 문제를 중심에 둡니다.

“공정이 진행되면서 점점 더 많은 정보가 생길 때,
그 시점에서 실제로 가능한 판단은 무엇인가?”

이를 위해 공정 흐름에 맞춰 Stage 0 → Stage 1 → Stage 2A로 단계를 분리하고,
각 단계에서 그 시점에 존재하는 정보만 사용하여 의사결정을 수행합니다.

🧩 왜 Stage로 나누는가?

반도체 공정에서는 시간이 지남에 따라 확보 가능한 정보의 성격이 달라집니다.

설비 센서 값: 빠르고 싸지만 불확실

인라인 실측 값: 느리지만 신뢰도 높음

파생 계산 값: 해석력은 높지만 가장 늦게 확보됨

Stage 분리는 모델을 나누기 위한 것이 아니라,

의사결정 시점마다 실제로 존재하는 정보만 사용하여
조기 경고 → 재공정 판단 → 최종 게이팅으로 이어지는
현실적인 판단 흐름을 구현하기 위한 설계

입니다.

🏭 Stage 0: 설비 센서 기반 조기 경보 단계

폴더

stage0/
├── stage0_data.csv
└── stage0_inference.py

● 상황

공정이 아직 진행 중이며, 웨이퍼는 설비 내부에 있음

● 입력 (X)

설비 세팅 및 센서 기반 변수 7개
(예: pressure, temperature, dose 등)

● 행동

해당 7개 변수만을 사용하여 1차 수율/위험도 예측

빠른 계산을 통해 위험 신호를 조기에 탐지

● 목적 (운영 의미)

“설비 세팅이 이상하다 → 사고(저수율) 가능성이 높다”

조기 경고(Alarm) 역할

다음 단계에서 집중적으로 볼 웨이퍼 후보 생성

➡️ 빠르고 가벼운 Early Warning 단계

📏 Stage 1: 인라인 계측 기반 위험도 정제 단계

폴더

stage1/
├── stage1_data.csv
└── stage1_inference.py

● 상황

공정 종료 후, 인라인 계측을 통해 실제 값을 실측(Measurement)

● 입력 (X)

Stage 0의 7개 설비 변수

실측된 인라인 계측 변수 3개
(CD, Thickness, Uniformity)

➡️ 총 10개 변수

● 행동

실측 데이터를 포함하여 2차 수율/위험도 예측

Stage 0보다 신뢰도 높은 판단 수행

● 목적 (운영 의미)

“막상 재보니 선폭이 벗어났다 → 수율이 안 나올 가능성이 크다”

재공정(Rework) 여부 판단을 위한 근거 제공

➡️ Measurement 기반 판단 강화 단계

📊 Stage 2A: 파생 변수 포함 최종 게이팅 단계

폴더

stage2a/
├── stage2a_data.csv
└── stage2a_inference.py

● 상황

인라인 계측 데이터를 바탕으로 파생 변수 계산 가능

● 입력 (X)

Stage 1의 10개 변수

계산된 파생 변수:

Etch Rate

Deposition Rate

➡️ 총 12개 변수 활용

※ yield_true는 **정답지(Ground Truth)**로,
모델 입력이 아닌 평가용으로만 사용됩니다.

● 행동

모든 인라인 및 파생 정보를 종합하여 최종 위험도 산출

명백히 저위험인 웨이퍼에 대해 Hard Gating 적용

예:

combined risk score < 0.04
→ 즉시 폐기 또는 다음 단계 배제 (early exit)

● 목적 (운영 의미)

“이 웨이퍼는 회복 가능성이 낮다”

불필요한 후속 검사, 비용, 의사결정 부담 제거

검사 자원을 고위험 후보에 집중

➡️ 운영 효율을 위한 최종 인라인 게이트

📂 전체 프로젝트 구조
Stagewise-Wafer-Risk-Gating/
├── stage0/
│   ├── stage0_data.csv
│   └── stage0_inference.py
├── stage1/
│   ├── stage1_data.csv
│   └── stage1_inference.py
├── stage2a/
│   ├── stage2a_data.csv
│   └── stage2a_inference.py
├── 전체데이터.csv
├── requirements.txt
└── README.md

📌 검증 범위 및 주의사항

본 저장소의 정량적 해석은 Stage 0–Stage 2A 범위로 제한됩니다.

동일 소스 데이터 및 yield_true가 존재하는 구간만을 Core로 사용합니다.

통계적 유의성을 과장하지 않으며, 관측된 경향(signal) 중심으로 해석합니다.

🧩 활용 목적 (Use Cases)

제한된 검사 자원 하에서 웨이퍼 선별 정책 설계

Stage-wise risk score 기반 Top-k 선별 실험

조기 경보(Alarm)–재공정(Rework)–조기 차단(Early Exit) 흐름 분석

후속 Stage(이미지/웨이퍼맵/SEM 등) 확장을 위한 기반 구조

📜 라이선스 (License)

본 프로젝트는 연구 및 실험 목적의 코드로 제공됩니다.
데이터 및 활용 시 관련 조건을 확인하시기 바랍니다.

✍️ Author

김건
Semiconductor stage-wise risk gating research and implementation

📩 Contact: rlarjs4177@naver.com