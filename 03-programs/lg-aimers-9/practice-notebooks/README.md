# LG Aimers 9기 · 투구 제구 성공 확률 예측

[DACON 온라인 해커톤](https://dacon.io/competitions/official/236743/overview/evaluation) · 2026년 8월 작업본

투구 직전까지 알 수 있는 정보로 제구 성공 확률을 추정했다. 선수별 과거 기록의 표본 크기, 투타 손잡이 조합, 볼카운트와 경기 상황을 반영하고 L2 정규화 로지스틱 회귀를 사용했다. 시즌을 기준으로 학습과 검증을 분리했다.

## 검증 결과

2023년까지 1,221,585건을 학습하고 2024년 253,507건을 검증했다. v4를 다시 실행한 결과다.

| Brier 오차 ↓ | Log loss ↓ | ROC AUC ↑ |
| ---: | ---: | ---: |
| 0.248680 | 0.690507 | 0.540416 |

Brier 오차는 예측 확률과 실제 결과의 평균 제곱 차이다. 모든 투구에 0.5를 부여한 기준값 0.25보다 0.001320 낮았다. 이 수치는 로컬 검증 결과이며 대회 리더보드 점수와 구분한다.

## 재현 방법

이 폴더에서 Python 3.12 가상 환경을 만들고, 이용 권한이 있는 학습 파일을 work/open/data/train.csv에 둔다. 원본 데이터와 학습된 모델은 저장소에 포함하지 않았다.

    python -m pip install -r requirements.txt
    python train_submission_v4.py --validate

검증 시 SciPy에서 iprint 옵션을 인식하지 못한다는 경고가 있었으며 학습과 지표 계산은 완료됐다. 비교 실험은 train_submission_v1.py --validate와 evaluate_v4_candidates.py로 실행할 수 있다.

## 전체 학습과 추론 파일 구성

    python train_submission_v4.py
    python package_submit_v5.py

첫 명령은 outputs/submit(v4)_build/model 아래에 학습 결과를 만든다. 두 번째는 v4 모델과 추론 스크립트를 outputs/submit(v5).zip으로 묶는다. v5는 압축 구조를 변경한 버전이다. 공개용 폴더 구조에 맞춰 패키징 스크립트의 파일 경로를 수정했다.

직접 만든 ZIP을 별도 폴더에 풀고 data/test.csv 및 data/sample_submission.csv를 추가한 뒤 그 폴더에서 python script.py를 실행하면 output/submission.csv를 생성한다. 신뢰할 수 있는 환경에서 직접 학습한 모델만 불러온다.

requirements.txt는 로컬 검증 환경용이다. submission_requirements_v4.txt는 당시 대회 실행 환경의 기본 패키지를 가정한 제출용 파일이다. 두 환경에서 생성한 모델의 호환성은 별도로 확인해야 한다.
