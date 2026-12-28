# 2026 SKY 학술교류제 · 물류센터 운영 정책 실험 코드

2026년 8월 10일 작업본에서 선별한 Python 스크립트 8개다. 개인 PC에 고정된 경로를 각 파일 기준 상대경로로 바꿨다. 테스트와 이 실행 안내는 정리하면서 추가했다. 서로 다른 시점의 실험이므로 전체를 차례로 실행해도 최종 제출안이나 대회 점수가 자동으로 만들어지지는 않는다.

## 데이터 없이 실행하기

Python 3.11 이상에서 이 폴더로 이동해 아래 명령을 실행한다. 표준 라이브러리만 사용한다.

    python -m unittest -v test_replenishment

테스트는 임시 폴더에 가상 상품 500개를 만든다. v103~106에서 18시 보충 대상을 0개, 5개, 10개, 20개로 바꿨을 때 선정된 상품과 시각을 확인한다. v107은 v104에서 고른 5개만 13시로 앞당기고 495개는 19시로 유지하는지 검사한다.

## 실제 데이터가 필요한 실험

    python -m pip install -r requirements.txt

대회 원자료, 제출표, 채점기와 캐시는 공개본에서 제외했다. 아래 경로는 이 폴더 기준이다. 기존 실험 폴더가 있으면 보충 실험은 중단되므로 별도 작업 복사본을 권장한다.

### 1. 강건한 수요 추정과 정책 생성

    python robust_policy_generator.py --data-dir data --output-dir work/baseline --max-moves 12

data 폴더에 master_data.csv, order_line_history.csv, inventory_snapshot.csv, replenishment_log.csv가 필요하다. 월별 수요 중앙값, 하위 사분위수, 최근 수요를 조합해 일시적인 급증의 영향을 줄인다. 상품 배치, 구역별 보충, 요일별 인력 정책과 별도의 진단표를 출력한다.

### 2. 재배치 범위와 비용 비교

- optimize_all_skus.py — data/학술교류제 자료.xlsx에서 앞의 네 CSV와 같은 이름의 시트를 읽는다. 초기 배치와 무작위 이웃 탐색을 거쳐 work/relayout_intermediate에 진단표를 저장한다. 본인이 생성한 캐시만 사용하고 입력 변경 시 새 작업 폴더에서 실행한다.
- optimize_cost_aware_partial.py — 위 진단표를 받아 이동 수를 200~300개로 달리한 탐색 실험을 비교한다. 12개 제한을 고려한 별도 실험과 구분한다.
- rank_replenishment_candidates.py — 환경변수 TASK_PLAN_PATH에 재배치 계획 CSV 경로를 지정하면 보충 후보를 평가한다.
- optimize_v162_destinations_milp.py — 첫 스크립트가 만든 캐시와 data/v162_로 시작하는 한 폴더의 sku_location_plan.csv를 읽는다. 원래 파일명은 유지했지만 구현은 무작위 초기화와 이동·교환 탐색을 사용한다. 전역 최적성은 보장하지 않는다.

### 3. 보충 시각 실험 순서

1. create_v102_sku_feature_optimized.py — 같은 엑셀 파일과 data/v96_현재고득점_13-12-19-19-19-19 안의 worker_schedule.csv, sku_location_plan.csv를 사용해 상품별 보충 근거표를 만든다.
2. create_v103_v106_sparse_exceptions.py — 수요, 피크 수요, 결품 영향, 재고 커버 위험, 안정 수요, 지연 취소를 평가하고 보충 간섭을 감점한다. 예외 품목 수를 바꾼 네 가지 안을 생성한다.
3. create_v107_top5_at13.py — v104의 예외 상품을 유지하고 시간만 바꿔 피크 전 보충 효과를 비교한다.
