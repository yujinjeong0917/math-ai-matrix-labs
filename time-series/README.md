# 시계열 예측

[저장소 전체 목차](https://github.com/yujinjeong0917/math-ai-matrix-labs) · [웹에서 이 트랙 보기](https://math.weavailai.com/tracks/time-series/00-regression-forecasting.html) · 장 13개

## 실행

```bash
uv sync   # 저장소 루트에서 한 번
uv run pytest -q time-series   # 2/13장만 `uv` 환경 필요
```

## 장 목록

| 폴더 | 웹 챕터 제목 | 웹 |
|---|---|---|
| [`ch00_regression_forecasting/`](ch00_regression_forecasting/) | 시계열 예측(time series forecasting)과 회귀: 내일 값도 직선으로 맞힐 수 있을까요? | [웹 챕터](https://math.weavailai.com/tracks/time-series/00-regression-forecasting.html) |
| [`ch01_spurious_regression/`](ch01_spurious_regression/) | 자기상관(autocorrelation)과 가성회귀(spurious regression): 관계없는 두 선이 왜 닮아 보일까요? | [웹 챕터](https://math.weavailai.com/tracks/time-series/01-spurious-regression.html) |
| [`ch02_stationarity_differencing/`](ch02_stationarity_differencing/) | 정상성(stationarity)과 단위근(unit root): 계속 오르는 선은 왜 그대로 예측하면 안 될까요? | [웹 챕터](https://math.weavailai.com/tracks/time-series/02-stationarity-differencing.html) |
| [`ch03_exponential_smoothing/`](ch03_exponential_smoothing/) | 지수평활(exponential smoothing): 지난주 값을 그대로 쓰는 방법을 이길 수 있을까요? | [웹 챕터](https://math.weavailai.com/tracks/time-series/03-exponential-smoothing.html) |
| [`ch04_arima/`](ch04_arima/) | ARIMA와 SARIMA: 과거 값과 지난 실수를 몇 개까지 써야 할까요? | [웹 챕터](https://math.weavailai.com/tracks/time-series/04-arima.html) |
| [`ch05_econometrics_iv_var/`](ch05_econometrics_iv_var/) | 계량경제학의 도구변수(IV)와 VAR: 가격을 올려서 판매가 늘었을까요? | [웹 챕터](https://math.weavailai.com/tracks/time-series/05-econometrics-iv-var.html) |
| [`ch06_kalman_state_space/`](ch06_kalman_state_space/) | 상태공간 모형(state space model)과 칼만 필터: 예상과 측정 중 어느 쪽을 믿을까요? | [웹 챕터](https://math.weavailai.com/tracks/time-series/06-kalman-state-space.html) |
| [`ch07_deepar_quantile/`](ch07_deepar_quantile/) | DeepAR와 분위수 예측(quantile forecasting): 내일 값을 하나로만 말해도 될까요? | [웹 챕터](https://math.weavailai.com/tracks/time-series/07-deepar-quantile.html) |
| [`ch08_transformer_dlinear/`](ch08_transformer_dlinear/) | 시계열 트랜스포머와 DLinear: 더 큰 모델이면 더 잘 맞힐까요? | [웹 챕터](https://math.weavailai.com/tracks/time-series/08-transformer-dlinear.html) |
| [`ch09_timesfm/`](ch09_timesfm/) | TimesFM: 처음 보는 데이터도 학습 없이 예측할 수 있을까요? | [웹 챕터](https://math.weavailai.com/tracks/time-series/09-timesfm.html) |
| [`ch10_chronos_moirai/`](ch10_chronos_moirai/) | Chronos와 Moirai: 숫자를 단어처럼 읽을 수 있을까요? | [웹 챕터](https://math.weavailai.com/tracks/time-series/10-chronos-moirai.html) |
| [`ch11_same_data_showdown/`](ch11_same_data_showdown/) | 시계열 모델 비교: 지수평활, ARIMA, TimesFM, Chronos 중 누가 이길까요? | [웹 챕터](https://math.weavailai.com/tracks/time-series/11-model-comparison.html) |
| [`ch12_adoption_limits/`](ch12_adoption_limits/) | 시계열 파운데이션 모델 도입: 우리 일에 써도 될까요? | [웹 챕터](https://math.weavailai.com/tracks/time-series/12-adoption-limits.html) |
