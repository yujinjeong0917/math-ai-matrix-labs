# 11장. 같은 데이터로 시계열 모델 비교하기

<!-- sync:start -->
> [시계열 예측](https://github.com/yujinjeong0917/math-ai-matrix-labs/tree/main/time-series) 트랙 · 전체 목차는 [저장소 README](https://github.com/yujinjeong0917/math-ai-matrix-labs)
> 웹 챕터: [시계열 모델 비교: 지수평활, ARIMA, TimesFM, Chronos 중 누가 이길까요?](https://math.weavailai.com/tracks/time-series/11-model-comparison.html)

```bash
uv sync   # 저장소 루트에서 한 번
uv run pytest -q time-series/ch11_same_data_showdown
```

| 파일 | 하는 일 |
|---|---|
| `analysis.py` | 11장. showdown.py의 오차를 평균, 중앙값, 날짜 묶음으로 다시 읽고 차이가 우연일 수 있는지 따진다. 표준 라이브러리만 쓴다. |
| `run_models.py` | TimesFM 2.5와 Chronos-2를 돌려 예측을 predictions.json에 저장한다. |
| `showdown.py` | 11장. 같은 데이터, 같은 구간에서 예측 방법을 비교한다. 표준 라이브러리만 쓴다. |
<!-- sync:end -->

지난주 같은 요일 값, 지수평활, 계절 AR, TimesFM 2.5, Chronos-2에 같은 과거 730일을 주고 다음 14일을 맞히게 합니다. 위키백과 문서 다섯 개의 하루 조회수와 서울 하루 평균 기온, 2026년 시작일 12개를 씁니다.

## 실행

```bash
python3 showdown.py        # 데이터별 MASE, 이긴 구간 수, 80% 구간 적중률
python3 analysis.py        # 중앙값, 날짜 묶음 부호 검정, 부트스트랩, Weather 문서, 누출 예시
python3 -m unittest -q
```

세 명령 모두 표준 라이브러리만 씁니다. 두 모델의 예측을 새로 만들려면 `pip install timesfm==3.0.2 chronos-forecasting==2.3.2 torch` 뒤에 `python3 run_models.py`를 실행합니다. 가중치를 내려받습니다.

## 기대 출력

`showdown.py`

```text
구간 12 예측 길이 14 과거 730
MASE                  weather     calculus           ml        korea  calculus_ko   seoul_temp       평균
seasonal-naive          2.796        0.795        2.452        1.076        0.452        0.926    1.416
ets                     2.240        0.664        2.578        0.997        0.451        0.919    1.308
seasonal-ar             2.677        0.757        2.363        0.966        0.511        0.857    1.355
timesfm-2.5             2.376        0.497        2.062        0.822        0.385        0.617    1.126
chronos-2               2.271        0.468        2.061        0.857        0.428        0.598    1.114
ets 기준선보다 나은 구간 43 / 72
seasonal-ar 기준선보다 나은 구간 37 / 72
timesfm-2.5 기준선보다 나은 구간 59 / 72
chronos-2 기준선보다 나은 구간 56 / 72
timesfm-2.5 80% 구간 적중 {'weather': 0.726, 'calculus': 0.744, 'ml': 0.732, 'korea': 0.821, 'calculus_ko': 0.792, 'seoul_temp': 0.863} 전체 0.78
chronos-2 80% 구간 적중 {'weather': 0.827, 'calculus': 0.821, 'ml': 0.696, 'korea': 0.815, 'calculus_ko': 0.78, 'seoul_temp': 0.881} 전체 0.804
```

`analysis.py`의 앞부분

```text
평균이 가장 작은 방법 {'weather': 'ets', 'calculus': 'chronos-2', 'ml': 'chronos-2', 'korea': 'timesfm-2.5', 'calculus_ko': 'timesfm-2.5', 'seoul_temp': 'chronos-2'}
중앙값이 가장 작은 방법 {'weather': 'ets', 'calculus': 'chronos-2', 'ml': 'chronos-2', 'korea': 'timesfm-2.5', 'calculus_ko': 'timesfm-2.5', 'seoul_temp': 'timesfm-2.5'}
seasonal-naive  평균 1.416 중앙값 1.093 ML 3월 구간 빼면 1.131 72구간 중 1등 5
ets             평균 1.308 중앙값 0.909 ML 3월 구간 빼면 1.015 72구간 중 1등 12
seasonal-ar     평균 1.355 중앙값 0.884 ML 3월 구간 빼면 1.081 72구간 중 1등 7
timesfm-2.5     평균 1.126 중앙값 0.77 ML 3월 구간 빼면 0.864 72구간 중 1등 20
chronos-2       평균 1.114 중앙값 0.824 ML 3월 구간 빼면 0.85 72구간 중 1등 28
timesfm-2.5 - seasonal-naive: 구간 59/72, 날짜 12/12, 부호검정 p=0.000, 평균 차이 -0.290, 95% 구간 (-0.389, -0.195) (-0.403, -0.191) (-0.399, -0.191)
chronos-2 - seasonal-naive: 구간 56/72, 날짜 12/12, 부호검정 p=0.000, 평균 차이 -0.302, 95% 구간 (-0.407, -0.2) (-0.419, -0.208) (-0.422, -0.205)
ets - seasonal-naive: 구간 43/72, 날짜 8/12, 부호검정 p=0.388, 평균 차이 -0.108, 95% 구간 (-0.218, -0.004) (-0.213, 0.001) (-0.192, -0.02)
seasonal-ar - seasonal-naive: 구간 37/72, 날짜 7/12, 부호검정 p=0.774, 평균 차이 -0.061, 95% 구간 (-0.141, 0.024) (-0.141, 0.019) (-0.15, 0.022)
timesfm-2.5 - ets: 구간 52/72, 날짜 10/12, 부호검정 p=0.039, 평균 차이 -0.182, 95% 구간 (-0.288, -0.065) (-0.282, -0.056) (-0.259, -0.08)
chronos-2 - ets: 구간 52/72, 날짜 10/12, 부호검정 p=0.039, 평균 차이 -0.194, 95% 구간 (-0.276, -0.112) (-0.267, -0.113) (-0.255, -0.131)
chronos-2 - timesfm-2.5: 구간 42/72, 날짜 8/12, 부호검정 p=0.388, 평균 차이 -0.012, 95% 구간 (-0.067, 0.032) (-0.068, 0.041) (-0.062, 0.037)
```

`95% 구간` 뒤의 세 쌍은 이웃한 날짜를 1개, 2개, 3개씩 묶어 다시 뽑은 결과입니다.

## 읽을 때 주의할 점

- 같은 날짜의 여섯 시계열은 같은 일을 함께 겪을 수 있어 72개를 서로 독립인 증거로 세지 않습니다. 날짜별 평균 12개로 검정합니다. 시험 구간은 겹치지 않지만 과거 730일은 시작일끼리 많이 겹칩니다.
- Machine learning 문서의 3월 2일 구간은 조회수가 치솟아 모든 방법의 MASE가 19를 넘습니다. 평균과 중앙값을 함께 보세요.
- `seasonal-ar`은 요일 차분에 AR(14)를 맞춘 고정 차수 모형입니다. 자동 ARIMA의 성적으로 읽지 마세요. `ets`는 추세가 없고 계수를 격자에서 고릅니다.
- 시계열 6개, 하루 간격, 예측 14일의 결과입니다. TimesFM 2.5는 2023년 11월까지의 위키백과 조회수로 학습했습니다.
- 누출 예시는 어제와 내일 값을 본 채우기와 미래를 못 보는 기준선을 비교한 것입니다. 앞의 숫자는 예측 성능이 아닙니다.

데이터: Wikimedia Analytics API(하루 조회수, user), Open-Meteo Historical Weather API(CC BY 4.0). 2026-12-30에 받았습니다.
