# 12장. 시계열 파운데이션 모델 도입 판단

<!-- sync:start -->
> [시계열 예측](https://github.com/yujinjeong0917/math-ai-matrix-labs/tree/main/time-series) 트랙 · 전체 목차는 [저장소 README](https://github.com/yujinjeong0917/math-ai-matrix-labs)
> 웹 챕터: [시계열 파운데이션 모델 도입: 우리 일에 써도 될까요?](https://math.weavailai.com/tracks/time-series/12-adoption-limits.html)

```bash
cd time-series/ch12_adoption_limits
python3 -m unittest -q   # 표준 라이브러리만 사용
```

| 파일 | 하는 일 |
|---|---|
| `adoption.py` | 12장. 요약 방법에 따라 순위가 바뀌는지, 과거 승자를 고르는 규칙이 통하는지, 행동을 넣은 예측은 무엇이 다른지 본다. 표준 라이브러리만 쓴다. |
| `showdown.py` | 11장. 같은 데이터, 같은 구간에서 예측 방법을 비교한다. 표준 라이브러리만 쓴다. |
<!-- sync:end -->

11장의 예측 결과를 평균, 중앙값, 단위를 맞추지 않은 MAE로 다시 모으면 순위가 어떻게 되는지 봅니다. 0이 많은 판매에서 지표가 승자를 바꾸는 예와, 할인이라는 행동을 넣은 가상 가게의 예측도 계산합니다.

## 실행

```bash
python3 adoption.py   # 표준 라이브러리만
python3 -m unittest -q
```

## 기대 출력

```text
seasonal-naive  {'mean': 1.416, 'median': 1.093, 'raw': 534.297}
ets             {'mean': 1.308, 'median': 0.909, 'raw': 467.091}
seasonal-ar     {'mean': 1.355, 'median': 0.884, 'raw': 516.275}
timesfm-2.5     {'mean': 1.126, 'median': 0.77, 'raw': 440.804}
chronos-2       {'mean': 1.114, 'median': 0.824, 'raw': 432.613}
timesfm-2.5 80% 구간 0.78 {'weather': 0.73, 'calculus': 0.74, 'ml': 0.73, 'korea': 0.82, 'calculus_ko': 0.79, 'seoul_temp': 0.86}
chronos-2 80% 구간 0.804 {'weather': 0.83, 'calculus': 0.82, 'ml': 0.7, 'korea': 0.82, 'calculus_ko': 0.78, 'seoul_temp': 0.88}
앞 6번에서 고른 방법 {'weather': 'ets', 'calculus': 'chronos-2', 'ml': 'timesfm-2.5', 'korea': 'timesfm-2.5', 'calculus_ko': 'timesfm-2.5', 'seoul_temp': 'chronos-2'} 뒤 6번 0.746 {'seasonal-naive': 0.964, 'ets': 0.934, 'seasonal-ar': 0.928, 'timesfm-2.5': 0.711, 'chronos-2': 0.745}
간헐 수요 예측 0 MAE 1.0 RMSE 2.24 합계 0
간헐 수요 예측 1 MAE 1.6 RMSE 2.0 합계 10
행동 계수 [50.0, 19.9, -9.6] 과거 평균 55.4 할인한 날 104
매일 할인 [69.9, 60.3, 60.3, 60.3, 60.3, 60.3, 60.3] 432 할인 없음 [50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0] 350 차이 82 8일째 줄어드는 몫까지 72
```

## 읽을 때 주의할 점

- `showdown.py`, `series.json`, `predictions.json`은 11장 `ch11_same_data_showdown`의 사본입니다.
- `raw`는 단위를 맞추지 않은 MAE라 조회수가 큰 Weather와 Machine learning 문서가 결과를 좌우합니다.
- "앞 6번에서 고른 방법"은 시작일 여섯 개씩만 쓴 작은 시험입니다. 모델을 골라 쓰는 방법 전체가 소용없다는 뜻이 아닙니다.
- 간헐 수요와 가게 판매는 가상 데이터입니다(시드 12). 할인한 날을 동전 던지기로 정했기 때문에 계수를 할인의 효과로 읽을 수 있습니다. 실제 기록에서는 할인한 날과 하지 않은 날이 처음부터 다를 수 있습니다.

데이터: Wikimedia Analytics API(하루 조회수, user), Open-Meteo Historical Weather API(CC BY 4.0). 2026-12-30에 받았습니다.
