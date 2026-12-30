# 4장. ARIMA와 SARIMA

<!-- sync:start -->
> [시계열 예측](https://github.com/yujinjeong0917/math-ai-matrix-labs/tree/main/time-series) 트랙 · 전체 목차는 [저장소 README](https://github.com/yujinjeong0917/math-ai-matrix-labs)
> 웹 챕터: [ARIMA와 SARIMA: 과거 값과 지난 실수를 몇 개까지 써야 할까요?](https://math.weavailai.com/tracks/time-series/04-arima.html)

```bash
cd time-series/ch04_arima
python3 -m unittest -q   # 표준 라이브러리만 사용
```

| 파일 | 하는 일 |
|---|---|
| `arima.py` | 4장. AR, MA, I를 손으로 계산하고 계수 개수를 바꿔 가며 실제 데이터를 예측한다. 표준 라이브러리만 쓴다. |
<!-- sync:end -->

AR, MA, 차분을 작은 숫자로 계산하고, 요일 차분에 AR 계수를 1~56개까지 붙여 과거 오차와 미래 오차가 어떻게 달라지는지 잽니다. 위키백과 문서 다섯 개의 하루 조회수와 서울 하루 평균 기온, 2026년 시작일 12개, 14일 예측입니다.

## 실행

```bash
python3 arima.py           # 약 9초, 표준 라이브러리만
python3 -m unittest -q
```

## 기대 출력(일부)

```text
AR(1) [110.0, 105.0, 102.5, 101.25]
MA(1) ([(100.0, 20.0), (110.0, -6.0)], 97.0)
AIC 연습 166.9 170.9
차수   과거 한 걸음 오차  미래 14일 MASE  지난주 값보다 나은 구간  AIC가 고른 횟수
   1        1.516           1.398           36 / 72          0
  14        1.229           1.355           37 / 72          0
  56        1.068           1.541           36 / 72         61
AIC로 고른 차수의 미래 MASE 1.586
ARIMA(0,1,1)(0,1,1)7 1.355 나은 구간 40 / 72
지난주 값 1.416
```

## 읽을 때 주의할 점

- 과거 오차는 한 걸음 앞 오차의 RMSE를, 미래 오차는 14일 평균 절대 오차를 같은 분모(지난주 값의 과거 평균 오차)로 나눈 값입니다. 두 열의 크기를 서로 견주지 말고 각 열 안에서 비교하세요.
- 과거 오차와 AIC는 차수가 달라도 같은 667일로 계산합니다. 예측에 쓰는 계수는 11장 `seasonal_ar`과 같은 방식(차수마다 쓸 수 있는 날을 모두 사용)으로 맞춥니다. 그래서 p=14의 1.355는 11장 값과 같습니다.
- `ARIMA(0,1,1)(0,1,1)7`의 두 계수는 0부터 0.9까지 0.1 간격에서 고릅니다. 계절 계수는 끝값 0.9를 자주 골랐습니다. 최대우도로 맞추는 통계 패키지와는 숫자가 조금 다를 수 있습니다.
- p=28과 56의 평균이 나빠진 까닭은 대부분 Machine learning 문서의 급등 뒤 두 구간입니다.

데이터: Wikimedia Analytics API(하루 조회수, user), Open-Meteo Historical Weather API(CC BY 4.0). 2026-12-30에 받았습니다.
