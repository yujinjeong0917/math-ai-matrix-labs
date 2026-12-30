# 0장. 회귀로 시계열 예측하기

<!-- sync:start -->
> [시계열 예측](https://github.com/yujinjeong0917/math-ai-matrix-labs/tree/main/time-series) 트랙 · 전체 목차는 [저장소 README](https://github.com/yujinjeong0917/math-ai-matrix-labs)
> 웹 챕터: [시계열 예측(time series forecasting)과 회귀: 내일 값도 직선으로 맞힐 수 있을까요?](https://math.weavailai.com/tracks/time-series/00-regression-forecasting.html)

```bash
cd time-series/ch00_regression_forecasting
python3 -m unittest -q   # 표준 라이브러리만 사용
```

| 파일 | 하는 일 |
|---|---|
| `regression.py` | 0장. 날짜를 x로 둔 최소제곱 직선과 요일 더미로 예측한다. 표준 라이브러리만 쓴다. |
<!-- sync:end -->

날짜를 x로 둔 최소제곱 직선과, 요일 더미를 넣은 회귀로 다음 14일을 예측합니다. 위키백과 문서 다섯 개의 하루 조회수와 서울 하루 평균 기온을 쓰고, 2026년에 시작일 12개를 잡습니다.

## 실행

```bash
python3 regression.py      # 손계산, 요일별 잔차, 데이터별 MASE, 섞은 시험과 시간순 시험
python3 -m unittest -q
```

표준 라이브러리만 씁니다.

## 기대 출력

```text
손계산 직선: 절편 7.9 기울기 1.7 6일째 18.1
카페: 쿠폰만 [120.0, 50.0] 쿠폰과 주말 [100.0, 10.0, 80.0]
Calculus 2026-08-17 하루 기울기 1.82 요일별 잔차(월~일) [59, 77, 37, 28, -27, -82, -92] 2주 MAE {'line': 224.2, 'dummy': 208.0, 'naive': 215.4}
Calculus 2026-09-14 하루 기울기 7.56 요일별 잔차(월~일) [72, 138, 80, 71, -38, -153, -172] 2주 MAE {'line': 143.5, 'dummy': 166.8, 'naive': 106.1}
Calculus 2026-10-12 하루 기울기 -2.56 요일별 잔차(월~일) [39, 125, 113, 106, 2, -191, -195] 2주 MAE {'line': 140.2, 'dummy': 68.0, 'naive': 86.9}
Calculus 2026-11-09 하루 기울기 -2.97 요일별 잔차(월~일) [34, 121, 83, 123, 27, -198, -189] 2주 MAE {'line': 158.0, 'dummy': 59.1, 'naive': 108.8}
Calculus 10/12 더미 계수(화~일, 월요일 기준) [85, 73, 65, -41, -234, -239]
MASE          weather     calculus           ml        korea  calculus_ko   seoul_temp     평균
line            2.863        1.022        3.215        1.288        0.495        0.922    1.634
dummy           3.010        0.933        3.051        1.281        0.521        0.973    1.628
naive           2.796        0.795        2.452        1.076        0.452        0.926    1.416
더미가 직선보다 나은 구간 {'weather': 1, 'calculus': 9, 'ml': 10, 'korea': 6, 'calculus_ko': 5, 'seoul_temp': 1} / 12씩
시간순 {'weather': 3.01, 'calculus': 0.93, 'ml': 3.05, 'korea': 1.28, 'calculus_ko': 0.52, 'seoul_temp': 0.97} 1.628
섞기   {'weather': 2.05, 'calculus': 0.63, 'ml': 3.06, 'korea': 0.88, 'calculus_ko': 0.42, 'seoul_temp': 0.76} 1.3
섞은 쪽의 오차가 더 작은 구간 55 / 72
```

## 읽을 때 주의할 점

- 맞추는 기간 8주는 미리 정한 값입니다. 시험 오차를 보고 기간을 고르면 그 오차는 더 이상 시험 성적이 아닙니다.
- 섞은 시험과 시간순 시험은 학습 날 수(56일)와 채점 날짜(마지막 14일)가 같습니다. 섞은 쪽은 채점할 날의 앞뒤 날짜를 볼 수 있습니다.
- 카페 쿠폰 예시의 숫자는 가상입니다. 주말 말고 다른 교란이 없다고 두고 만들었습니다.
- 시계열 6개, 하루 간격, 예측 14일의 결과입니다.

데이터: Wikimedia Analytics API(하루 조회수, user), Open-Meteo Historical Weather API(CC BY 4.0). 2026-12-30에 받았습니다.
