# 9장. TimesFM

<!-- sync:start -->
> [시계열 예측](https://github.com/yujinjeong0917/math-ai-matrix-labs/tree/main/time-series) 트랙 · 전체 목차는 [저장소 README](https://github.com/yujinjeong0917/math-ai-matrix-labs)
> 웹 챕터: [TimesFM: 처음 보는 데이터도 학습 없이 예측할 수 있을까요?](https://math.weavailai.com/tracks/time-series/09-timesfm.html)

```bash
uv sync   # 저장소 루트에서 한 번
uv run pytest -q time-series/ch09_timesfm
```

| 파일 | 하는 일 |
|---|---|
| `run_model.py` | 과거 길이를 바꿔 가며 TimesFM 2.5를 돌리고 가운데 값(중앙값)과 10%, 90% 분위수를 predictions.json에 저장한다. |
| `timesfm_check.py` | 9장. TimesFM이 시계열을 읽는 방법과 과거 길이별 오차. 표준 라이브러리만 쓴다. |
<!-- sync:end -->

처음 보는 데이터를 학습 없이 예측할 때 과거 길이가 오차를 얼마나 바꾸는지 잽니다. 위키백과 문서 다섯 개의 하루 조회수와 서울 하루 평균 기온을 쓰고, 2026년에 시작일 12개를 잡아 14일씩 예측합니다.

## 실행

```bash
python3 timesfm_check.py   # 저장된 예측으로 오차를 계산 (표준 라이브러리만)
python3 -m unittest -q
```

예측을 새로 만들려면 `pip install timesfm==3.0.2 torch` 뒤에 `python3 run_model.py`를 실행합니다. 모델 가중치 약 0.9GB를 내려받습니다.

## 기대 출력

```text
730일 패치 23 토큰 쌍 532900 -> 529
256일 예측 반복: 출력 128이면 2 번, 32면 8 번
표준화 140.0 28.28 [-1.41, -0.71, 0.0, 0.71, 1.41] 되돌리기 z=2 -> 196.6
과거            weather     calculus           ml        korea  calculus_ko   seoul_temp      평균 80%구간
14              2.305        0.794        2.335        0.959        0.431        0.739   1.260 0.751
28              2.415        0.706        2.220        0.944        0.439        0.834   1.260 0.757
56              2.416        0.718        2.211        0.876        0.455        0.838   1.253 0.756
112             2.409        0.581        2.085        0.840        0.449        0.772   1.189 0.8
365             2.314        0.557        2.099        0.830        0.426        0.699   1.154 0.797
730             2.376        0.497        2.062        0.822        0.385        0.617   1.126 0.78
지난주           2.796        0.795        2.452        1.076        0.452        0.926   1.416
730일 TimesFM이 지난주 값보다 나은 구간 59 / 72
14일 TimesFM이 지난주 값보다 나은 구간 46 / 72
3월 초 Machine learning 구간을 뺀 평균: 지난주 1.131 14일 0.992 730일 0.864
```

## 읽을 때 주의할 점

시계열 6개, 구간 72개의 결과입니다. TimesFM 2.5는 2023년 11월까지의 위키백과 조회수로 학습했으니 조회수는 이 모델에 익숙한 분야입니다. 시험 구간은 모델 공개 뒤인 2026년입니다.

데이터: Wikimedia Analytics API(하루 조회수, user), Open-Meteo Historical Weather API(CC BY 4.0). 2026-12-30에 받았습니다.
