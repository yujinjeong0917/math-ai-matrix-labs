# 10장. Chronos의 토큰화와 Moirai의 any-variate attention

<!-- sync:start -->
> [시계열 예측](https://github.com/yujinjeong0917/math-ai-matrix-labs/tree/main/time-series) 트랙 · 전체 목차는 [저장소 README](https://github.com/yujinjeong0917/math-ai-matrix-labs)
> 웹 챕터: [Chronos와 Moirai: 숫자를 단어처럼 읽을 수 있을까요?](https://math.weavailai.com/tracks/time-series/10-chronos-moirai.html)

```bash
cd time-series/ch10_chronos_moirai
python3 -m unittest -q   # 표준 라이브러리만 사용
```

| 파일 | 하는 일 |
|---|---|
| `chronos_tokens.py` | 10장. 첫 Chronos가 숫자를 토큰으로 바꾸는 방법, 패치 수, any-variate attention의 짝 수. 표준 라이브러리만 쓴다. |
<!-- sync:end -->

첫 Chronos가 숫자를 칸 번호로 바꾸는 계산을 실제 조회수와 기온에 해 봅니다. 패치를 쓰면 토큰이 얼마나 줄고, 여러 변량을 한 줄로 이으면 짝이 얼마나 느는지도 셉니다.

## 실행

```bash
python3 chronos_tokens.py   # 표준 라이브러리만
python3 -m unittest -q
```

## 기대 출력

```text
간격 0.00733 어휘 4096
평균 절댓값 140.0 나눈 값 [0.714, 0.857, 1.0, 1.143, 1.286] 구간 번호 [2144, 2163, 2183, 2202, 2222] 되돌린 값 [100.0, 119.5, 140.1, 159.6, 180.1]
원래 단위 간격 1.03 140.0과 140.4의 번호 2183 2183 141.0은 2184
weather      {'scale': 6431.75, 'step': 47.14, 'values': 503, 'bins': 238, 'err': 11.53, 'daily': 750.72}
calculus     {'scale': 1570.24, 'step': 11.51, 'values': 404, 'bins': 102, 'err': 2.88, 'daily': 131.4}
ml           {'scale': 2179.96, 'step': 15.98, 'values': 447, 'bins': 116, 'err': 3.82, 'daily': 336.39}
korea        {'scale': 1284.33, 'step': 9.41, 'values': 355, 'bins': 95, 'err': 2.25, 'daily': 98.14}
calculus_ko  {'scale': 35.16, 'step': 0.26, 'values': 85, 'bins': 85, 'err': 0.06, 'daily': 10.34}
seoul_temp   {'scale': 17.39, 'step': 0.13, 'values': 266, 'bins': 224, 'err': 0.03, 'daily': 1.52}
켈빈         {'scale': 289.58, 'step': 2.12, 'values': 266, 'bins': 22, 'err': 0.52, 'daily': 1.52}
Calculus에서 한 번호에 모인 값 2184 [1578, 1579, 1580, 1581, 1582, 1583, 1584, 1585, 1586, 1587] 두 값 이상 모인 번호 85
서울 마지막 14일 섭씨 [20.5, 20.8, 21.7, 18.0, 16.4, 17.1, 19.4, 16.6, 16.1, 17.1, 17.6, 18.7, 19.5, 21.8] 번호 [2207, 2210, 2217, 2188, 2175, 2181, 2199, 2177, 2173, 2181, 2185, 2193, 2199, 2218]
켈빈 번호 [2185, 2185, 2185, 2184, 2183, 2183, 2184, 2183, 2183, 2183, 2183, 2184, 2184, 2185] 되돌린 섭씨 [20.8, 20.8, 20.8, 18.7, 16.6, 16.6, 18.7, 16.6, 16.6, 16.6, 16.6, 18.7, 18.7, 20.8]
ML 최댓값 22017 평균 절댓값 2622 배수 8.4 잘림 False 상한 39335
512 일 토큰 512 -> 32 짝 262144 -> 1024 여섯 변량 192 36864
730 일 토큰 730 -> 46 짝 532900 -> 2116 여섯 변량 276 76176
Chronos-2 80% 구간 적중 0.804
```

## 읽을 때 주의할 점

- 양자화 토큰은 첫 Chronos(T5 버전)만 씁니다. Chronos-Bolt, 2, 3은 패치 16을 읽습니다.
- 칸 4,094개와 어휘 4,096개는 논문의 설명입니다. 공식 패키지 `chronos-forecasting` 2.3.2의 코드는 대푯값을 4,093개 만들고 번호 앞에 특수 표시 자리를 두어, 여기서 구한 번호보다 2~3이 큽니다. 칸의 폭은 둘 다 약 0.0073입니다.
- 짝의 수는 모든 토큰이 서로를 본다고 센 값입니다. 실제 실행 시간은 모델 크기와 하드웨어에 따라 달라집니다.
- `predictions.json`은 11장 `ch11_same_data_showdown/run_models.py`가 만든 Chronos-2 예측입니다. 첫 Chronos와 Moirai는 실행하지 않았습니다.

데이터: Wikimedia Analytics API(하루 조회수, user), Open-Meteo Historical Weather API(CC BY 4.0). 2026-12-30에 받았습니다.
