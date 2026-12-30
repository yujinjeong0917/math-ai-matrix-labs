"""11장. 같은 데이터, 같은 구간에서 예측 방법을 비교한다. 표준 라이브러리만 쓴다.
predictions.json은 run_models.py가 저장한 TimesFM 2.5, Chronos-2의 예측이다."""
import json, math
from pathlib import Path
HERE = Path(__file__).parent
M = 7  # 요일 주기


def seasonal_naive(y, h):
    return [y[len(y) - M + i % M] for i in range(h)]


def solve(a, b):
    n = len(b); a = [r[:] + [v] for r, v in zip(a, b)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(a[r][i])); a[i], a[p] = a[p], a[i]
        for r in range(n):
            if r != i:
                f = a[r][i] / a[i][i]
                a[r] = [x - f * z for x, z in zip(a[r], a[i])]
    return [a[i][n] / a[i][i] for i in range(n)]


def seasonal_ar(y, h, lags=range(1, 15), ridge=1e-6):
    """요일 차분(y_t - y_{t-7})에 AR(14)를 최소제곱으로 맞춘 예측. ARIMA(14,0,0)(0,1,0)7과 같은 꼴이다."""
    d = [y[t] - y[t - M] for t in range(M, len(y))]
    L = list(lags); s = max(L)
    X = [[1.0] + [d[t - k] for k in L] for t in range(s, len(d))]; Y = d[s:]
    k = len(L) + 1
    A = [[sum(r[i] * r[j] for r in X) + (ridge if i == j else 0) for j in range(k)] for i in range(k)]
    w = solve(A, [sum(r[i] * v for r, v in zip(X, Y)) for i in range(k)])
    dd, yy = d[:], y[:]
    for _ in range(h):
        nd = w[0] + sum(c * dd[-l] for c, l in zip(w[1:], L)); dd.append(nd); yy.append(yy[-M] + nd)
    return yy[len(y):]


def ets(y, h):
    """덧셈 계절 지수평활(추세 없음). 평활 계수는 한 걸음 오차 제곱합이 가장 작은 격자값."""
    def run(a, g):
        lvl = sum(y[:M]) / M; s = [v - lvl for v in y[:M]]; sse = 0
        for t in range(M, len(y)):
            e = y[t] - lvl - s[t % M]; sse += e * e
            lvl += a * e; s[t % M] += g * (1 - a) * e
        return sse, lvl, s
    _, lvl, s = min((run(a, g) for a in (.05, .1, .2, .3, .5, .7, .9) for g in (.01, .05, .1, .2, .3)), key=lambda r: r[0])
    return [lvl + s[(len(y) + i) % M] for i in range(h)]


def scale(y):  # MASE의 분모: 과거 구간에서 지난주 같은 요일 값의 평균 절대 오차
    return sum(abs(y[t] - y[t - M]) for t in range(M, len(y))) / (len(y) - M)


def evaluate():
    d = json.loads((HERE / "series.json").read_text()); P = json.loads((HERE / "predictions.json").read_text())
    H, C = d["horizon"], d["context"]; res, cover, wins = {}, {}, {}
    for n, s in d["series"].items():
        for o in d["origins"]:
            y, act = s["values"][o - C:o], s["values"][o:o + H]; q = scale(y)
            f = {"seasonal-naive": seasonal_naive(y, H), "ets": ets(y, H), "seasonal-ar": seasonal_ar(y, H)}
            for m, pr in P["models"].items():
                Q = pr[f"{n}|{o}"]; f[m] = Q[4]
                cover.setdefault(m, {}).setdefault(n, []).extend(lo <= a <= hi for lo, a, hi in zip(Q[0], act, Q[8]))
            for m, v in f.items():
                res.setdefault(m, {}).setdefault(n, []).append(sum(abs(a - b) for a, b in zip(act, v)) / H / q)
    return d, res, cover


if __name__ == "__main__":
    d, res, cover = evaluate(); avg = lambda v: sum(v) / len(v); S = list(d["series"])
    print("구간", len(d["origins"]), "예측 길이", d["horizon"], "과거", d["context"])
    print("MASE".ljust(16), *[x.rjust(12) for x in S], "평균".rjust(8))
    for m, r in res.items():
        print(m.ljust(16), *[f"{avg(r[n]):12.3f}" for n in S], f"{avg([avg(r[n]) for n in S]):8.3f}")
    base = res["seasonal-naive"]
    for m, r in res.items():
        if m != "seasonal-naive":
            print(m, "기준선보다 나은 구간", sum(a < b for n in S for a, b in zip(r[n], base[n])), "/", len(S) * len(d["origins"]))
    for m, c in cover.items():
        print(m, "80% 구간 적중", {n: round(avg(c[n]), 3) for n in S}, "전체", round(avg([x for n in S for x in c[n]]), 3))
