"""2장. 임의보행과 추세 정상, 차분, Dickey-Fuller 회귀, 지나친 차분. 표준 라이브러리만 쓴다."""
import json, math, random
from pathlib import Path
HERE = Path(__file__).parent; SEED = 20261230
avg = lambda v: sum(v) / len(v)
def sd(v): m = avg(v); return math.sqrt(avg([(x - m) ** 2 for x in v]))
def diff(v, k=1): return [v[t] - v[t - k] for t in range(k, len(v))]
def acf1(v): m = avg(v); return sum((a - m) * (b - m) for a, b in zip(v, v[1:])) / sum((x - m) ** 2 for x in v)


def line(y):
    n = len(y); mx, my = (n - 1) / 2, avg(y); b = sum((t - mx) * (v - my) for t, v in enumerate(y)) / sum((t - mx) ** 2 for t in range(n)); return my - b * mx, b


def trend_path(R, n, b=.5): return [b * t + R.gauss(0, 2) for t in range(1, n + 1)]  # 직선 + 매번 새로 뽑은 충격
def drift_path(R, n, b=.5):  # 어제 값 + b + 충격(충격이 계속 쌓인다)
    x, o = 0, []
    for _ in range(n): x += b + R.gauss(0, 2); o.append(x)
    return o


def inverse(A):
    k = len(A); a = [r[:] + [float(i == j) for j in range(k)] for i, r in enumerate(A)]
    for i in range(k):
        p = max(range(i, k), key=lambda r: abs(a[r][i])); a[i], a[p] = a[p], a[i]; f = a[i][i]; a[i] = [x / f for x in a[i]]
        for r in range(k):
            if r != i: f = a[r][i]; a[r] = [x - f * z for x, z in zip(a[r], a[i])]
    return [r[k:] for r in a]


def dickey_fuller(y, lags=0, trend=False):
    """오늘의 변화를 어제 값(과 지난 변화 lags개, 시간)으로 회귀해 어제 값의 계수와 그 t값을 돌려준다."""
    d = diff(y); s = range(lags, len(d)); mu = avg(y)
    X = [[1.0, y[t] - mu] + [d[t - k] for k in range(1, lags + 1)] + ([t / len(d) - .5] if trend else []) for t in s]; Y = [d[t] for t in s]; k = len(X[0])
    V = inverse([[sum(r[i] * r[j] for r in X) for j in range(k)] for i in range(k)]); g = [sum(r[i] * v for r, v in zip(X, Y)) for i in range(k)]
    w = [sum(a * b for a, b in zip(r, g)) for r in V]; sse = sum((v - sum(a * b for a, b in zip(w, r))) ** 2 for r, v in zip(X, Y))
    return w[1], w[1] / math.sqrt(sse / (len(Y) - k) * V[1][1])


def df_fast(y):
    """상수만 넣은 Dickey-Fuller t값을 닫힌 식으로 구한다(모의실험용)."""
    n = len(y) - 1; sx = sum(y) - y[-1]; sy = y[-1] - y[0]; sxx = syy = sxy = 0
    for a, b in zip(y, y[1:]): e = b - a; sxx += a * a; syy += e * e; sxy += a * e
    sxx -= sx * sx / n; syy -= sy * sy / n; sxy -= sx * sy / n; g = sxy / sxx; return g / math.sqrt((syy - g * sxy) / (n - 2) / sxx)


def null_dist(n, runs):
    """단위근이 있는 가상 임의보행에서 나온 t값들(작은 순)"""
    R = random.Random(SEED + n); return sorted(df_fast(drift_path(R, n, 0)) for _ in range(runs))


def null_trend(n=101, runs=2000):
    R = random.Random(SEED); return sorted(dickey_fuller(drift_path(R, n), trend=True)[1] for _ in range(runs))


def cut(v, p=.05): return v[int(len(v) * p) - 1]


def forecast_test(path, runs=2000, n=100, h=14):
    """직선을 이어 그리기와, 마지막 값에 평균 변화를 더하기의 14일 평균 절대 오차"""
    R = random.Random(SEED); A, B = [], []
    for _ in range(runs):
        y = path(R, n + h); p = y[:n]; a, b = line(p); c = (p[-1] - p[0]) / (n - 1)
        A.append(avg([abs(y[n + i] - a - b * (n + i)) for i in range(h)])); B.append(avg([abs(y[n + i] - p[-1] - c * (i + 1)) for i in range(h)]))
    return avg(A), avg(B)


def spread(path, at=(25, 50, 100), runs=2000):
    R = random.Random(SEED); P = [path(R, max(at)) for _ in range(runs)]; return [sd([p[t - 1] for p in P]) for t in at]


def load(): return {n: [float(x) for x in s["values"][313:1043]] for n, s in json.loads((HERE / "series.json").read_text())["series"].items()}  # 2024-11-09 ~ 2026-11-08, 730일
def stds(y): return dict(raw=sd(y), d1=sd(diff(y)), d7=sd(diff(y, 7)), d7d1=sd(diff(diff(y, 7))), d7d7=sd(diff(diff(y, 7), 7)))
def noise(n=20000):
    R = random.Random(SEED); return [1 if R.random() < .5 else -1 for _ in range(n)]
HAND = [1, 5, 3, 4, 2, 6]


if __name__ == "__main__":
    print("손계산 차분", diff([100, 103, 105, 109, 112]), "평균", avg(diff([100, 103, 105, 109, 112])))
    print("Dickey-Fuller 손계산: 어제 값", HAND[:-1], "변화", diff(HAND), "계수와 t값", [round(x, 2) for x in dickey_fuller(HAND)])
    for n, p in (("추세 정상", trend_path), ("표류 있는 임의보행", drift_path)): print(n, "25, 50, 100일째의 표준편차", [round(x, 1) for x in spread(p)], "14일 오차: 직선 이어 그리기, 마지막 값에서 출발", [round(x, 2) for x in forecast_test(p)])
    a = null_dist(101, 10000); print("단위근이 있을 때 t값의 5% 지점: 변화 100개", round(cut(a), 2), "| -1.66보다 작은 비율", round(avg([x < -1.66 for x in a]), 2)); b = null_dist(730, 10000); print("  730일", round(cut(b), 2)); c = null_trend(); print("  변화 100개, 시간 항 포함", round(cut(c), 2)); R = random.Random(SEED + 1); print("  시간 항을 넣은 검정이 기각한 비율: 추세 정상", avg([dickey_fuller(trend_path(R, 101), trend=True)[1] < cut(c) for _ in range(500)]), "표류 있는 임의보행", avg([dickey_fuller(drift_path(R, 101), trend=True)[1] < cut(c) for _ in range(500)]))
    V = load(); w = V["weather"]; print("Weather 182일씩 평균", [round(avg(w[i:i + 182])) for i in range(0, 728, 182)])
    for n, y in V.items(): print(n.ljust(12), "지난 변화 0, 7, 14개를 넣은 t값", [round(dickey_fuller(y, k)[1], 2) for k in (0, 7, 14)], "표준편차", {k: round(x, 1) for k, x in stds(y).items()})
    print("시간 항까지 넣은 Calculus t값(0, 7, 14)", [round(dickey_fuller(V["calculus"], k, True)[1], 2) for k in (0, 7, 14)])
    e = noise(); print("동전을 그대로, 한 번 차분, 두 번 차분: 분산", [round(sd(x) ** 2, 2) for x in (e, diff(e), diff(diff(e)))], "시차 1 자기상관", [round(acf1(x), 2) for x in (e, diff(e), diff(diff(e)))])
