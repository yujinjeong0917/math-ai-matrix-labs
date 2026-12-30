"""4장. AR, MA, I를 손으로 계산하고 계수 개수를 바꿔 가며 실제 데이터를 예측한다. 표준 라이브러리만 쓴다."""
import json, math
from operator import mul
from pathlib import Path
HERE = Path(__file__).parent
M, PS = 7, [1, 3, 7, 14, 28, 56]      # 요일 주기, 시험할 AR 차수
avg = lambda v: sum(v) / len(v)
dot = lambda a, b: sum(map(mul, a, b))


# ---- 작은 숫자 ----
def ar1(c, phi, last, h):
    """y_t = c + phi * y_(t-1)를 h번 되풀이한 예측"""
    out = []
    for _ in range(h): last = c + phi * last; out.append(last)
    return out


def ma1(mu, theta, ys):
    """y_t = mu + e_t + theta * e_(t-1). (예측, 오차)를 차례로 돌려주고 마지막 값은 다음 예측이다."""
    e, rows = 0.0, []
    for y in ys: f = mu + theta * e; e = y - f; rows.append((f, e))
    return rows, mu + theta * e


def diff(v, k=1): return [b - a for a, b in zip(v, v[k:])]


# ---- 요일 차분에 AR(p): ARIMA(p,0,0)(0,1,0)7 + 상수, 최소제곱 ----
def solve(a, b):
    n = len(b); a = [r[:] + [v] for r, v in zip(a, b)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(a[r][i])); a[i], a[p] = a[p], a[i]
        for r in range(i + 1, n):
            f = a[r][i] / a[i][i]
            a[r] = a[r][:i] + [x - f * z for x, z in zip(a[r][i:], a[i][i:])]
    x = [0.0] * n
    for i in reversed(range(n)): x[i] = (a[i][n] - dot(a[i][i + 1:n], x[i + 1:])) / a[i][i]
    return x


def fit_ar(d, p, start=None, ridge=1e-6):
    """d[start:]를 맞히는 AR(p). (계수, 오차 제곱합, 맞힌 날 수). start를 같게 두면 차수끼리 SSE와 AIC를 견줄 수 있다."""
    s = start or p; n = len(d) - s
    X = [[1.0] * n] + [d[s - k:len(d) - k] for k in range(1, p + 1)]; Y = d[s:]
    A = [[0.0] * (p + 1) for _ in X]
    for i in range(p + 1):
        for j in range(i, p + 1): A[i][j] = A[j][i] = dot(X[i], X[j])
        A[i][i] += ridge
    w = solve(A, [dot(x, Y) for x in X])
    fit = [sum(c) for c in zip(*[[wi * v for v in x] for wi, x in zip(w, X)])]
    return w, sum((a - b) ** 2 for a, b in zip(Y, fit)), n


def forecast_ar(y, w, h):
    p = len(w) - 1; d, yy = diff(y, M), y[:]
    for _ in range(h):
        nd = w[0] + sum(c * d[-k] for k, c in enumerate(w[1:], 1)); d.append(nd); yy.append(yy[-M] + nd)
    return yy[len(y):]


def aic(sse, n, k): return n * math.log(sse / n) + 2 * k


# ---- 항공 모형과 같은 꼴: ARIMA(0,1,1)(0,1,1)7 ----
def airline(y, h, grid=[i / 10 for i in range(10)]):
    """w_t = e_t - a e_(t-1) - b e_(t-7) + ab e_(t-8). a, b는 조건부 오차 제곱합이 가장 작은 격자값."""
    w = diff(diff(y, M))
    def run(a, b, keep=False):
        e = [0.0] * 8; sse = 0.0
        for x in w:
            v = x + a * e[-1] + b * e[-7] - a * b * e[-8]; e.append(v); sse += v * v
        return (sse, a, b, e) if keep else (sse, a, b)
    _, a, b = min(run(a, b) for a in grid for b in grid); e = run(a, b, True)[3]; yy = y[:]
    for _ in range(h):
        nw = -a * e[-1] - b * e[-7] + a * b * e[-8]; e.append(0.0)
        yy.append(yy[-1] + yy[-M] - yy[-M - 1] + nw)
    return yy[len(y):], a, b


def naive(y, h): return [y[len(y) - M + i % M] for i in range(h)]
def scale(y): return avg([abs(v) for v in diff(y, M)])
def mase(act, f, q): return avg([abs(a - b) for a, b in zip(act, f)]) / q


def experiment():
    D = json.loads((HERE / "series.json").read_text()); H, C = D["horizon"], D["context"]; rows = []
    for n, s in D["series"].items():
        for o in D["origins"]:
            y, act = s["values"][o - C:o], s["values"][o:o + H]; q, d = scale(y), diff(y, M); r = dict(name=n, origin=o, past={}, aic={}, future={})
            for p in PS:
                _, sse, m = fit_ar(d, p, max(PS))            # 과거 오차와 AIC: 같은 667일
                r["past"][p] = math.sqrt(sse / m) / q; r["aic"][p] = aic(sse, m, p + 2)
                w, _, _ = fit_ar(d, p)                       # 예측: 11장 seasonal-ar과 같은 방식
                r["future"][p] = mase(act, forecast_ar(y, w, H), q)
            r["pick"] = min(PS, key=r["aic"].get); r["naive"] = mase(act, naive(y, H), q)
            f, a, b = airline(y, H); r["airline"], r["ab"] = mase(act, f, q), (a, b); rows.append(r)
    return D, rows


def mean_by(rows, f):  # 시계열마다 평균을 낸 뒤 여섯 개를 다시 평균
    g = {}
    for r in rows: g.setdefault(r["name"], []).append(f(r))
    return avg([avg(v) for v in g.values()])


if __name__ == "__main__":
    print("AR(1)", [round(x, 2) for x in ar1(50, .5, 120, 4)]); print("MA(1)", ma1(100, .5, [120, 104]))
    print("차분", diff([100, 103, 107, 112]))
    print("AIC 연습", round(aic(500, 100, 3), 1), round(aic(490, 100, 6), 1))
    D, R = experiment(); print("차수   과거 한 걸음 오차  미래 14일 MASE  지난주 값보다 나은 구간  AIC가 고른 횟수")
    for p in PS:
        print(f"{p:4d} {mean_by(R, lambda r: r['past'][p]):12.3f} {mean_by(R, lambda r: r['future'][p]):15.3f} {sum(r['future'][p] < r['naive'] for r in R):12d} / {len(R)} {sum(r['pick'] == p for r in R):10d}")
    print("AIC로 고른 차수의 미래 MASE", round(mean_by(R, lambda r: r["future"][r["pick"]]), 3))
    print("ARIMA(0,1,1)(0,1,1)7", round(mean_by(R, lambda r: r["airline"]), 3), "나은 구간", sum(r["airline"] < r["naive"] for r in R), "/", len(R))
    print("지난주 값", round(mean_by(R, lambda r: r["naive"]), 3))
    print("시계열별".ljust(12), "지난주  ", *[f"p={p}".rjust(6) for p in PS], " (0,1,1)(0,1,1)7  AIC가 고른 차수")
    for n in D["series"]:
        G = [r for r in R if r["name"] == n]
        print(n.ljust(12), f"{avg([r['naive'] for r in G]):.3f}", *[f"{avg([r['future'][p] for r in G]):6.3f}" for p in PS], f"{avg([r['airline'] for r in G]):8.3f}", [r["pick"] for r in G], G[-1]["ab"])
