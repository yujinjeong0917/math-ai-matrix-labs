"""7장. 핀볼 손실, 과거 오차로 만든 예측 구간, 여러 시계열을 함께 배우는 전역 모델. 표준 라이브러리만 쓴다."""
import json, math
from operator import mul
from pathlib import Path
HERE = Path(__file__).parent; M, CAL = 7, 365       # 요일 주기, 오차를 모으는 과거 일수
avg = lambda v: sum(v) / len(v)
dot = lambda a, b: sum(map(mul, a, b))


# ---- 작은 숫자 ----
def pinball(y, f, tau):
    """실제 y가 예측 f보다 크면 tau배, 작으면 (1-tau)배로 벌점을 준다"""
    return tau * (y - f) if y >= f else (1 - tau) * (f - y)


def cost(stock, demands, short, left): return avg([short * max(0, d - stock) + left * max(0, stock - d) for d in demands])


def quantile(v, tau):
    """작은 값부터 세어 비율 tau에 처음 닿는 값"""
    s = sorted(v); return s[max(0, math.ceil(tau * len(s) - 1e-9) - 1)]


# ---- 11장과 같은 계절 지수평활 ----
def run(y, a, g, h=0):
    """한 걸음 오차 제곱합과 상태. h가 있으면 날마다 h일 뒤까지의 예측 오차도 모은다."""
    lvl = avg(y[:M]); s = [v - lvl for v in y[:M]]; sse, errs = 0.0, [[] for _ in range(h)]
    for t in range(M, len(y)):
        if h and t >= len(y) - CAL:                  # t일 아침의 예측을, 이미 지나간 날(len(y) 전)하고만 견준다
            for k in range(min(h, len(y) - t)): errs[k].append(y[t + k] - lvl - s[(t + k) % M])
        e = y[t] - lvl - s[t % M]; sse += e * e; lvl += a * e; s[t % M] += g * (1 - a) * e
    return sse, lvl, s, errs


def ets_with_errors(y, h):
    a, g = min(((a, g) for a in (.05, .1, .2, .3, .5, .7, .9) for g in (.01, .05, .1, .2, .3)), key=lambda p: run(y, *p)[0])
    _, lvl, s, errs = run(y, a, g, h); return [lvl + s[(len(y) + i) % M] for i in range(h)], errs


def scale(y): return avg([abs(b - a) for a, b in zip(y, y[M:])])
def data(): return json.loads((HERE / "series.json").read_text())


def intervals(taus=(.1, .5, .9)):
    """72구간에서 분위수 예측. same=몇 일 뒤인지 맞춘 오차, one=하루 뒤 오차만 쓴 구간"""
    D = data(); H, C = D["horizon"], D["context"]; rows = []
    for n, s in D["series"].items():
        for o in D["origins"]:
            y, act = s["values"][o - C:o], s["values"][o:o + H]; f, E = ets_with_errors(y, H); q = scale(y)
            rows.append(dict(name=n, origin=o, act=act, point=f, scale=q, same=[[f[k] + quantile(E[k], t) for k in range(H)] for t in taus], one=[[f[k] + quantile(E[0], t) for k in range(H)] for t in taus]))
    return D, rows


def hits(rows, key, days=range(14)): return avg([r[key][0][k] <= r["act"][k] <= r[key][-1][k] for r in rows for k in days])
def width(rows, key): return avg([avg([b - a for a, b in zip(r[key][0], r[key][-1])]) / r["scale"] for r in rows])
def loss(rows, key, taus=(.1, .5, .9)): return avg([avg([pinball(a, f, t) for t, q in zip(taus, r[key]) for a, f in zip(r["act"], q)]) / r["scale"] for r in rows])


# ---- 전역 모델: DeepAR이 아니라 같은 생각을 보여 주는 작은 선형 모델 ----
def solve(a, b):
    n = len(b); a = [r[:] + [v] for r, v in zip(a, b)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(a[r][i])); a[i], a[p] = a[p], a[i]
        for r in range(n):
            if r != i: f = a[r][i] / a[i][i]; a[r] = [x - f * z for x, z in zip(a[r], a[i])]
    return [a[i][n] / a[i][i] for i in range(n)]


def standard(y): mu = avg(y); sd = math.sqrt(avg([(v - mu) ** 2 for v in y])) or 1.0; return mu, sd, [(v - mu) / sd for v in y]


def fit(zs, p=M, ridge=1e-6):
    """크기를 맞춘 시계열 묶음 zs에 AR(p) 하나를 최소제곱으로 맞춘다"""
    X, Y = [[] for _ in range(p + 1)], []
    for z in zs:
        Y += z[p:]; X[0] += [1.0] * (len(z) - p)
        for k in range(1, p + 1): X[k] += z[p - k:len(z) - k]
    return solve([[dot(a, b) + (ridge if i == j else 0) for j, b in enumerate(X)] for i, a in enumerate(X)], [dot(a, Y) for a in X])


def roll(z, w, h):
    z = z[:]
    for _ in range(h): z.append(w[0] + sum(c * z[-k] for k, c in enumerate(w[1:], 1)))
    return z[-h:]


def global_vs_local(L):
    """과거 L일만 주고, 시계열마다 따로 맞춘 AR(7)과 여섯 개를 함께 맞춘 AR(7) 하나를 비교. 시계열별 MASE 평균"""
    D = data(); H, C = D["horizon"], D["context"]; out = {n: [[], [], []] for n in D["series"]}
    for o in D["origins"]:
        Z = {n: standard(s["values"][o - L:o]) for n, s in D["series"].items()}; w = fit([z for _, _, z in Z.values()])
        for n, (mu, sd, z) in Z.items():
            v = D["series"][n]["values"]; act = v[o:o + H]; q = scale(v[o - C:o])
            for i, f in enumerate((roll(z, fit([z]), H), roll(z, w, H))): out[n][i].append(avg([abs(a - mu - sd * b) for a, b in zip(act, f)]) / q)
            out[n][2].append(avg([abs(a - v[o - M + k % M]) for k, a in enumerate(act)]) / q)
    return out


if __name__ == "__main__":
    g = global_vs_local(28); print("과거 28일에서 대한민국 문서 첫 구간을 빼면: 따로, 함께", [round(avg([avg(v[i][1:] if n == "korea" else v[i]) for n, v in g.items()]), 2) for i in (0, 1)])
    print("핀볼 0.9: 실제 120, 예측 100 ->", round(pinball(120, 100, .9), 1), "| 실제 80, 예측 100 ->", round(pinball(80, 100, .9), 1))
    d = [80, 90, 100, 110, 120]; print("준비량별 평균 비용(모자라면 3, 남으면 1)", {s: round(cost(s, d, 3, 1), 1) for s in d}, "75% 분위수", quantile(d, .75), "평균", avg(d))
    D, R = intervals()
    for k in ("same", "one"):
        print({"same": "며칠 뒤인지 맞춘 오차", "one": "하루 뒤 오차만"}[k], "80% 구간 적중", round(hits(R, k), 3), "첫날", round(hits(R, k, [0]), 3), "8~14일", round(hits(R, k, range(7, 14)), 3), "폭", round(width(R, k), 2), "핀볼", round(loss(R, k), 3))
        print("   ", {n: round(hits([r for r in R if r["name"] == n], k), 3) for n in D["series"]})
    print("점 예측 MASE", round(avg([avg([abs(a - b) for a, b in zip(r["act"], r["point"])]) / r["scale"] for r in R]), 3))
    for L in (21, 28, 56, 112, 365, 730):
        g = global_vs_local(L); print("과거", L, "일: 따로", round(avg([avg(v[0]) for v in g.values()]), 3), "함께", round(avg([avg(v[1]) for v in g.values()]), 3), "지난주 값", round(avg([avg(v[2]) for v in g.values()]), 3), "함께가 나은 구간", sum(b < a for v in g.values() for a, b in zip(v[0], v[1])), "/ 72", {n: (round(avg(v[0]), 2), round(avg(v[1]), 2)) for n, v in g.items()})
