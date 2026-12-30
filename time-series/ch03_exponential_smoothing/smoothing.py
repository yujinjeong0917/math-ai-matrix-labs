"""3장. 단순 지수평활, 요일을 넣은 지수평활, 시간순 교차검증. 표준 라이브러리만 쓴다.
ets, scale, seasonal_naive는 11장 showdown.py와 같은 계산이다."""
import datetime as dt, json, math
from pathlib import Path
HERE = Path(__file__).parent; M = 7
A_GRID, G_GRID, B_GRID = (.05, .1, .2, .3, .5, .7, .9), (.01, .05, .1, .2, .3), (.01, .05, .1, .2)
avg = lambda v: sum(v) / len(v)


def ses(y, a):
    """단순 지수평활. 첫 값을 첫 수준으로 두고 수준의 변화를 모두 돌려준다."""
    lv = [float(y[0])]
    for v in y[1:]: lv.append(lv[-1] + a * (v - lv[-1]))
    return lv


def weights(a, n): return [a * (1 - a) ** k for k in range(n)]
def seasonal_naive(y, h): return [y[len(y) - M + i % M] for i in range(h)]
def scale(y): return sum(abs(y[t] - y[t - M]) for t in range(M, len(y))) / (len(y) - M)
def season_step(level, s, y, a, g):
    e = y - level - s; return level + a * e, s + g * (1 - a) * e


def run(y, a, g):
    lvl = avg(y[:M]); s = [v - lvl for v in y[:M]]; sse = 0
    for t in range(M, len(y)):
        sse += (y[t] - lvl - s[t % M]) ** 2; lvl, s[t % M] = season_step(lvl, s[t % M], y[t], a, g)
    return sse, lvl, s, (a, g)


def ets(y, h):
    """요일을 더하는 지수평활(추세 없음). 과거 안에서 한 걸음 오차 제곱합이 가장 작은 계수를 고른다."""
    _, lvl, s, p = min((run(y, a, g) for a in A_GRID for g in G_GRID), key=lambda r: r[0])
    return [lvl + s[(len(y) + i) % M] for i in range(h)], p


def holt_winters(y, h):
    """추세까지 넣은 덧셈 Holt-Winters. 계수 세 개를 같은 방법으로 고른다."""
    best = None
    for a in A_GRID:
        for g in G_GRID:
            for b in B_GRID:
                l = avg(y[:M]); s = [v - l for v in y[:M]]; T = sse = 0
                for t in range(M, len(y)):
                    e = y[t] - l - T - s[t % M]; sse += e * e; l += T + a * e; T += a * b * e; s[t % M] += g * (1 - a) * e
                if best is None or sse < best[0]: best = sse, l, T, s
    _, l, T, s = best; return [l + (i + 1) * T + s[(len(y) + i) % M] for i in range(h)]


def load(): return json.loads((HERE / "series.json").read_text())
def day(d, t): return dt.date.fromisoformat(d["start"]) + dt.timedelta(t)


def rolling(d, methods):
    """시작일 12개마다 앞 730일만 주고 뒤 14일을 채점한다."""
    H, C = d["horizon"], d["context"]; out = {m: {} for m in methods}
    for n, s in d["series"].items():
        for o in d["origins"]:
            y, act = s["values"][o - C:o], s["values"][o:o + H]; q = scale(y)
            for m, f in methods.items(): out[m].setdefault(n, []).append(avg([abs(a - b) for a, b in zip(act, f(y, H))]) / q)
    return out


def after_spike(d):
    """급등 뒤 아홉 번의 시험에서 MASE: 지수평활 그대로, 급등 다섯 날을 한 주 전 값으로 바꾸고 맞춘 지수평활, 지난주 값"""
    v = d["series"]["ml"]["values"]; w = v[:]; H, C = d["horizon"], d["context"]; out = []
    for t in range(790, 795): w[t] = v[t - M]
    for o in d["origins"][3:]:
        q = scale(v[o - C:o]); out.append([avg([abs(a - b) for a, b in zip(v[o:o + H], f)]) / q for f in (ets(v[o - C:o], H)[0], ets(w[o - C:o], H)[0], seasonal_naive(v[o - C:o], H))])
    return out


def spike_alpha(d):
    """Machine learning 문서: 시작일마다 고른 수준 계수. 뒤의 값은 3월 급등 다섯 날(3/1~3/5)을 한 주 전 값으로 바꾼 경우"""
    v = d["series"]["ml"]["values"]; w = v[:]
    for t in range(790, 795): w[t] = v[t - M]
    return [(ets(v[o - 730:o], 1)[1][0], ets(w[o - 730:o], 1)[1][0]) for o in d["origins"]]


def sign_p(k, n): return min(1, 2 * sum(math.comb(n, i) for i in range(max(k, n - k), n + 1)) / 2 ** n)
BASIC = {"naive": seasonal_naive, "ets": lambda y, h: ets(y, h)[0]}


if __name__ == "__main__":
    y = [20, 24, 22, 30]
    for a in (.5, .2): print("단순 지수평활", a, [round(x, 2) for x in ses(y, a)])
    print("가중치 0.5:", [round(x, 3) for x in weights(.5, 5)], "| 0.2:", [round(x, 3) for x in weights(.2, 5)], "| 최근 7일의 몫", {a: round(sum(weights(a, 7)), 2) for a in (.2, .5)})
    print("토요일 한 걸음: 수준, 토요일 몫", [round(x, 2) for x in season_step(100, -40, 70, .5, .2)])
    d = load(); r = rolling(d, BASIC | {"holt-winters": holt_winters}); S = list(d["series"]); print("MASE".ljust(14), *[n.rjust(12) for n in S], "평균".rjust(6))
    for m, v in r.items(): print(m.ljust(14), *[f"{avg(v[n]):12.3f}" for n in S], f"{avg([avg(v[n]) for n in S]):8.3f}")
    print("지수평활이 지난주 값보다 나은 구간", {n: sum(a < b for a, b in zip(r["ets"][n], r["naive"][n])) for n in S}, "합", sum(a < b for n in S for a, b in zip(r["ets"][n], r["naive"][n])), "/ 72")
    k = sum(avg([r["ets"][n][i] - r["naive"][n][i] for n in S]) < 0 for i in range(12)); print("여섯 데이터를 날짜로 묶으면", k, "/ 12, 부호 검정 p", round(sign_p(k, 12), 3))
    print("고른 계수(수준, 요일)", {n: sorted({ets(s["values"][o - 730:o], 1)[1] for o in d["origins"]}) for n, s in d["series"].items()})
    for i in (9, 10, 11):
        o = d["origins"][i]; v = d["series"]["calculus"]["values"]; act = v[o:o + 14]; print("Calculus", day(d, o), "평균 절대 오차", {m: round(avg([abs(a - b) for a, b in zip(act, f(v[o - 730:o], 14))]), 1) for m, f in BASIC.items()})
    print("ML 수준 계수(그대로, 3월 급등 다섯 날을 바꿨을 때)", spike_alpha(d))
    z = after_spike(d); print("ML 급등 뒤 9번: 그대로, 급등을 바꾼 뒤, 지난주 값", [round(avg(c), 2) for c in zip(*z)], "지난주 값보다 나은 횟수", sum(a < c for a, _, c in z), sum(b < c for _, b, c in z))
    print("ML 시작일별 지수평활 - 지난주", [(str(day(d, o))[5:], round(a, 2), round(b, 2)) for o, a, b in zip(d["origins"], r["ets"]["ml"], r["naive"]["ml"])])
