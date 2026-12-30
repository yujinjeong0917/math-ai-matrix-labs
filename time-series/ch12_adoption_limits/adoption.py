"""12장. 요약 방법에 따라 순위가 바뀌는지, 과거 승자를 고르는 규칙이 통하는지, 행동을 넣은 예측은 무엇이 다른지 본다. 표준 라이브러리만 쓴다."""
import json, math, random
from pathlib import Path
from statistics import median
import showdown as s
HERE = Path(__file__).parent; avg = lambda v: sum(v) / len(v)


def mae(a, f): return avg([abs(x - y) for x, y in zip(a, f)])
def rmse(a, f): return math.sqrt(avg([(x - y) ** 2 for x, y in zip(a, f)]))


def raw_mae(d):
    """단위를 맞추지 않은 MAE. 조회수가 큰 문서가 평균을 좌우한다."""
    P = json.loads((HERE / "predictions.json").read_text()); H, C = d["horizon"], d["context"]; out = {}
    for n, x in d["series"].items():
        for o in d["origins"]:
            y, act = x["values"][o - C:o], x["values"][o:o + H]
            f = {"seasonal-naive": s.seasonal_naive(y, H), "ets": s.ets(y, H), "seasonal-ar": s.seasonal_ar(y, H), **{m: p[f"{n}|{o}"][4] for m, p in P["models"].items()}}
            for m, v in f.items(): out.setdefault(m, {}).setdefault(n, []).append(mae(act, v))
    return out


def summaries(res, raw):
    return {m: dict(mean=avg([avg(v) for v in r.values()]), median=avg([median(v) for v in r.values()]), raw=avg([avg(v) for v in raw[m].values()])) for m, r in res.items()}


def pick_then_test(res, k=6):
    """앞 k개 구간에서 데이터마다 1등을 고르고 뒤 구간에서 잰다. (고른 방법, 뒤 구간 MASE, 방법별 뒤 구간 MASE)"""
    S = list(res["ets"]); pick = {n: min(res, key=lambda m: avg(res[m][n][:k])) for n in S}
    late = {m: avg([avg(res[m][n][k:]) for n in S]) for m in res}
    return pick, avg([avg(res[pick[n]][n][k:]) for n in S]), late


def shop(days=200, seed=12):
    """가상 가게. 할인한 날 20개 더 팔리고, 다음 날은 미리 산 만큼 10개 덜 팔린다. 할인 날은 동전을 던져 정했다."""
    r = random.Random(seed); a = [int(r.random() < .5) for _ in range(days)]
    return a, [50 + 20 * a[t] - 10 * (a[t - 1] if t else 0) + r.gauss(0, 3) for t in range(days)]


def fit_action(a, y):
    """팔린 수 = b0 + b1 x 오늘 할인 + b2 x 어제 할인. 최소제곱."""
    X = [[1, a[t], a[t - 1]] for t in range(1, len(y))]; Y = y[1:]
    return s.solve([[sum(p[i] * p[j] for p in X) for j in range(3)] for i in range(3)], [sum(p[i] * v for p, v in zip(X, Y)) for i in range(3)])


def rollout(w, plan, before=0):
    out = []
    for x in plan: out.append(w[0] + w[1] * x + w[2] * before); before = x
    return out


if __name__ == "__main__":
    d, res, cover = s.evaluate(); raw = raw_mae(d); T = summaries(res, raw)
    for m, v in T.items(): print(m.ljust(15), {k: round(x, 3) for k, x in v.items()})
    for m, c in cover.items(): print(m, "80% 구간", round(avg([x for v in c.values() for x in v]), 3), {n: round(avg(v), 2) for n, v in c.items()})
    pick, got, late = pick_then_test(res); print("앞 6번에서 고른 방법", pick, "뒤 6번", round(got, 3), {m: round(x, 3) for m, x in late.items()})
    y = [0, 0, 0, 5, 0, 0, 0, 0, 5, 0]
    for f in (0, 1): print("간헐 수요 예측", f, "MAE", mae(y, [f] * 10), "RMSE", round(rmse(y, [f] * 10), 2), "합계", f * 10)
    a, v = shop(); w = fit_action(a, v); print("행동 계수", [round(x, 1) for x in w], "과거 평균", round(avg(v), 1), "할인한 날", sum(a))
    b = a[-1]; on, off = rollout(w, [1] * 7, 0), rollout(w, [0] * 7, 0); print("매일 할인", [round(x, 1) for x in on], round(sum(on)), "할인 없음", [round(x, 1) for x in off], round(sum(off)), "차이", round(sum(on) - sum(off)), "8일째 줄어드는 몫까지", round(sum(rollout(w, [1] * 7 + [0])) - sum(rollout(w, [0] * 8))))
