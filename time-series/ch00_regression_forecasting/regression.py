"""0장. 날짜를 x로 둔 최소제곱 직선과 요일 더미로 예측한다. 표준 라이브러리만 쓴다."""
import datetime as dt, json, random
from pathlib import Path
HERE = Path(__file__).parent
M, PAST, H = 7, 56, 14   # 요일 주기, 맞추는 데 쓰는 8주, 예측할 2주
avg = lambda v: sum(v) / len(v)


def line(x, y):
    """최소제곱 직선의 절편과 기울기"""
    mx, my = avg(x), avg(y)
    b = sum((p - mx) * (q - my) for p, q in zip(x, y)) / sum((p - mx) ** 2 for p in x)
    return my - b * mx, b


def ols(X, Y):
    """정규방정식 (X'X)w = X'Y를 가우스 소거로 푼다."""
    k = len(X[0]); a = [[sum(r[i] * r[j] for r in X) for j in range(k)] + [sum(r[i] * y for r, y in zip(X, Y))] for i in range(k)]
    for i in range(k):
        p = max(range(i, k), key=lambda r: abs(a[r][i])); a[i], a[p] = a[p], a[i]
        for r in range(k):
            if r != i:
                f = a[r][i] / a[i][i]; a[r] = [u - f * w for u, w in zip(a[r], a[i])]
    return [a[i][k] / a[i][i] for i in range(k)]


def row(t, start, dummy):
    """t는 2024-01-01(월요일)부터 센 날짜. 요일 더미는 월요일을 기준으로 여섯 칸이다."""
    return [1.0, float(t - start)] + ([float(t % M == j) for j in range(1, M)] if dummy else [])


def fit_predict(v, train, test, start, dummy):
    w = ols([row(t, start, dummy) for t in train], [v[t] for t in train])
    return [sum(a * b for a, b in zip(w, row(t, start, dummy))) for t in test], w


def naive(v, o): return [v[o - M + i % M] for i in range(H)]
def mae(a, f): return avg([abs(x - y) for x, y in zip(a, f)])
def scale(y): return avg([abs(y[t] - y[t - M]) for t in range(M, len(y))])  # MASE의 분모
def load(): return json.loads((HERE / "series.json").read_text())
def day(d, t): return dt.date.fromisoformat(d["start"]) + dt.timedelta(t)


def window(v, o):
    """시작일 o 앞 8주로 맞추고 뒤 2주를 예측한다."""
    tr, te = range(o - PAST, o), range(o, o + H)
    a, w = fit_predict(v, tr, [*tr, *te], o - PAST, False); b, u = fit_predict(v, tr, [*tr, *te], o - PAST, True)
    r = [v[t] - p for t, p in zip(tr, a)]
    return dict(line=a, dummy=b, w=w, u=u, resid=r, by_day=[avg([x for t, x in zip(tr, r) if t % M == k]) for k in range(M)],
                mae=dict(line=mae(v[o:o + H], a[PAST:]), dummy=mae(v[o:o + H], b[PAST:]), naive=mae(v[o:o + H], naive(v, o))))


def table(d):
    """데이터별 평균 MASE. 시작일 12개, 14일씩"""
    out = {}
    for n, s in d["series"].items():
        v = s["values"]; e = {"line": [], "dummy": [], "naive": []}
        for o in d["origins"]:
            q = scale(v[o - d["context"]:o]); m = window(v, o)["mae"]
            for k in e: e[k].append(m[k] / q)
        out[n] = e
    return out


def split_gap(d, repeat=10, seed=0):
    """같은 70일, 같은 모델(요일 더미), 같은 채점 날짜(마지막 14일).
    시간순: 앞 56일로 맞춘다. 섞기: 70일을 무작위 다섯 묶음으로 나눠, 채점할 날이 든 묶음을 뺀 56일로 맞춘다."""
    R = random.Random(seed); T, S = {}, {}
    for n, s in d["series"].items():
        v = s["values"]
        for o in d["origins"]:
            st = o - PAST; D = list(range(st, o + H)); q = scale(v[o - d["context"]:o])
            T.setdefault(n, []).append(mae(v[o:o + H], fit_predict(v, D[:PAST], D[PAST:], st, True)[0]) / q); e = []
            for _ in range(repeat):
                p = sorted(D, key=lambda _: R.random())
                for k in range(5):
                    out = p[k * H:(k + 1) * H]; te = [t for t in out if t >= o]
                    if te:
                        f, _w = fit_predict(v, [t for t in D if t not in out], te, st, True); e += [abs(v[t] - x) for t, x in zip(te, f)]
            S.setdefault(n, []).append(avg(e) / q)
    return T, S


# 원인과 예측: 가상 카페의 8일. (쿠폰, 주말, 판매량)
CAFE = [(0, 0, 100)] * 3 + [(1, 0, 110)] + [(0, 1, 180)] + [(1, 1, 190)] * 3


if __name__ == "__main__":
    a, b = line([1, 2, 3, 4, 5], [10, 12, 11, 15, 17]); print("손계산 직선: 절편", round(a, 2), "기울기", round(b, 2), "6일째", round(a + 6 * b, 2))
    print("카페: 쿠폰만", [round(x, 1) for x in ols([[1, c] for c, _, _ in CAFE], [y for *_, y in CAFE])], "쿠폰과 주말", [round(x, 1) for x in ols([[1, c, w] for c, w, _ in CAFE], [y for *_, y in CAFE])])
    d = load(); v = d["series"]["calculus"]["values"]
    for i in (8, 9, 10, 11):
        o = d["origins"][i]; r = window(v, o); print("Calculus", day(d, o), "하루 기울기", round(r["w"][1], 2), "요일별 잔차(월~일)", [round(x) for x in r["by_day"]], "2주 MAE", {k: round(x, 1) for k, x in r["mae"].items()})
    print("Calculus 10/12 더미 계수(화~일, 월요일 기준)", [round(x) for x in window(v, d["origins"][10])["u"][2:]])
    T = table(d); print("MASE".ljust(8), *[n.rjust(12) for n in T], "평균".rjust(6))
    for k in ("line", "dummy", "naive"): print(k.ljust(8), *[f"{avg(T[n][k]):12.3f}" for n in T], f"{avg([avg(T[n][k]) for n in T]):8.3f}")
    print("더미가 직선보다 나은 구간", {n: sum(x < y for x, y in zip(T[n]["dummy"], T[n]["line"])) for n in T}, "/ 12씩")
    A, S = split_gap(d); print("시간순", {n: round(avg(x), 2) for n, x in A.items()}, round(avg([avg(x) for x in A.values()]), 3)); print("섞기  ", {n: round(avg(x), 2) for n, x in S.items()}, round(avg([avg(x) for x in S.values()]), 3))
    print("섞은 쪽의 오차가 더 작은 구간", sum(y < x for n in A for x, y in zip(A[n], S[n])), "/ 72")
