"""9장. TimesFM이 시계열을 읽는 방법과 과거 길이별 오차. 표준 라이브러리만 쓴다."""
import json, math
from pathlib import Path
HERE = Path(__file__).parent; M, PATCH, OUT = 7, 32, 128


def patches(n): return math.ceil(n / PATCH)
def steps(horizon, out=OUT): return math.ceil(horizon / out)
def standardize(v):
    mu = sum(v) / len(v); sd = math.sqrt(sum((x - mu) ** 2 for x in v) / len(v)); return mu, sd, [(x - mu) / sd for x in v]
def naive(y, h): return [y[len(y) - M + i % M] for i in range(h)]
def scale(y): return sum(abs(y[t] - y[t - M]) for t in range(M, len(y))) / (len(y) - M)
def mase(act, f, q): return sum(abs(a - b) for a, b in zip(act, f)) / len(act) / q
avg = lambda v: sum(v) / len(v)


def table():
    d = json.loads((HERE / "series.json").read_text()); P = json.loads((HERE / "predictions.json").read_text()); H = d["horizon"]
    Ls = sorted({int(k.split("|")[0]) for k in P}); err = {L: {} for L in Ls}; base = {}; hit = {L: [] for L in Ls}
    for n, s in d["series"].items():
        for o in d["origins"]:
            y, act = s["values"][o - 730:o], s["values"][o:o + H]; q = scale(y)
            base.setdefault(n, []).append(mase(act, naive(y, H), q))
            for L in Ls:
                lo, mid, hi = P[f"{L}|{n}|{o}"]
                err[L].setdefault(n, []).append(mase(act, mid, q)); hit[L] += [a <= x <= b for a, x, b in zip(lo, act, hi)]
    return Ls, err, base, hit, d


def without_spike(x, d, name="ml", start="2026-03-02"):
    """3월 초 조회수가 튄 구간 하나를 뺀 데이터별 평균의 평균"""
    from datetime import date
    k = d["origins"].index((date.fromisoformat(start) - date.fromisoformat(d["start"])).days)
    return avg([avg([v for i, v in enumerate(x[n]) if not (n == name and i == k)]) for n in x])


if __name__ == "__main__":
    print("730일 패치", patches(730), "토큰 쌍", 730 ** 2, "->", patches(730) ** 2)
    print("256일 예측 반복: 출력 128이면", steps(256), "번, 32면", steps(256, 32), "번")
    mu, sd, z = standardize([100, 120, 140, 160, 180]); print("표준화", mu, round(sd, 2), [round(x, 2) for x in z], "되돌리기 z=2 ->", round(mu + 2 * sd, 1))
    Ls, err, base, hit, d = table(); S = list(base)
    print("과거".ljust(8), *[n.rjust(12) for n in S], "평균".rjust(7), "80%구간")
    for L in Ls: print(str(L).ljust(8), *[f"{avg(err[L][n]):12.3f}" for n in S], f"{avg([avg(err[L][n]) for n in S]):7.3f}", round(avg(hit[L]), 3))
    print("지난주".ljust(6), *[f"{avg(base[n]):12.3f}" for n in S], f"{avg([avg(base[n]) for n in S]):7.3f}")
    print("730일 TimesFM이 지난주 값보다 나은 구간", sum(a < b for n in S for a, b in zip(err[730][n], base[n])), "/ 72")
    print("14일 TimesFM이 지난주 값보다 나은 구간", sum(a < b for n in S for a, b in zip(err[14][n], base[n])), "/ 72")
    print("3월 초 Machine learning 구간을 뺀 평균: 지난주", round(without_spike(base, d), 3), "14일", round(without_spike(err[14], d), 3), "730일", round(without_spike(err[730], d), 3))
