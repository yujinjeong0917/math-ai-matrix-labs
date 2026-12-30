"""11장. showdown.py의 오차를 평균, 중앙값, 날짜 묶음으로 다시 읽고 차이가 우연일 수 있는지 따진다. 표준 라이브러리만 쓴다."""
import datetime as dt, random
from math import comb
from statistics import median
import showdown as s

NAMES = {"seasonal-naive": "지난주 값", "ets": "지수평활", "seasonal-ar": "계절 AR", "timesfm-2.5": "TimesFM 2.5", "chronos-2": "Chronos-2"}
avg = lambda v: sum(v) / len(v)
_cache = []


def load():
    if not _cache: _cache.append(s.evaluate())
    return _cache[0]


def day(d, o): return dt.date.fromisoformat(d["start"]) + dt.timedelta(o)
def overall(res, m, f=avg, skip=()):
    """데이터마다 구간 오차를 f로 줄인 뒤 여섯 데이터를 평균한다. skip은 뺄 (데이터, 구간 번호)."""
    return avg([f([x for i, x in enumerate(v) if (n, i) not in skip]) for n, v in res[m].items()])
def wins(res, a, b): return sum(x < y for n in res[a] for x, y in zip(res[a][n], res[b][n]))
def by_date(res, a, b):
    """같은 날짜의 여섯 데이터를 묶은 평균 차이. 음수면 a의 오차가 작다."""
    k = len(next(iter(res[a].values()))); return [avg([res[a][n][i] - res[b][n][i] for n in res[a]]) for i in range(k)]
def sign_p(d):
    """양쪽 부호 검정. 실력이 같다면(이길 확률 1/2) 이만큼 치우칠 확률."""
    d = [x for x in d if x]; n, k = len(d), max(sum(x < 0 for x in d), sum(x > 0 for x in d))
    return min(1, 2 * sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n)
def bootstrap(d, block=1, reps=10000, seed=11):
    """이어진 날짜 block개를 한 덩어리로 다시 뽑은 평균 차이의 95% 구간(원형 블록 부트스트랩)."""
    r = random.Random(seed); n = len(d); out = []
    for _ in range(reps):
        v = []
        while len(v) < n:
            j = r.randrange(n); v += [d[(j + i) % n] for i in range(block)]
        out.append(avg(v[:n]))
    out.sort(); return out[int(reps * .025)], out[int(reps * .975) - 1]


def ets_alpha(y):
    """showdown.ets가 고른 (수준 계수, 계절 계수). 같은 격자, 같은 기준으로 다시 찾는다."""
    def sse(a, g):
        lvl = sum(y[:7]) / 7; c = [v - lvl for v in y[:7]]; q = 0
        for t in range(7, len(y)):
            e = y[t] - lvl - c[t % 7]; q += e * e; lvl += a * e; c[t % 7] += g * (1 - a) * e
        return q
    return min(((a, g) for a in (.05, .1, .2, .3, .5, .7, .9) for g in (.01, .05, .1, .2, .3)), key=lambda p: sse(*p))


def leak_demo(d):
    """시험 날짜의 앞뒤 값을 볼 수 있으면 생기는 착시. 어제와 내일의 평균으로 채운 오차와, 미래를 못 보는 지난주 값의 오차."""
    leak, honest = {}, {}
    for n, x in d["series"].items():
        v, L, G = x["values"], [], []
        for o in d["origins"]:
            q = s.scale(v[o - 730:o]); L.append(avg([abs(v[t] - (v[t - 1] + v[t + 1]) / 2) for t in range(o, o + 14)]) / q)
            G.append(avg([abs(a - b) for a, b in zip(v[o:o + 14], s.seasonal_naive(v[:o], 14))]) / q)
        leak[n], honest[n] = avg(L), avg(G)
    return leak, honest


if __name__ == "__main__":
    d, res, cover = load(); ms = list(res)
    print("평균이 가장 작은 방법", {n: min(ms, key=lambda m: avg(res[m][n])) for n in d["series"]})
    print("중앙값이 가장 작은 방법", {n: min(ms, key=lambda m: median(res[m][n])) for n in d["series"]})
    out = {("ml", 2)}
    for m in ms:
        first = sum(min(ms, key=lambda k: res[k][n][i]) == m for n in d["series"] for i in range(12))
        print(m.ljust(15), "평균", round(overall(res, m), 3), "중앙값", round(overall(res, m, median), 3), "ML 3월 구간 빼면", round(overall(res, m, skip=out), 3), "72구간 중 1등", first)
    for a, b in (("timesfm-2.5", "seasonal-naive"), ("chronos-2", "seasonal-naive"), ("ets", "seasonal-naive"), ("seasonal-ar", "seasonal-naive"), ("timesfm-2.5", "ets"), ("chronos-2", "ets"), ("chronos-2", "timesfm-2.5")):
        g = by_date(res, a, b); print(f"{a} - {b}: 구간 {wins(res, a, b)}/72, 날짜 {sum(x < 0 for x in g)}/12, 부호검정 p={sign_p(g):.3f}, 평균 차이 {avg(g):.3f}, 95% 구간", *[tuple(round(z, 3) for z in bootstrap(g, k)) for k in (1, 2, 3)])
    print("\nWeather 문서"); v = d["series"]["weather"]["values"]
    for i, o in enumerate(d["origins"]):
        y = v[o - 730:o]; print(day(d, o), "실제 평균", round(avg(v[o:o + 14])), "직전 14일", round(avg(y[-14:])), "지수평활", round(avg(s.ets(y, 14))), "계수", ets_alpha(y), *[f"{m} {res[m]['weather'][i]:.2f}" for m in ("ets", "timesfm-2.5", "chronos-2")])
    for m in ms: print(m, "Weather 평균", round(avg(res[m]["weather"]), 2), "4월 27일 빼면", round(avg([x for i, x in enumerate(res[m]["weather"]) if i != 4]), 2))
    print("지수평활이 TimesFM, Chronos-2보다 나은 Weather 구간", [sum(a < b for a, b in zip(res["ets"]["weather"], res[m]["weather"])) for m in ("timesfm-2.5", "chronos-2")])
    v = d["series"]["ml"]["values"]; o = d["origins"][2]; print("\nML 3월 구간 실제 값", v[o:o + 14], "직전 28일 평균", round(avg(v[o - 28:o])))
    lk, hn = leak_demo(d); print("\n앞뒤 날을 본 채우기", round(avg(list(lk.values())), 3), "지난주 값", round(avg(list(hn.values())), 3), {n: (round(lk[n], 2), round(hn[n], 2)) for n in lk})
