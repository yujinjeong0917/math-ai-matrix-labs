"""1장. 자기상관 계수와 동전 임의보행의 가성회귀 모의실험. 표준 라이브러리만 쓴다."""
import json, math, random
from pathlib import Path
HERE = Path(__file__).parent; SEED, RUNS = 20261230, 1000
T975 = {50: (2.0106, 2.0117), 200: (1.9720, 1.9721), 800: (1.9630, 1.9630)}  # 길이별 t 분포 97.5% 값(수준은 자유도 n-2, 차분은 n-3)
avg = lambda v: sum(v) / len(v)


def acf(y, k):
    m = avg(y); return sum((y[t] - m) * (y[t - k] - m) for t in range(k, len(y))) / sum((x - m) ** 2 for x in y)


def corr(x, y):
    a, b = avg(x), avg(y)
    return sum((p - a) * (q - b) for p, q in zip(x, y)) / math.sqrt(sum((p - a) ** 2 for p in x) * sum((q - b) ** 2 for q in y))


def diff(v, k=1): return [v[t] - v[t - k] for t in range(k, len(v))]


def residual(x, y):
    """y를 x로 회귀한 직선의 잔차"""
    a, b = avg(x), avg(y); s = sum((p - a) * (q - b) for p, q in zip(x, y)) / sum((p - a) ** 2 for p in x)
    return [q - b - s * (p - a) for p, q in zip(x, y)]


def walk(R, n):
    """앞면이면 +1, 뒷면이면 -1을 쌓은 값"""
    x, out = 0, []
    for _ in range(n): x += 1 if R.random() < .5 else -1; out.append(x)
    return out


def significant(r, n, crit): return abs(r) * math.sqrt((n - 2) / (1 - r * r)) > crit


def simulate(n, runs=RUNS):
    R = random.Random(SEED + n); pairs = [(walk(R, n), walk(R, n)) for _ in range(runs)]
    lv = [corr(a, b) for a, b in pairs]; df = [corr(diff(a), diff(b)) for a, b in pairs]; med = lambda v: sorted(map(abs, v))[runs // 2]
    return dict(pairs=pairs, level=lv, change=df, med=(med(lv), med(df)), big=(avg([abs(r) > .5 for r in lv]), avg([abs(r) > .5 for r in df])),
                reject=(avg([significant(r, n, T975[n][0]) for r in lv]), avg([significant(r, n - 1, T975[n][1]) for r in df])))


def load(): return {n: s["values"] for n, s in json.loads((HERE / "series.json").read_text())["series"].items()}
def recent(v, o=1043, k=182): return v[o - k:o]  # 2026-05-11 ~ 2026-11-08
def three(a, b): return [corr(a, b), corr(diff(a), diff(b)), corr(diff(a, 7), diff(b, 7))]


if __name__ == "__main__":
    y = [10, 30, 10, 30, 10, 30]; print("손계산 자기상관: 시차 1, 2 ->", round(acf(y, 1), 2), round(acf(y, 2), 2)); print("연습:", [round(acf([1, 2, 3, 4, 5], k), 2) for k in (1, 2)])
    V = load(); c = recent(V["calculus"]); print("Calculus 182일 시차 1~14", [round(acf(c, k), 2) for k in range(1, 15)], "기준 폭", round(1.96 / math.sqrt(182), 3))
    for n in (50, 200, 800):
        s = simulate(n); print(f"길이 {n}: |r| 중앙값 수준 {s['med'][0]:.2f} 차분 {s['med'][1]:.2f}, |r|>0.5 수준 {s['big'][0]:.3f} 차분 {s['big'][1]:.3f}, 유의 판정 수준 {s['reject'][0]:.3f} 차분 {s['reject'][1]:.3f}")
        if n == 50:
            i = max(range(RUNS), key=lambda i: s["level"][i]); a, b = s["pairs"][i]; res = [acf(residual(p, q), 1) for p, q in s["pairs"]]
            print("  가장 닮은 쌍", i, "r", round(s["level"][i], 3), "결정계수", round(s["level"][i] ** 2, 2), "차분 뒤", round(s["change"][i], 2), "같은 방향으로 움직인 날", sum(x == y for x, y in zip(diff(a), diff(b))), "/ 49", "잔차 시차1", round(acf(residual(a, b), 1), 2), "1,000쌍 중앙값", round(sorted(res)[500], 2))
    print("Calculus와 대한민국: 수준, 1일 차분, 7일 차분", [round(x, 2) for x in three(V["calculus"], V["korea"])]); print("Calculus와 Machine learning:", [round(x, 2) for x in three(V["calculus"], V["ml"])])
