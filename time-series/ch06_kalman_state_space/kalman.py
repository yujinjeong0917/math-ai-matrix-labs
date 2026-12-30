"""6장. 로컬 레벨 모형의 칼만 필터로 흔들리는 온도계에서 기온을 되찾는다. 표준 라이브러리만 쓴다."""
import json, math, random
from pathlib import Path
HERE = Path(__file__).parent
SD, SPLIT = 5.0, 730                         # 일부러 더한 측정 잡음의 표준편차(도), 이동 분산 q를 정하는 앞 730일
GAPS = [(890, 904), (1000, 1014)]            # 측정이 빠진 두 구간
avg = lambda v: sum(v) / len(v)
rmse = lambda a, b: math.sqrt(avg([(x - y) ** 2 for x, y in zip(a, b)]))


def update(m, P, z, R):
    """예상 m(분산 P)과 측정 z(분산 R)를 섞는다. (칼만 이득, 새 추정값, 새 분산)"""
    K = P / (P + R); return K, m + K * (z - m), (1 - K) * P


def kalman(z, q, R, m0=None, P0=None):
    """로컬 레벨 모형. 측정이 None인 날은 예상만 한다. 날마다 (예상, 예상 분산, 이득, 추정값, 추정 분산)과 로그가능도."""
    m, P, out, ll = (z[0] if m0 is None else m0), (R if P0 is None else P0), [], 0.0
    for t, x in enumerate(z):
        pm, pP = (m, P + q) if t else (m, P)
        if x is None: K, m, P = 0.0, pm, pP
        else:
            if t: S = pP + R; ll -= .5 * (math.log(2 * math.pi * S) + (x - pm) ** 2 / S)
            K, m, P = update(pm, pP, x, R)
        out.append((pm, pP, K, m, P))
    return out, ll


def ses(z, a, m0):
    """단순 지수평활: 예상에 오차의 a배를 더한다"""
    out, m = [], m0
    for x in z: m += a * (x - m); out.append(m)
    return out


def steady_gain(q, R):  # 정상 상태의 예상 분산 P는 P = (1-K)P + q를 만족한다
    P = (q + math.sqrt(q * q + 4 * q * R)) / 2; return P / (P + R)


def moving(z, k): return [avg(z[max(0, t - k + 1):t + 1]) for t in range(len(z))]


def data(sd=SD, seed=6):
    true = json.loads((HERE / "series.json").read_text())["series"]["seoul_temp"]["values"]
    R = random.Random(seed); return true, [x + R.gauss(0, sd) for x in true]


def choose_q(z, R):
    """앞 730일의 흔들리는 측정만 보고 로그가능도가 가장 큰 q를 고른다(깨끗한 기온은 보지 않는다)."""
    return max([.5, 1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20], key=lambda q: kalman(z[:SPLIT], q, R)[1])


def repeat(seeds=range(1, 13)):
    """잡음을 새로 만들어 되풀이한다. 뒤 구간의 (7일 평균 RMSE, 칼만 RMSE, 80% 구간 적중률)"""
    rows, R = [], SD ** 2
    for s in seeds:
        T, z = data(seed=s); out, _ = kalman(z, choose_q(z, R), R); est = [o[3] for o in out]
        rows.append((rmse(moving(z, 7)[SPLIT:], T[SPLIT:]), rmse(est[SPLIT:], T[SPLIT:]), avg([abs(a - o[3]) <= 1.28155 * math.sqrt(o[4]) for a, o in zip(T[SPLIT:], out[SPLIT:])])))
    return rows


def change_ratio(v, h=7):
    """h일 변화의 제곱 평균이 하루 변화의 몇 배인지. 로컬 레벨 모형이 맞으면 h배에 가깝다."""
    f = lambda k: avg([(b - a) ** 2 for a, b in zip(v, v[k:])]); return f(h) / f(1)


def coverage_by_q(q, seeds=range(1, 13)):
    """하루 이동 분산을 q로 못 박았을 때 뒤 구간의 80% 구간 적중률(12번 평균)"""
    out = []
    for s in seeds:
        T, z = data(seed=s); o, _ = kalman(z, q, SD ** 2); out.append(avg([abs(a - x[3]) <= 1.28155 * math.sqrt(x[4]) for a, x in zip(T[SPLIT:], o[SPLIT:])]))
    return avg(out)


if __name__ == "__main__":
    K, m, P = update(20, 4, 24, 1); print("손계산 이득", K, "추정값", m, "분산", round(P, 2), "| 측정 분산이 16이면", update(20, 4, 24, 16))
    print("하루 이동 분산 3.2를 더하면 예상 분산", round(P + 3.2, 2), "정상 상태 이득", round(steady_gain(3.2, 1), 3))
    print("측정이 없는 날의 분산: 추정 0.8에서", [round(.8 + 3.2 * i, 1) for i in range(1, 5)])
    true, z = data(); R = SD ** 2; q = choose_q(z, R); out, _ = kalman(z, q, R); test = range(SPLIT, len(z)); pick = lambda v: [v[t] for t in test]
    est = [o[3] for o in out]; print("기온의 하루 변화 표준편차", round(math.sqrt(avg([(b - a) ** 2 for a, b in zip(true, true[1:])])), 2), "고른 q", q, "정상 상태 이득", round(steady_gain(q, R), 3), "마지막 이득", round(out[-1][2], 3))
    print("뒤", len(test), "일 RMSE: 측정 그대로", round(rmse(pick(z), pick(true)), 2), "예상만", round(rmse(pick([o[0] for o in out]), pick(true)), 2), "7일 평균", round(rmse(pick(moving(z, 7)), pick(true)), 2), "3일 평균", round(rmse(pick(moving(z, 3)), pick(true)), 2), "칼만", round(rmse(pick(est), pick(true)), 2))
    s = ses(z, steady_gain(q, R), z[0]); print("지수평활과의 차이(뒤 구간 최댓값)", max(abs(a - b) for a, b in zip(pick(s), pick(est))))
    print("잡음 표준편차별 (측정, 칼만):", {sd: (lambda T, Z: (choose_q(Z, sd * sd), round(rmse(Z[SPLIT:], T[SPLIT:]), 2), round(rmse([o[3] for o in kalman(Z, choose_q(Z, sd * sd), sd * sd)[0]][SPLIT:], T[SPLIT:]), 2)))(*data(sd)) for sd in (1, 2, 5, 8)})
    zz = [None if any(a <= t < b for a, b in GAPS) else x for t, x in enumerate(z)]; o2, _ = kalman(zz, q, R)
    half = [1.28155 * math.sqrt(o[4]) for o in o2]; hit = lambda T: round(avg([abs(true[t] - o2[t][3]) <= half[t] for t in T]), 3)
    for a, b in GAPS: print("빠진 구간", a, "직전 폭", round(2 * half[a - 1], 1), "첫날", round(2 * half[a], 1), "마지막 날", round(2 * half[b - 1], 1), "다시 잰 날", round(2 * half[b], 1), "적중", sum(abs(true[t] - o2[t][3]) <= half[t] for t in range(a, b)), "/", b - a)
    print("80% 구간 적중(측정 있는 뒤 구간)", hit([t for t in test if zz[t] is not None]))
    rep = repeat(); print("잡음을 새로 만든 12번: 칼만이 7일 평균보다 나은 횟수", sum(b < a for a, b, _ in rep), "80% 구간 적중", round(min(r[2] for r in rep), 2), "~", round(max(r[2] for r in rep), 2))
    print("하루 이동 분산을 못 박았을 때 80% 구간 적중(12번 평균)", {v: round(coverage_by_q(v), 2) for v in (1, 2, 4.75)}, "실제 하루 변화의 분산", round(avg([(b - a) ** 2 for a, b in zip(true, true[1:])]), 2))
    print("7일 변화의 제곱 평균은 하루 변화의", round(change_ratio(true), 2), "배(모형대로면 7배)")
    print("측정이 빠진 두 주의 실제 기온", true[GAPS[1][0]:GAPS[1][1]])
