"""7장. 다음 화면을 맞히는 모델과 다음 표현을 맞히는 모델. 표준 라이브러리만 쓴다.
화면은 22칸이다. 앞 11칸은 탁자(0, 10, ..., 100cm 자리), 뒤 11칸은 컵과 상관없는 배경 무늬.
두 모델 모두 화면 한 장을 숫자 2개로 줄이고, 지금과 직전의 숫자, 행동으로 다음을 맞힌다."""
import json, math, random, sys
from pathlib import Path
import cup
HERE = Path(__file__).parent; CELLS, D, K = 11, 22, 2
KEEPS, SEEDS, SIZE = (0, 0.5, 0.9, 0.99), 5, 0.5   # 무늬가 이어지는 정도, 시드 수, 무늬의 표준편차
dot = getattr(math, "sumprod", None) or (lambda a, b: sum(x * y for x, y in zip(a, b)))


def screen(x, pattern):
    """컵은 이웃한 두 칸에 나뉘어 비친다. 두 칸의 합은 늘 1"""
    p = [0.0] * CELLS; i = min(CELLS - 2, int(x // 10)); f = x / 10 - i; p[i], p[i + 1] = 1 - f, f
    return p + pattern


def frames(episodes, seed, keep, size):
    """[(직전 화면, 지금 화면, 다음 화면, 행동, 지금 위치)]. 무늬는 keep만큼 이어지고 나머지는 새로 뽑힌다."""
    rng = random.Random(seed * 1000 + round(keep * 100)); out = []
    for ep in cup.collect(episodes, seed):
        xs = [ep[0][0]] + [e[3] for e in ep if not e[6]]; b = [rng.gauss(0, 1) for _ in range(CELLS)]; fr = []
        for x in xs:
            fr.append(screen(x, [size * v for v in b])); b = [keep * v + math.sqrt(1 - keep ** 2) * rng.gauss(0, 1) for v in b]
        out += [(fr[t - 1], fr[t], fr[t + 1], ep[t][2], xs[t]) for t in range(1, len(xs) - 1)]
    return out


def solve(A, B):
    """A X = B (가우스 소거)"""
    n = len(A); M = [list(a) + list(b) for a, b in zip(A, B)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i])); M[i], M[p] = M[p], M[i]; d = M[i][i] or 1e-300; M[i] = [v / d for v in M[i]]
        for r in range(n):
            if r != i and M[r][i]: c = M[r][i]; M[r] = [u - c * v for u, v in zip(M[r], M[i])]
    return [m[n:] for m in M]


class Moments:
    """자료를 한 번 훑어 공분산만 남긴다. 순서는 직전 22, 지금 22, 다음 22, 행동 1, 위치 1"""
    def __init__(s, rows):
        cols = [list(c) for c in zip(*(r[0] + r[1] + r[2] + [float(r[3]), r[4]] for r in rows))]; n = len(rows)
        s.n, s.mean = n, [sum(c) / n for c in cols]; cols = [[v - m for v in c] for c, m in zip(cols, s.mean)]
        s.C = [[0.0] * len(cols) for _ in cols]
        for i, a in enumerate(cols):
            for j in range(i, len(cols)): s.C[i][j] = s.C[j][i] = dot(a, cols[j]) / n


F0, F1, F2, ACT, POS = 0, D, 2 * D, 3 * D, 3 * D + 1
T = lambda M: [list(c) for c in zip(*M)]
mul = lambda A, B: [[dot(a, b) for b in T(B)] for a in A]


def encode_cov(m, W):
    """입력 h = (지금 표현, 직전 표현, 행동)의 공분산 H와, 원래 신호 전부와의 공분산 R(2K+1줄)"""
    C = m.C; R = [[dot(w, col) for col in zip(*C[o:o + D])] for o in (F1, F0) for w in W] + [C[ACT]]
    H = [[dot(w, r[o:o + D]) for o in (F1, F0) for w in W] + [r[ACT]] for r in R]
    return H, R


def spread(m, W):
    """표현 숫자들의 공분산(지금 화면)"""
    S = [r[F1:F1 + D] for r in m.C[F1:F1 + D]]; return mul(mul(W, S), T(W))


def unit(m, W):
    """표현의 분산을 1로, 서로 겹침(공분산)을 0으로 맞춘다."""
    out = []; S = [r[F1:F1 + D] for r in m.C[F1:F1 + D]]
    for w in W:
        for o in out: c = dot(o, [dot(s, w) for s in S]); w = [a - c * b for a, b in zip(w, o)]
        v = math.sqrt(dot(w, [dot(s, w) for s in S])); out.append([a / v for a in w])
    return out


def inverse(m):
    """지금 화면 공분산의 역행렬. 칸마다 흔들림이 달라도 고르게 배우도록 기울기에 곱한다."""
    return solve([[v + (1e-6 if i == j else 0) for j, v in enumerate(r[F1:F1 + D])] for i, r in enumerate(m.C[F1:F1 + D])], [[float(i == j) for j in range(D)] for i in range(D)])


def start(seed): rng = random.Random(seed + 77); return [[rng.gauss(0, 1) for _ in range(D)] for _ in range(K)]


def next_rep(m, seed, rule="spread", steps=1500, lr=0.3, decay=0.01, watch=()):
    """다음 표현을 맞힌다. rule: none(아무 장치 없음), stop(목표 쪽 기울기 끊기), spread(분산 1 유지)"""
    W = unit(m, start(seed)); P = [[0.0] * (2 * K + 1) for _ in range(K)]; log = {}; inv = inverse(m)
    for i in range(steps + 1):
        H, R = encode_cov(m, W); Q = [[dot(w, r[F2:F2 + D]) for w in W] for r in R]                 # h와 목표의 공분산
        if rule == "spread": P = T(solve(H, Q))                                                     # 그때그때 가장 좋은 예측식
        PH = mul(P, H); gP = [[a - b for a, b in zip(x, y)] for x, y in zip(PH, T(Q))]
        if i in watch or i == steps:
            tgt = [dot(w, [dot(r[F2:F2 + D], w) for r in m.C[F2:F2 + D]]) for w in W]
            loss = sum(dot(PH[k], P[k]) - 2 * dot(P[k], [q[k] for q in Q]) + tgt[k] for k in range(K))
            sd = [math.sqrt(max(0, spread(m, W)[k][k])) for k in range(K)]; log[i] = [loss, sum(sd) / K, [w[:] for w in W]]
        if i == steps: break
        # 틀린 값 E와 원래 신호의 공분산 -> 인코더 기울기
        Ef = [[dot(P[k], c) for c in zip(*R)] for k in range(K)]
        W2C = [[dot(w, c) for c in zip(*m.C[F2:F2 + D])] for w in W]; Ef = [[a - b for a, b in zip(x, y)] for x, y in zip(Ef, W2C)]
        g = [[sum(P[k][j] * Ef[k][F1 + d] + P[k][K + j] * Ef[k][F0 + d] for k in range(K)) - (Ef[j][F2 + d] if rule != "stop" else 0) for d in range(D)] for j in range(K)]
        W = [[w - lr * (a + decay * w) for w, a in zip(x, y)] for x, y in zip(W, mul(g, inv))]
        if rule == "spread": W = unit(m, W)
        else: P = [[p - lr * (a + decay * p) for p, a in zip(x, y)] for x, y in zip(P, gP)]
    return W, log


def next_screen(m, seed, steps=1500):
    """다음 화면 22칸을 모두 맞힌다. 화면 -> 숫자 2개 -> 다음 화면"""
    W = unit(m, start(seed)); lam = max(sum(abs(v) for v in r[F1:F1 + D]) for r in m.C[F1:F1 + D])
    for i in range(steps + 1):
        H, R = encode_cov(m, W); B = T(solve(H, [r[F2:F2 + D] for r in R]))                          # 다음 화면 칸마다 가장 좋은 예측식
        if i == steps: break
        Ef = [[dot(b, c) - y for c, y in zip(zip(*R), m.C[F2 + k])] for k, b in enumerate(B)]
        g = [[sum(B[k][j] * Ef[k][F1 + d] + B[k][K + j] * Ef[k][F0 + d] for k in range(D)) for d in range(D)] for j in range(K)]
        size = sum(b[j] ** 2 for b in B for j in range(2 * K)); W = unit(m, [[w - a / (size * lam) for w, a in zip(x, y)] for x, y in zip(W, g)])
    err = [m.C[F2 + k][F2 + k] - dot(b, [r[F2 + k] for r in R]) for k, b in enumerate(B)]
    return W, sum(err[:CELLS]), sum(err[CELLS:])


def reader(m, W):
    """표현 2개 -> 위치(cm)를 읽는 직선 식(프로브). 학습 자료로만 맞춘다. 표준편차가 100만분의 1보다 작으면 읽을 차이가 없다고 본다."""
    S = spread(m, W)
    if max(S[k][k] for k in range(K)) < 1e-12: return lambda f: m.mean[POS]
    c = [v[0] for v in solve(S, [[dot(w, m.C[POS][F1:F1 + D])] for w in W])]
    ruler = [dot(c, col) for col in zip(*W)]; b = m.mean[POS] - dot(ruler, m.mean[F1:F1 + D])
    return lambda f: b + dot(ruler, f)


def read_error(m, W, test):
    r = reader(m, W); return math.sqrt(sum((r(t[1]) - t[4]) ** 2 for t in test) / len(test))


def share(m, W):
    """표현의 분산 가운데 배경 칸이 만든 몫"""
    S = [r[F1:F1 + D] for r in m.C[F1:F1 + D]]; bg = tot = 0
    for w in W:
        b = [0.0] * CELLS + w[CELLS:]; c = w[:CELLS] + [0.0] * CELLS; x = dot(b, [dot(s, b) for s in S]); bg += x; tot += x + dot(c, [dot(s, c) for s in S])
    return bg / tot


def compare(keep, seed, size=SIZE):
    m = Moments(frames(150, seed, keep, size)); test = frames(60, seed + 1000, keep, size)
    Wp, lc, lb = next_screen(m, seed); Wr, log = next_rep(m, seed)
    mean = m.mean[POS]; base = math.sqrt(sum((t[4] - mean) ** 2 for t in test) / len(test))
    return dict(screen=read_error(m, Wp, test), rep=read_error(m, Wr, test), base=base, loss_cup=lc, loss_bg=lb, share_screen=share(m, Wp), share_rep=share(m, Wr), n=m.n)


WATCH = (0, 1, 3, 10, 30, 100, 200, 300, 500, 700, 1000, 1500)


def collapse(seed, rules=("none", "stop", "spread"), steps=1500):
    m = Moments(frames(150, seed, 0, SIZE)); test = frames(60, seed + 1000, 0, SIZE); out = {}
    for r in rules:
        _, log = next_rep(m, seed, r, steps, watch=WATCH); out[r] = {i: [l, s, read_error(m, W, test)] for i, (l, s, W) in log.items()}
    return out


if __name__ == "__main__":
    f = HERE / "results.json"
    if "--run" in sys.argv:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor() as ex:
            J = {k: ex.submit(compare, *k) for k in [(q, s) for q in KEEPS for s in range(SEEDS)] + [(0, s, 0.0) for s in range(SEEDS)]}; C = [ex.submit(collapse, s) for s in range(SEEDS)]
            f.write_text(json.dumps({"compare": {("clean" if len(k) == 3 else str(k[0])) + f"|{k[1]}": v.result() for k, v in J.items()}, "collapse": [c.result() for c in C]}))
    d = json.loads(f.read_text())
    print("컵 위치를 읽은 오차(cm), 시드 5개 평균 (최소~최대)")
    for q in ("clean", *map(str, KEEPS)):
        r = [d["compare"][f"{q}|{s}"] for s in range(SEEDS)]; g = lambda k: f"{sum(x[k] for x in r) / SEEDS:6.2f} ({min(x[k] for x in r):.2f}~{max(x[k] for x in r):.2f})"
        print(q.ljust(6), "다음 화면", g("screen"), "다음 표현", g("rep"), "평균 위치만", g("base"), "| 화면 오차 중 배경", f"{sum(x['loss_bg'] / (x['loss_bg'] + x['loss_cup']) for x in r) / SEEDS:.3f}", "| 표현 속 배경", f"{sum(x['share_screen'] for x in r) / SEEDS:.2f} {sum(x['share_rep'] for x in r) / SEEDS:.2f}")
    print("붕괴 실험: 걸음, 예측 손실, 표현의 표준편차, 위치 오차(cm) (시드 5개 평균)")
    for r in ("none", "stop", "spread"):
        for i in ("0", "100", "300", "1000", "1500"):
            v = [c[r][i] for c in d["collapse"]]; print(r.ljust(6), i.rjust(5), *(f"{sum(x[j] for x in v) / SEEDS:.5f}" for j in range(3)))
