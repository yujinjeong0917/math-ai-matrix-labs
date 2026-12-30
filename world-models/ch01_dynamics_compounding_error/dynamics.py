"""1장. 기록에서 다음 속도와 위치를 배우고, 한 걸음 오차와 여러 걸음 오차를 비교한다. 표준 라이브러리만 쓴다."""
import random
import cup


def solve(A, b):
    """연립방정식 A w = b (가우스 소거)"""
    n = len(A); M = [r[:] + [y] for r, y in zip(A, b)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i])); M[i], M[p] = M[p], M[i]; d = M[i][i]; M[i] = [v / d for v in M[i]]
        for r in range(n):
            if r != i: c = M[r][i]; M[r] = [u - c * v for u, v in zip(M[r], M[i])]
    return [m[n] for m in M]


def fit(F, y, ridge=1e-6):
    """최소제곱: 오차 제곱의 합이 가장 작은 계수. ridge는 0으로 나누는 일만 막는 아주 작은 값"""
    k = len(F[0]); A = [[0.0] * k for _ in range(k)]; b = [0.0] * k
    for f, t in zip(F, y):
        for i in range(k):
            b[i] += f[i] * t
            for j in range(i, k): A[i][j] += f[i] * f[j]
    for i in range(k):
        A[i][i] += ridge
        for j in range(i): A[i][j] = A[j][i]
    return solve(A, b)


def rows(eps):
    """[(위치, 속도, 행동, 다음 위치, 다음 속도)]. 탁자 왼쪽 벽(0cm)에 닿은 걸음은 뺀다."""
    return [e[:5] for ep in eps for e in ep if e[0] > 0 and e[3] > 0]


def linear(eps):
    """직선 식: 다음 속도 = c0 + c1 속도 + c2 행동, 다음 위치 = 위치 + d0 + d1 속도 + d2 행동"""
    R = rows(eps); F = [[1.0, v, a] for _, v, a, _, _ in R]
    c = fit(F, [r[4] for r in R]); d = fit(F, [r[3] - r[0] for r in R])
    f = lambda x, v, a: (max(0.0, x + d[0] + d[1] * v + d[2] * a), c[0] + c[1] * v + c[2] * a)
    f.c, f.d = c, d; return f


def shaped(eps, split=True):
    """모양을 고친 식: 마찰은 움직이는 반대쪽으로 걸리고 속도는 0에서 멈춘다. split이면 마른 곳과 젖은 곳의 마찰을 따로 배운다."""
    sg = lambda w: (w > 0) - (w < 0); F, y = [], []
    for x, v, a, _, v2 in rows(eps):
        if v2 and sg(v2) == sg(v) and abs(v2) < cup.VMAX - 0.01:
            wet = split and cup.WET[0] <= x < cup.WET[1]; F.append([a, -sg(v2) * (not wet), -sg(v2) * wet][:2 + split]); y.append(v2 - v)
    p, dry, wet = fit(F, y) if split else (lambda c: (c[0], c[1], c[1]))(fit(F, y))
    def f(x, v, a):
        w = v + p * a; k = wet if cup.WET[0] <= x < cup.WET[1] else dry
        w = max(0.0, w - k) if w > 0 else min(0.0, w + k); w = max(-cup.VMAX, min(cup.VMAX, w)); return max(0.0, x + w), w
    f.c = (p, dry, wet); return f


truth = lambda x, v, a: cup.step(x, v, a)[:2]     # 진짜 규칙(흔들림 없음)


def windows(eps, n=20):
    """n걸음 내내 떨어지지도 벽에 닿지도 않은 구간만: (시작 위치, 시작 속도, 행동 n개, 실제 위치 n개)"""
    out = []
    for ep in eps:
        for t in range(0, len(ep) - n + 1):
            w = ep[t:t + n]
            if not w[-1][6] and min(e[3] for e in w) > 0 and w[0][0] > 0: out.append((w[0][0], w[0][1], [e[2] for e in w], [e[3] for e in w]))
    return out


def roll(f, x, v, acts):
    out = []
    for a in acts: x, v = f(x, v, a); out.append(x)
    return out


def errors(f, W, n=20):
    """걸음 수별 위치 오차(cm)의 평균"""
    s = [0.0] * n
    for x, v, acts, real in W:
        for i, p in enumerate(roll(f, x, v, acts)): s[i] += abs(p - real[i])
    return [e / len(W) for e in s]


mean = lambda v: sum(v) / len(v)
def sd(v): m = mean(v); return (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** .5
