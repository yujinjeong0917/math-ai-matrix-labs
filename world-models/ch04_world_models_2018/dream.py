"""4장. 화면을 짧은 숫자로 줄이는 V, 다음을 여러 가능성으로 예측하는 M, M이 만든 꿈에서만 훈련하는 C.
World Models(2018)의 생각을 컵 하나로 줄인 작은 모형이다. 표준 라이브러리만 쓴다.
이 장의 점수: 40걸음 뒤 컵이 서 있는 자리(cm). 떨어지면 0점. 탁자가 100cm이니 진짜 점수는 100을 넘을 수 없다."""
import json, math, random, sys
from pathlib import Path
import cup
HERE = Path(__file__).parent
avg = lambda v: sum(v) / len(v)
sd = lambda v: math.sqrt(sum((x - avg(v)) ** 2 for x in v) / len(v))
TAUS, SEEDS, EPISODES = (0.1, 0.25, 0.5, 1.0, 1.5, 2.0), 20, 60

# ---- V: 화면 20칸을 숫자 몇 개로 줄이기(선형 오토인코더의 정답인 주성분 분석) ----
CELLS, WIDE, GRAIN = 20, 8.0, 0.02


def screen(x, rng=None):
    """5cm 칸 20개의 밝기. 컵은 가운데가 1이고 옆으로 갈수록 흐려진다. 화면 잡음의 표준편차는 0.02"""
    return [math.exp(-((5 * i + 2.5 - x) / WIDE) ** 2 / 2) + (rng.gauss(0, GRAIN) if rng else 0) for i in range(CELLS)]


def fit_v(X, k):
    """평균 화면과, 화면을 가장 잘 되살리는 방향 k개"""
    mu = [avg(c) for c in zip(*X)]; Z = [[a - b for a, b in zip(x, mu)] for x in X]; n = len(Z)
    C = [[sum(z[i] * z[j] for z in Z) / n for j in range(CELLS)] for i in range(CELLS)]; W = []
    for r in range(k):
        w = [math.sin((r + 1) * (i + 1)) for i in range(CELLS)]
        for _ in range(300):
            w = [sum(a * b for a, b in zip(c, w)) for c in C]
            for u in W: d = sum(a * b for a, b in zip(u, w)); w = [a - d * b for a, b in zip(w, u)]
            s = math.sqrt(sum(a * a for a in w)); w = [a / s for a in w]
        W.append(w)
    return mu, W


def encode(v, s, k=None): mu, W = v; return [sum(a * (b - m) for a, b, m in zip(w, s, mu)) for w in W[:k]]
def decode(v, z): mu, W = v; return [m + sum(c * w[i] for c, w in zip(z, W)) for i, m in enumerate(mu)]


def v_errors(kmax=8, n=600, seed=0):
    """숫자 k개로 줄였다 되살린 화면의 칸별 오차(RMSE). 맞출 때 쓰지 않은 화면으로 잰다."""
    rng = random.Random(seed); X = [screen(rng.uniform(0, 100), rng) for _ in range(n)]; v = fit_v(X, kmax)
    T = [screen(rng.uniform(0, 100), rng) for _ in range(300)]; base = math.sqrt(avg([(a - m) ** 2 for t in T for a, m in zip(t, v[0])]))
    return v, base, [math.sqrt(avg([(a - b) ** 2 for t in T for a, b in zip(t, decode(v, encode(v, t, k)))])) for k in range(1, kmax + 1)]


# ---- M의 생각: 다음을 값 하나가 아니라 가능성의 섞임으로 ----
def release(n=400, x=42.8, v=4.0, seed=0):
    """같은 자리, 같은 속도로 놓은 컵이 멈춘 자리. 50cm에서 물기를 만나느냐에 따라 갈린다."""
    rng = random.Random(seed); out = []
    for _ in range(n):
        a, b = x, v
        while b > 0: a, b, _ = cup.step(a, b, 0, rng)
        out.append(a)
    return out


gauss = lambda x, m, s: math.exp(-((x - m) / s) ** 2 / 2) / (s * math.sqrt(2 * math.pi))


def fit_mixture(xs, iters=200):
    """정규분포 두 개의 섞임을 EM으로 맞춘다: [(비중, 가운데, 표준편차), ...]"""
    s = sorted(xs); n = len(s); P = [(0.5, s[n // 4], 2.0), (0.5, s[3 * n // 4], 2.0)]
    for _ in range(iters):
        R = []
        for x in xs: g = [w * gauss(x, m, t) for w, m, t in P]; R.append([a / sum(g) for a in g])
        Q = []
        for k in range(2):
            c = sum(r[k] for r in R); m = sum(r[k] * x for r, x in zip(R, xs)) / c
            Q.append((c / n, m, math.sqrt(sum(r[k] * (x - m) ** 2 for r, x in zip(R, xs)) / c)))
        P = Q
    return P


def tempered(p, tau):
    """비중을 1/온도 제곱해 다시 합이 1이 되게 나눈다. 온도가 낮으면 큰 쪽으로 몰린다."""
    q = [a ** (1 / tau) for a in p]; return [a / sum(q) for a in q]


# ---- 꿈: 기록으로 배운 한 걸음 모델 ----
XB, VB = 5.0, 2.0   # 위치 5cm, 속도 2cm씩 나눈 칸
cell = lambda x, u: (max(0, min(19, int(x // XB))), int(math.floor(u / VB)))


class Dream:
    """칸(위치, 민 뒤의 속도)마다 기록에서 세 가지를 센다: 떨어진 비율(모든 칸에 떨어짐과 남음을 half번씩 더 세어 0과 1을 피한다), 속도가 줄어든 평균 크기, 위치의 흩어짐.
    다음은 '떨어진다'와 '탁자 위에 남는다'의 섞임이다. 본 적 없는 칸은 가장 가까운 칸을 빌린다.
    100cm 너머는 한 번도 못 봤으니 마지막 칸(95~100cm)과 같다고 여긴다."""
    def __init__(s, episodes, half=0.5):
        T = {}
        for ep in episodes:
            for x, v, a, x2, v2, r, fell in ep:
                u = v + cup.PUSH * a; T.setdefault(cell(x, u), []).append((abs(u) - abs(v2), x2 - x - v2, fell))
        s.seen = {c: ((sum(t[2] for t in r) + half) / (len(r) + 2 * half), avg([t[0] for t in r]), len(r)) for c, r in T.items()}
        s.noise = sd([t[1] for r in T.values() for t in r]); s.near = {}

    def look(s, x, u):
        c = cell(x, u)
        if c not in s.near: s.near[c] = s.seen[min(s.seen, key=lambda k: (abs(k[0] - c[0]) + abs(k[1] - c[1]), k))]
        return s.near[c]

    def step(s, x, v, a, rng, tau):
        u = v + cup.PUSH * a; p, f, _ = s.look(x, u)
        if p and rng.random() < tempered([p, 1 - p], tau)[0]: return x, 0.0, True
        v = max(0.0, u - f) if u > 0 else min(0.0, u + f); v = max(-cup.VMAX, min(cup.VMAX, v))
        return max(0.0, x + v + rng.gauss(0, s.noise * math.sqrt(tau))), v, False


def act(w, x, v):
    """C: 위치와 속도의 선형식 하나. 숫자 3개뿐이다."""
    s = w[0] + w[1] * x / 100 + w[2] * v / 8; return 1 if s > 0.5 else (-1 if s < -0.5 else 0)


def play(w, stepper, rng, path=None):
    x, v = 10.0, 0.0
    for _ in range(cup.STEPS):
        x, v, fell = stepper(x, v, act(w, x, v), rng)
        if path is not None: path.append(x)
        if fell: return 0.0
    return x


def real(x, v, a, rng): return cup.step(x, v, a, rng)
def score(w, stepper, seed, n=100): rng = random.Random(seed); return [play(w, stepper, rng) for _ in range(n)]


def train(stepper, seed, pop=40, elite=8, gens=20, games=12):
    """간단한 진화 전략: 후보 40개를 뽑아 12판 평균이 높은 8개로 뽑는 분포를 고치기를 20번. 논문의 C는 CMA-ES를 썼다."""
    rng = random.Random(seed); m, s = [1.0, 0.0, 0.0], [3.0, 3.0, 3.0]
    for _ in range(gens):
        P = [[rng.gauss(a, b) for a, b in zip(m, s)] for _ in range(pop)]
        P = sorted(P, key=lambda w: -avg([play(w, stepper, rng) for _ in range(games)]))[:elite]
        m = [avg(c) for c in zip(*P)]; s = [sd(c) + 0.02 for c in zip(*P)]
    return m


def one(seed, tau, half=0.5):
    """기록 모으기부터 다시 한다. tau가 None이면 진짜 환경에서 훈련"""
    if tau == "random":
        rng = random.Random(seed + 5); v = []
        for _ in range(100): e = cup.rollout(cup.random_policy(rng), seed=rng.randrange(10 ** 9)); v.append(0.0 if e[-1][6] else e[-1][3])
        return dict(real=avg(v), fall=avg([a == 0 for a in v]))
    d = Dream(cup.collect(EPISODES, seed), half); st = real if tau is None else (lambda x, v, a, r: d.step(x, v, a, r, tau))
    w = train(st, seed + 100); r = score(w, real, seed + 9000); g = score(w, st, seed + 5000)
    return dict(w=w, dream=avg(g), dream_fall=avg([x == 0 for x in g]), real=avg(r), fall=avg([x == 0 for x in r]))


def walk(w, tau, seed=0, data=0):
    """같은 C를 꿈(tau) 또는 진짜(None)에서 한 판 놀려 본 위치 기록"""
    d = Dream(cup.collect(EPISODES, data)); p = [10.0]
    play(w, real if tau is None else (lambda x, v, a, r: d.step(x, v, a, r, tau)), random.Random(seed), p); return p


def runs(): return json.loads((HERE / "results.json").read_text())


def summary(J):
    out = {}
    for t in [*map(str, TAUS), "None", "random", *(f"half0.1,{t}" for t in (0.5, 1.0, 1.5))]:
        r = [J[f"{t}|{s}"] for s in range(SEEDS)]; g = lambda k: [x[k] for x in r]
        out[t] = {k: (avg(g(k)), sd(g(k))) for k in ("dream", "real", "fall", "dream_fall") if k in r[0]}
    return out


if __name__ == "__main__":
    if "--run" in sys.argv:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor() as ex:
            F = {f"{t}|{s}": ex.submit(one, s, t) for t in (*TAUS, None, "random") for s in range(SEEDS)}
            F |= {f"half0.1,{t}|{s}": ex.submit(one, s, t, 0.1) for t in (0.5, 1.0, 1.5) for s in range(SEEDS)}
            (HERE / "results.json").write_text(json.dumps({k: f.result() for k, f in F.items()}))
    v, base, e = v_errors(); print("V 화면 오차: 평균 화면만", round(base, 3), "숫자 1~8개", [round(x, 3) for x in e])
    xs = release(); P = fit_mixture(xs); print("멈춘 자리 평균", round(avg(xs), 1), "섞임(비중, 가운데, 표준편차)", [tuple(round(a, 2) for a in p) for p in P])
    print("평균 ±1cm 안에 멈춘 횟수", sum(abs(x - avg(xs)) < 1 for x in xs), "/", len(xs))
    for t in (0.1, 0.5, 1, 2): print("온도", t, "비중 0.8, 0.2 ->", [float(f"{a:.3g}") for a in tempered([0.8, 0.2], t)])
    d = Dream(cup.collect(EPISODES, 0)); print("마지막 칸(95~100cm)의 (떨어진 비율, 줄어든 속도, 본 횟수)", {k[1] * 2: tuple(round(a, 2) for a in r) for k, r in sorted(d.seen.items()) if k[0] == 19})
    print("컵 2만 개로 다시 재면 58cm 앞에 멈춘 비율", round(avg([x < 58 for x in release(20000, seed=1)]), 2))
    print("열 번 보고 한 번도 안 떨어진 칸의 비중", round(0.5 / 11, 3), "그런 칸만 40걸음 지날 때 꿈에서 떨어질 확률", round(1 - (1 - 0.5 / 11) ** 40, 2))
    J = runs(); print("온도 0.1에서 꿈 점수 평균이 100을 넘은 훈련", sum(J[f"0.1|{s}"]["dream"] > 100 for s in range(SEEDS)), "/", SEEDS, "진짜에서 절반 넘게 떨어진 훈련", sum(J[f"0.1|{s}"]["fall"] > 0.5 for s in range(SEEDS)))
    print("꿈의 온도별 점수(시드 20개 평균 ± 표준편차)")
    for t, r in summary(runs()).items(): print(t.rjust(11), *(f"{k} {a:.2f}±{b:.2f}" for k, (a, b) in r.items()))
