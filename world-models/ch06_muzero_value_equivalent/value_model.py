"""6장. 화면을 되살리는 모델과 보상과 가치만 맞히는 모델. MuZero의 생각 하나를 컵으로 줄인 작은 모형이다. 표준 라이브러리만 쓴다.
행동 한 번 = 컵을 2, 3, 4걸음 밀고(살짝, 보통, 세게) 멈출 때까지 기다리기. 88~96cm에 멈추면 1점을 받고 끝, 떨어지면 0점으로 끝.
화면 41칸 = 탁자 자리 21칸(5cm 간격) + 컵과 상관없는 나뭇결 20칸. 나뭇결은 탁자마다 다르고 한 판 동안 그대로다."""
import json, math, random, sys
from pathlib import Path
import cup
HERE = Path(__file__).parent
CUP, WOOD, D, PUSHES, GOAL, GRAIN = 21, 20, 41, (2, 3, 4), (88.0, 96.0), 0.3
KS, SEEDS, GAMES, TRAIN = (2, 3, 4, 6, 8, 12, 16, 20, 24, 28, 32), 10, 200, 3000
avg = lambda v: sum(v) / len(v)
sd = lambda v: math.sqrt(sum((x - avg(v)) ** 2 for x in v) / len(v))
dot = getattr(math, "sumprod", None) or (lambda a, b: sum(x * y for x, y in zip(a, b)))
T = lambda M: [list(c) for c in zip(*M)]
app = lambda M, v: [dot(r, v) for r in M]
code = lambda W, o: [1.0] + app(W, o) if any(o) else [0.0] * (len(W) + 1)   # 줄인 숫자 k개와 상수 1. 판이 끝난 화면은 모두 0


def push(x, n, rng):
    """n걸음 밀고 멈출 때까지 기다린다. 다음 자리와 떨어졌는지"""
    v = 0.0
    for t in range(100):
        x, v, fell = cup.step(x, v, 1 if t < n else 0, rng)
        if fell: return x, True
        if t >= n and v == 0: return x, False


def wood(rng, size=GRAIN): return [rng.gauss(0, size) for _ in range(WOOD)]
def screen(x, w):
    p = [0.0] * CUP; i = min(CUP - 2, int(x // 5)); f = x / 5 - i; p[i], p[i + 1] = 1 - f, f; return p + w


def records(n, seed, size=GRAIN):
    """무작위로 민 n판. [(나뭇결, [자리들], [행동들], 마지막에 떨어졌는지)]"""
    rng = random.Random(seed); out = []
    for _ in range(n):
        w, xs, acts, fell = wood(rng, size), [rng.uniform(0, 88)], [], False
        while not fell and not GOAL[0] <= xs[-1] <= GOAL[1]:
            a = rng.randrange(3); x, fell = push(xs[-1], PUSHES[a], rng); acts.append(a)
            if not fell: xs.append(x)
        out.append((w, xs, acts, fell))
    return out


def rows(rec, goal=GOAL):
    """한 번 밀 때마다 한 줄: (화면, 행동, 보상, 다음 화면(끝나면 0), 이 뒤로 받은 점수, 다음 줄 번호)"""
    out = []
    for w, xs, acts, fell in rec:
        hit = next((i for i, x in enumerate(xs) if goal[0] <= x <= goal[1]), None); n = len(acts) if hit is None else hit; g = 0.0 if hit is None else 1.0
        for i in range(n):
            end = i == n - 1; out.append((screen(xs[i], w), acts[i], g if end else 0.0, [0.0] * D if end else screen(xs[i + 1], w), g, None if end else len(out) + 1))
    return out


def solve(A, B):
    n = len(A); M = [list(a) + list(b) for a, b in zip(A, B)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i])); M[i], M[p] = M[p], M[i]; d = M[i][i]; M[i] = [v / d for v in M[i]]
        for r in range(n):
            if r != i and M[r][i]: c = M[r][i]; M[r] = [u - c * v for u, v in zip(M[r], M[i])]
    return [m[n:] for m in M]


def fit(X, Y, ridge=1e-3):
    """X에서 Y로 가는 직선 식(최소제곱). 돌려주는 행렬은 [출력][입력]"""
    cx, cy, n = T(X), T(Y), len(X)
    return T(solve([[dot(a, b) + (ridge * n if i == j else 0) for j, b in enumerate(cx)] for i, a in enumerate(cx)], [[dot(a, b) for b in cy] for a in cx]))


def top(S, k):
    """대칭 행렬 S에서 가장 큰 방향 k개(직교 반복)"""
    n = len(S); rng = random.Random(0); V = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(k)]
    for _ in range(150):
        V = [app(S, v) for v in V]; Q = []
        for v in V:
            for q in Q: c = dot(q, v); v = [a - c * b for a, b in zip(v, q)]
            s = math.sqrt(dot(v, v)) or 1.0; Q.append([a / s for a in v])
        V = Q
    return V


def cov(X):
    M = T(X); c = [[a - m for a in v] for v, m in zip(M, map(avg, M))]; return [[dot(a, b) / len(X) for b in c] for a in c]


def restore_code(R, k):
    """화면 41칸을 가장 잘 되살리는 숫자 k개"""
    return top(cov([r[0] for r in R]), k)


def value_code(R, k):
    """지금부터 두 번 민 뒤까지의 보상과 가치를 가장 잘 맞히는 숫자 k개. 화면을 되살리는 항은 없다."""
    B = fit([r[0] for r in R], [[r[4]] for r in R])
    for a in range(3):
        A = [r for r in R if r[1] == a]; B += fit([r[0] for r in A], [[r[2], R[r[5]][4] if r[5] else 0.0] for r in A])
        for b in range(3):
            Q = [(r, R[r[5]] if r[5] else None) for r in A]; Q = [(r, q) for r, q in Q if q is None or q[1] == b]
            B += fit([r[0] for r, _ in Q], [[q[2] if q else 0.0, R[q[5]][4] if q and q[5] else 0.0] for _, q in Q])
    U = top(cov([app(B, r[0]) for r in R]), k); return [[dot(u, col) for col in T(B)] for u in U]


class Latent:
    """상수 1과 숫자 k개(s = W × 화면)만 보고 배운 모델: 행동마다 다음 s와 보상, 그리고 가치"""
    def __init__(m, W, R):
        m.W = W; S = [code(W, r[0]) for r in R]; m.A, m.r = [], []
        for a in range(3):
            I = [i for i, r in enumerate(R) if r[1] == a]; m.A.append(fit([S[i] for i in I], [code(W, R[i][3]) for i in I], 1e-6)); m.r.append(fit([S[i] for i in I], [[R[i][2]] for i in I], 1e-6)[0])
        m.v = fit(S, [[r[4]] for r in R], 1e-6)[0]

    def heads(m, R):
        """W와 다음 s의 식은 그대로 두고 보상과 가치만 다시 맞춘다(목표를 바꿀 때)"""
        S = [code(m.W, r[0]) for r in R]; m.r = [fit([s for s, r in zip(S, R) if r[1] == a], [[r[2]] for r in R if r[1] == a], 1e-6)[0] for a in range(3)]; m.v = fit(S, [[r[4]] for r in R], 1e-6)[0]; return m

    def look(m, s, depth):
        """depth번 앞까지 모두 펼친 가장 큰 값과 첫 행동"""
        best = (-9.0, 0)
        for a in range(3):
            n = app(m.A[a], s); q = dot(m.r[a], s) + (dot(m.v, n) if depth == 1 else m.look(n, depth - 1)[0]); best = max(best, (q, -a))
        return best

    def act(m, o, x, depth=2): return -m.look(code(m.W, o), depth)[1]


def play(choose, seed, n=GAMES, goal=GOAL, size=GRAIN):
    """처음 보는 탁자에서 10~40cm에 놓인 컵으로 n판. 목표에 세운 비율"""
    rng = random.Random(seed); win = 0
    for _ in range(n):
        x, w = rng.uniform(10, 40) if goal == GOAL else rng.uniform(0, 20), wood(rng, size)
        for _ in range(20):
            x, fell = push(x, PUSHES[choose(screen(x, w), x)], rng)
            if fell: break
            if goal[0] <= x <= goal[1]: win += 1; break
    return win / n


NEW = (40.0, 48.0)   # 바뀐 목표


def lost(R, W, part):
    """숫자 k개와 상수로 화면을 직선 식으로 되살렸을 때 못 되살린 몫(칸별 분산에 대한 비율). 0이면 다 남았고 1이면 하나도 안 남았다."""
    S = [code(W, r[0]) for r in R]; B = fit(S, [r[0] for r in R], 1e-9); e = t = 0.0; mu = [avg(c) for c in T([r[0] for r in R])]
    for s, r in zip(S[:1500], R):
        for i in part: e += (r[0][i] - dot(B[i], s)) ** 2; t += (r[0][i] - mu[i]) ** 2
    return e / t


def one(seed):
    """시드 하나: 숫자 개수별 성공률, 나뭇결 세기별 성공률, 목표를 바꿨을 때의 성공률"""
    rec = records(TRAIN, seed); R = rows(rec); G = restore_code(R, max(KS)); V = value_code(R, max(KS)); t = seed + 5000; out = {"rows": len(R)}
    out["k"] = {k: [play(Latent(W[:k], R).act, t) for W in (G, V)] for k in KS}
    out["left"] = {n: [lost(R, W, range(CUP)), lost(R, W, range(CUP, D))] for n, W in (("restore4", G[:4]), ("restore24", G[:24]), ("value4", V[:4]))}
    rng = random.Random(seed + 9); out["random"] = play(lambda o, x: rng.randrange(3), t)
    out["grain"] = {}
    for g in (0.0, 0.1):
        Q = rows(records(TRAIN, seed, g)); out["grain"][g] = [play(Latent(W, Q).act, t, size=g) for W in (restore_code(Q, 4), value_code(Q, 4))]
    N = rows(rec, NEW); f = lambda m: play(m.act, t, goal=NEW)
    out["new"] = dict(restore=f(Latent(G[:24], R).heads(N)), value=f(Latent(V[:4], R).heads(N)), relearn=f(Latent(value_code(N, 4), N)), random=play(lambda o, x: rng.randrange(3), t, goal=NEW))
    return out


def misses(k=6, seeds=SEEDS):
    """보상과 가치 모델이 실패한 판 수와, 그 가운데 물기 바로 앞(47~51cm)에서 세게 민 컵이 목표를 지나친 판 수"""
    total = edge = 0
    for s in range(seeds):
        R = rows(records(TRAIN, s)); m, rng = Latent(value_code(R, max(KS))[:k], R), random.Random(s + 5000)
        for _ in range(GAMES):
            x, w, hard = rng.uniform(10, 40), wood(rng), False
            for _ in range(20):
                a = m.act(screen(x, w), x); hard |= a == 2 and 47 <= x <= 51; x, fell = push(x, PUSHES[a], rng)
                if fell or GOAL[0] <= x <= GOAL[1]: break
            if fell: total += 1; edge += hard
    return total, edge


def reaches(n=2000):
    """마른 곳에서 살짝, 보통, 세게 밀었을 때 가는 평균 거리(cm)"""
    rng = random.Random(0); return [avg([push(10.0, p, rng)[0] - 10 for _ in range(n)]) for p in PUSHES]


# ---- 나무 탐색을 손으로: MuZero의 규칙을 줄인 것 ----
MOVES = ("살짝", "보통", "세게")
# 가지: (정책 P, 그 가지로 갈 때의 보상, 도착한 곳의 가치). 정책이 None이면 더 펼치지 않는다. 모두 손으로 정한 숫자다.
TREE = {(): ((0.4, 0.35, 0.25), 0, 0.0), (0,): (None, 0, 0.1), (1,): ((0.6, 0.2, 0.2), 0, 0.7), (1, 0): (None, 1, 0.0)}


def search(sims=4, c=1.0):
    """점수 = 평균 값 Q + c × 정책 P × √(부모에서 고른 횟수) ÷ (1 + 그 가지를 고른 횟수). 첫 탐색에서는 √ 안을 1로 둔다.
    점수가 큰 가지를 따라 내려가 처음 가 본 곳에서 멈추고, 보상과 가치를 더한 값을 지나온 가지에 평균으로 올린다."""
    N, Q, log = {}, {}, []
    for _ in range(sims):
        p, note = (), []
        while TREE[p][0]:
            tot = max(1, sum(N.get(p + (a,), 0) for a in range(3)))
            U = [Q.get(p + (a,), 0.0) + c * P * math.sqrt(tot) / (1 + N.get(p + (a,), 0)) for a, P in enumerate(TREE[p][0])]
            a = max(range(3), key=lambda i: (U[i], -i)); note.append([round(u, 2) for u in U]); p += (a,)
            if p not in N: break
        g = TREE[p][2]
        for i in range(len(p), 0, -1):
            q = p[:i]; g += TREE[q][1]; N[q] = N.get(q, 0) + 1; Q[q] = Q.get(q, 0.0) + (g - Q.get(q, 0.0)) / N[q]
        log.append((p, note, round(g, 2)))
    return N, Q, log


def reward_cloud(W, R, a=1, seed=1, n=250):
    """자리와 나뭇결이 무작위인 화면 n장에서 '보통으로 밀면 받을 보상'을 모델이 뭐라고 하는지 [(자리, 예측)]"""
    m, rng = Latent(W, R), random.Random(seed); X = [rng.uniform(0, 88) for _ in range(n)]
    return [(x, dot(m.r[a], code(m.W, screen(x, wood(rng))))) for x in X]


def true_reward(a=1, seed=2, n=200):
    """보통으로 한 번 밀었을 때 목표에 설 확률을 자리마다 직접 밀어 잰 값"""
    rng = random.Random(seed); f = lambda x: (lambda q: not q[1] and GOAL[0] <= q[0] <= GOAL[1])(push(x, PUSHES[a], rng)); return [(x, avg([f(x) for _ in range(n)])) for x in range(0, 89)]


def runs(): return json.loads((HERE / "results.json").read_text())
def stat(J, f): v = [100 * f(r) for r in J]; return avg(v), sd(v)


if __name__ == "__main__":
    if "--run" in sys.argv:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor() as ex: (HERE / "results.json").write_text(json.dumps(list(ex.map(one, range(SEEDS)))))
        print("숫자 6개짜리 보상과 가치 모델이 실패한 판, 그중 47~51cm에서 세게 민 판", misses())
    J = runs(); p = lambda f: "{:.1f}({:.1f})".format(*stat(J, f))
    print("목표에 세운 비율(%), 시드", SEEDS, "개 ×", GAMES, "판. 평균(시드 표준편차). 연습 기록 줄 수 평균", round(avg([r["rows"] for r in J])))
    print("마른 곳에서 가는 거리(cm)", [round(q, 1) for q in reaches()], "연습 기록 한 판의 평균 밀기", round(avg([r["rows"] for r in J]) / TRAIN, 1))
    print("무작위로 밀기", p(lambda r: r["random"]))
    for k in KS: print(f"숫자 {k:2d}개  화면 되살리기", p(lambda r: r["k"][str(k)][0]), " 보상과 가치", p(lambda r: r["k"][str(k)][1]))
    for k in ("restore4", "restore24", "value4"): print(f"{k}에서 화면을 되살릴 때 잃은 몫(%): 컵", p(lambda r: r["left"][k][0]), "나뭇결", p(lambda r: r["left"][k][1]))
    for g in ("0.0", "0.1"): print(f"나뭇결 세기 {g}, 숫자 4개  되살리기", p(lambda r: r["grain"][g][0]), " 보상과 가치", p(lambda r: r["grain"][g][1]))
    print("목표를 40~48cm로 바꾸면", {k: p(lambda r: r["new"][k]) for k in ("restore", "value", "relearn", "random")})
    R = rows(records(TRAIN, 0)); tv = dict(true_reward())
    for n, W in (("되살리기", restore_code(R, 4)), ("보상과 가치", value_code(R, 4))): print(f"숫자 4개({n})가 말하는 보상의 오차(RMSE)", round(math.sqrt(avg([(y - tv[round(x)]) ** 2 for x, y in reward_cloud(W, R)])), 2))
    N, Q, log = search()
    for i, (a, u, g) in enumerate(log): print(f"탐색 {i + 1}: 점수 {u} -> 가지 {a} 값 {g}")
    print("방문", {k: v for k, v in N.items() if len(k) == 1}, "평균 값", {k: round(v, 2) for k, v in Q.items() if len(k) == 1})
