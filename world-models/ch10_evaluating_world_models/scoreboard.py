"""10장. 같은 월드 모델 다섯 개를 화면 오차, 물리 위반, 행동 반응, 계획 성공으로 재고, 떨어질 장면을 찾게 하면 순위가 달라질까? 표준 라이브러리만 쓴다."""
import json, math, random, sys
from pathlib import Path
import cup
HERE = Path(__file__).parent; CELLS, WIDTH, AHEAD = 21, 5.0, 10
dot = getattr(math, "sumprod", None) or (lambda a, b: sum(x * y for x, y in zip(a, b))); avg = lambda v: sum(v) / len(v)
NAMES = {"copy": "복사 모델", "blind": "행동 없는 모델", "line": "직선 식 모델", "dark": "어두운 모델", "nofall": "낙하를 못 본 모델"}


def fit(X, Y):
    """최소제곱(정규방정식)"""
    A = [list(c) for c in zip(*(list(x) + [1.0] for x in X))]; B = [list(c) for c in zip(*Y)]; n = len(A)
    M = [[dot(a, b) + (1e-6 * len(X) if i == j else 0) for j, b in enumerate(A)] + [dot(a, y) for y in B] for i, a in enumerate(A)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i])); M[i], M[p] = M[p], M[i]; d = M[i][i]; M[i] = [v / d for v in M[i]]
        for r in range(n):
            if r != i: c = M[r][i]; M[r] = [u - c * v for u, v in zip(M[r], M[i])]
    return [list(c) for c in zip(*(m[n:] for m in M))]


def models(seed=0, episodes=300):
    """모델은 모두 (위치, 속도, 행동) -> (다음 위치, 다음 속도, 떨어졌는지)"""
    E = [e for ep in cup.collect(episodes, seed) for e in ep]; out = lambda R: [(e[3], e[4]) for e in R]
    zone = lambda x: (x >= 50) + (x >= 70)                                                  # 마른 곳, 젖은 곳, 마른 곳
    one = fit([e[:3] for e in E], out(E)); noact = fit([e[:2] for e in E], out(E))
    by = [fit([e[:3] for e in E if zone(e[0]) == z], out([e for e in E if zone(e[0]) == z])) for z in range(3)]
    safe = [e for e in E if not e[6]]; top = max(e[3] for e in safe)                        # 떨어진 걸음을 뺀 기록에서 가장 오른쪽
    by2 = [fit([e[:3] for e in safe if zone(e[0]) == z], out([e for e in safe if zone(e[0]) == z])) for z in range(3)]
    def lin(W, x, v, a): return W[0][0] * x + W[0][1] * v + W[0][2] * a + W[0][3], W[1][0] * x + W[1][1] * v + W[1][2] * a + W[1][3]
    def line(x, v, a): x2, v2 = lin(one, x, v, a); return x2, v2, x2 > cup.EDGE
    def dark(x, v, a): x2, v2 = lin(by[zone(x)], x, v, a); return x2, v2, x2 > cup.EDGE
    def nofall(x, v, a): x2, v2 = lin(by2[zone(x)], x, v, a); return (top, 0.0, False) if x2 > top else (x2, v2, False)   # 본 적 없는 자리로는 못 간다
    def blind(x, v, a): x2 = noact[0][0] * x + noact[0][1] * v + noact[0][2]; return x2, noact[1][0] * x + noact[1][1] * v + noact[1][2], x2 > cup.EDGE
    return {"copy": lambda x, v, a: (x, v, False), "blind": blind, "line": line, "dark": dark, "nofall": nofall}


def screen(x, light=1.0):
    """컵은 이웃한 두 칸에 나뉘어 비친다. 떨어지면(None) 빈 화면"""
    p = [0.0] * CELLS
    if x is None: return p
    i = max(0, min(CELLS - 2, int(x // WIDTH))); f = max(0.0, min(1.0, x / WIDTH - i)); p[i], p[i + 1] = light * (1 - f), light * f; return p


def predict(m, x, v, acts):
    """[(위치 또는 None, 속도)]"""
    out = []; fell = False
    for a in acts:
        if not fell: x, v, fell = m(x, v, a)
        out.append((None if fell else x, v))
    return out


def windows(n=2000, seed=100):
    """새 기록에서 뽑은 (처음 위치, 속도, 행동 10개, 진짜 위치 10개)"""
    rng = random.Random(seed); W = []
    while len(W) < n:
        ep = cup.rollout(cup.random_policy(rng), seed=rng.randrange(10 ** 9), start=rng.uniform(0, 90)); t = rng.randrange(max(1, len(ep) - 3)); cut = ep[t:t + AHEAD]
        if len(cut) < AHEAD and not cut[-1][6]: continue
        real = [None if e[6] else e[3] for e in cut]; acts = [e[2] for e in cut]; k = AHEAD - len(cut)
        W.append((cut[0][0], cut[0][1], acts + [0] * k, real + [None] * k))
    return W


def screen_error(m, W, light=1.0):
    """걸음별 화면 RMSE의 평균. 작을수록 좋다."""
    E = [[] for _ in range(AHEAD)]
    for x, v, acts, real in W:
        for t, (p, _) in enumerate(predict(m, x, v, acts)): E[t].append(math.sqrt(avg([(a - b) ** 2 for a, b in zip(screen(p, light), screen(real[t]))])))
    return [avg(e) for e in E]


def violations(m, W):
    """규칙을 어긴 걸음의 비율. (1) 밀지도 당기지도 않았는데 0.1cm/걸음 넘게 빨라짐 (2) 한 걸음에 8cm 넘게 움직임 (3) 탁자 왼쪽 벽을 뚫음"""
    bad = n = 0
    for x, v, acts, _ in W:
        for a in acts:
            x2, v2, fell = m(x, v, a); n += 1; bad += (a == 0 and abs(v2) > abs(v) + 0.1) or abs(x2 - x) > cup.VMAX + 1e-9 or x2 < cup.LEFT - 1e-9
            if fell: break
            x, v = x2, v2
    return bad / n


def response(m):
    """같은 자리(20~40cm, 멈춤)에서 다섯 번 밀 때와 당길 때의 위치 차이. 모델의 차이 / 진짜 차이. 1이 가장 좋다."""
    r = []
    for x in range(20, 41, 2):
        end = lambda f: [predict(f, float(x), 0.0, [a] * 5)[-1][0] for a in (1, -1)]; p, q = end(m); s, t = end(cup.step); r.append((p - q) / (s - t))
    return avg(r)


def falls(m, W):
    """10걸음 안에 진짜로 떨어진 장면 가운데 모델도 떨어진다고 한 비율, 모델이 떨어진다고 한 장면 가운데 안 떨어진 비율"""
    R = [(predict(m, x, v, a)[-1][0] is None, real[-1] is None) for x, v, a, real in W]; said = sum(p for p, _ in R)
    return sum(p and q for p, q in R) / sum(q for _, q in R), sum(p and not q for p, q in R) / said if said else 0.0


PLANS = [[a] * k + [b] * (12 - k) for a in (-1, 0, 1) for b in (-1, 0, 1) for k in range(1, 12) if a != b] + [[a] * 12 for a in (-1, 0, 1)]


def plan(m, x, v):
    """행동 12개짜리 후보 69개를 모델로 굴려 보고 가장 나은 것의 첫 행동을 고른다."""
    best = None
    for p in PLANS:
        s, y, u = 0.0, x, v
        for a in p:
            y, u, fell = m(y, u, a)
            if fell: s -= 1000; break
            s -= abs(y - 92)
        s -= 5 * abs(u)
        if best is None or s > best[0]: best = (s, p[0])
    return best[1]


def trial(m, seed):
    """진짜 환경 40걸음, 매 걸음 다시 계획. 마지막에 88~96cm에 거의 멈춰 있으면 success"""
    rng = random.Random(seed); ep = cup.rollout(lambda x, v, t: plan(m, x, v), seed=seed, start=rng.uniform(5, 45)); x, v, fell = ep[-1][3], ep[-1][4], ep[-1][6]
    return "fell" if fell else "success" if cup.reward(x, v, fell) == 1.0 else "miss"


def trials(name, seed, runs=40):
    """seed로 만든 기록에서 배운 모델 하나로 runs번. 시작 자리는 모델끼리 같다."""
    m = models(seed)[name] if name != "real" else (lambda x, v, a: cup.step(x, v, a)); return [trial(m, 1000 * seed + i) for i in range(runs)]


def ending(name, seed, noise=0.2, runs=40):
    """계획이 어떻게 끝났는지: [(성공, 목표 구간 안인지, 아직 움직이는지, 26걸음째부터 밀거나 당긴 비율)]. trials와 같은 시작 자리와 잡음을 쓴다."""
    m = models(seed)[name] if name != "real" else (lambda x, v, a: cup.step(x, v, a)); out = []
    for i in range(1000 * seed, 1000 * seed + runs):
        ep = cup.rollout(lambda x, v, t: plan(m, x, v), seed=i, start=random.Random(i).uniform(5, 45), noise=noise); x, v = ep[-1][3], ep[-1][4]
        out.append((ep[-1][5] == 1.0, cup.GOAL[0] <= x <= cup.GOAL[1], abs(v) >= 0.5, avg([e[2] != 0 for e in ep[25:]])))
    return out


def blank(W):
    """아무것도 그리지 않은 빈 화면의 걸음별 오차"""
    return [avg([math.sqrt(avg([c * c for c in screen(w[3][t])])) for w in W]) for t in range(AHEAD)]


def dark_split(W, seed=0):
    """어두운 모델의 열 걸음째 오차: (컵이 이미 떨어진 장면의 비율, 그 장면의 오차, 아직 탁자에 있는 장면의 오차)"""
    m = models(seed)["dark"]; A, F = [], []
    for x, v, acts, real in W: (F if real[-1] is None else A).append(math.sqrt(avg([(a - b) ** 2 for a, b in zip(screen(predict(m, x, v, acts)[-1][0], 0.4), screen(real[-1]))])))
    return len(F) / len(W), avg(F), avg(A)


def interval(k, n, z=1.96):
    """윌슨 95% 신뢰구간"""
    p = k / n; c = (p + z * z / 2 / n) / (1 + z * z / n); h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n); return c - h, c + h


SEEDS = 5


def cheap(seed, W=None):
    """계획을 뺀 네 지표"""
    W = W or windows(); M = models(seed); return {k: dict(screen=screen_error(m, W, 0.4 if k == "dark" else 1.0), bad=violations(m, W), resp=response(m), falls=falls(m, W)) for k, m in M.items()}


def table(d):
    """학습 기록 5벌의 평균: {모델: (화면 오차, 위반율, 행동 반응, 계획 성공률, 낙하 찾은 비율, 잘못 알린 비율)}"""
    out = {}
    for k in NAMES:
        c = [x[k] for x in d["cheap"]]; p = [r for t in d["plan"][k] for r in t]
        out[k] = (avg([avg(x["screen"]) for x in c]), avg([x["bad"] for x in c]), avg([x["resp"] for x in c]), p.count("success") / len(p), avg([x["falls"][0] for x in c]), avg([x["falls"][1] for x in c]))
    return out


if __name__ == "__main__":
    f = HERE / "results.json"
    if "--run" in sys.argv:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor() as ex:
            J = {(k, c): ex.submit(trials, k, c) for k in (*NAMES, "real") for c in range(SEEDS)}; C = [ex.submit(cheap, c) for c in range(SEEDS)]
            Z = {(k, z, c): ex.submit(ending, k, c, z) for k in ("line", "dark", "nofall", "real") for z in (0.2, 0) for c in range(SEEDS)}
            f.write_text(json.dumps({"cheap": [c.result() for c in C], "plan": {k: [J[k, c].result() for c in range(SEEDS)] for k in (*NAMES, "real")}, "ending": {f"{k}|{z}": [r for c in range(SEEDS) for r in Z[k, z, c].result()] for k in ("line", "dark", "nofall", "real") for z in (0.2, 0)}}))
    d = json.loads(f.read_text()); T = table(d); W = windows(); print("시험 장면", len(W), "그 가운데 떨어진 장면", sum(w[3][-1] is None for w in W), "| 진짜 규칙의 위반율", violations(lambda x, v, a: cup.step(x, v, a), W))
    print("모델 | 화면 오차 | 위반율 | 행동 반응 | 계획 성공(200번, 95% 구간) | 낙하 찾은 비율 | 잘못 알린 비율")
    for k, (a, b, c, p, q, r) in T.items(): lo, hi = interval(p * 200, 200); print(f"  {NAMES[k]} | {a:.3f} | {100 * b:.1f}% | {c:.2f} | {100 * p:.1f}% ({100 * lo:.0f}~{100 * hi:.0f}) | {100 * q:.0f}% | {100 * r:.0f}%")
    p = [r for t in d["plan"]["real"] for r in t]; print("  진짜 규칙으로 계획", 100 * p.count("success") / len(p), "%")
    print("시드별 화면 오차(최소~최대)와 낙하 찾은 비율(최소~최대)")
    for k in NAMES: e = [avg(x[k]["screen"]) for x in d["cheap"]]; q = [x[k]["falls"][0] for x in d["cheap"]]; print(f"  {NAMES[k]} {min(e):.3f}~{max(e):.3f} | {100 * min(q):.0f}~{100 * max(q):.0f}%")
    print("걸음별 화면 오차(1~10걸음)")
    for k in NAMES: print("  ", NAMES[k], *(f"{avg([x[k]['screen'][t] for x in d['cheap']]):.3f}" for t in range(AHEAD)))
    print("계획이 끝난 모습(200번): 잡음 | 성공 | 목표 구간 안 | 구간 안인데 움직이는 중 | 26걸음째부터 밀거나 당긴 비율")
    for k, e in d["ending"].items(): n, z = k.split("|"); print(f"   {NAMES.get(n, '진짜 규칙')} | {z} | {sum(r[0] for r in e)} | {sum(r[1] for r in e)} | {sum(r[1] and r[2] for r in e)} | {100 * avg([r[3] for r in e]):.1f}%")
    b = blank(W); print("빈 화면의 오차", round(avg(b), 3), "| 열 걸음째", round(b[-1], 3), "| 늘 떨어진다고 답하면 틀리는 비율", round(1 - sum(w[3][-1] is None for w in W) / len(W), 3))
    print("어두운 모델의 열 걸음째: 떨어진 장면 비율 {:.2f}, 그 장면의 오차 {:.3f}, 탁자에 있는 장면의 오차 {:.3f}".format(*dark_split(W)))
