"""3장. 표로 배우는 Q-learning에 상상 연습(Dyna)을 더한다. 표준 라이브러리만 쓴다."""
import json, random, sys
from bisect import bisect_right
from pathlib import Path
import cup
HERE = Path(__file__).parent; GAMMA, ALPHA, EPS = 0.95, 0.2, 0.1
XS = [10, 20, 30, 40, 50, 60, 70, 76, 80, 84, 88, 90, 92, 94, 96, 98]              # 위치를 나누는 금
VS = [-3.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5]                           # 속도를 나누는 금
NS = (len(XS) + 1) * (len(VS) + 1)
cell = lambda x, v: bisect_right(XS, x) * (len(VS) + 1) + bisect_right(VS, v)


class Model:
    """배우는 모델: 다음 속도 = 속도 + 2 x 행동 - 마찰. 마찰만 모르고 나머지 규칙(미는 힘, 벽, 떨어지는 자리, 보상)은 안다.
    칸별: 10cm마다 마찰을 진짜 기록에서 배운다. 하나: 탁자 전체에 마찰 하나를 배운다(젖은 곳을 모른다).
    고정: 다른 곳에서 가져온 마찰을 그대로 쓰고 고치지 않는다. 담요는 1.8, 나머지는 이름에 적힌 값."""
    FIXED = {"담요": 1.8, "마찰1.5": 1.5, "마찰0.1": 0.1}
    def __init__(s, kind="칸별"): s.kind, s.n, s.f = kind, [0] * 11, [Model.FIXED.get(kind, 0.0)] * 11
    def at(s, x): return min(10, int(x // 10)) if s.kind == "칸별" else 0
    def learn(s, x, v, a, v2):
        w = v + cup.PUSH * a
        if s.kind not in s.FIXED and w and v2 and abs(v2) < cup.VMAX: i = s.at(x); s.n[i] += 1; s.f[i] += (abs(w) - abs(v2) - s.f[i]) / s.n[i]
    def step(s, x, v, a, rng):
        w = v + cup.PUSH * a; f = s.f[s.at(x)]; w = max(0.0, w - f) if w > 0 else min(0.0, w + f)
        w = max(-cup.VMAX, min(cup.VMAX, w)); x += w + rng.gauss(0, 0.2)
        if x < 0: x, w = 0.0, 0.0
        return x, w, x > cup.EDGE


def hand(imagined):
    """손계산: A에서 밀어 B로(보상 0), B에서 멈춰 끝(보상 1). 진짜로 한 번 겪고 상상으로 imagined번 되풀이한 뒤의 (A, B) 값"""
    A = B = 0.0
    for _ in range(1 + imagined): A += ALPHA * (0 + GAMMA * B - A); B += ALPHA * (1 - B)
    return A, B


def greedy(q, rng):
    m = max(q); return rng.choice([i for i in (0, 1, 2) if q[i] == m]) if q.count(m) > 1 else q.index(m)


def update(Q, x, v, i, x2, v2, r, fell):
    """강화학습 갱신 한 번. 진짜 기록과 상상한 기록에 똑같이 쓴다."""
    q = Q[cell(x, v)]; q[i] += ALPHA * (r + (0 if fell else GAMMA * max(Q[cell(x2, v2)])) - q[i])


def evaluate(Q, seed, n=20):
    """일부러 아무 행동이나 하는 일 없이 n판을 해 보고 성공한 비율. 연습과 다른 난수를 쓴다."""
    rng = random.Random(seed); ok = 0
    for s in range(n):
        ep = cup.rollout(lambda x, v, t: greedy(Q[cell(x, v)], rng) - 1, seed=10 ** 6 + s); e = ep[-1]
        ok += (not e[6]) and cup.GOAL[0] <= e[3] <= cup.GOAL[1] and abs(e[4]) < 0.5
    return ok / n


def train(seed, episodes, k=0, h=1, kind="칸별", every=20, start=10.0, eps=EPS):
    """진짜 한 걸음마다 상상 k걸음(길이 h짜리 k/h줄). 돌려주는 값: [(판, 진짜 걸음, 깨진 컵, 시험 성공률)]"""
    rng = random.Random(seed); Q = [[0.0] * 3 for _ in range(NS)]; M = Model(kind); seen = []; steps = broken = 0; out = []; debt = 0
    for ep in range(1, episodes + 1):
        x, v = start, 0.0
        for t in range(cup.STEPS):
            i = rng.randrange(3) if rng.random() < eps else greedy(Q[cell(x, v)], rng)
            x2, v2, fell = cup.step(x, v, i - 1, rng); steps += 1; r = cup.reward(x2, v2, fell)
            update(Q, x, v, i, x2, v2, r, fell); M.learn(x, v, i - 1, v2); seen.append((x, v)); debt += k
            while debt >= h:
                debt -= h; a, b = rng.choice(seen)
                for _ in range(h):
                    j = rng.randrange(3) if rng.random() < 0.3 else greedy(Q[cell(a, b)], rng)
                    a2, b2, f2 = M.step(a, b, j - 1, rng); update(Q, a, b, j, a2, b2, cup.reward(a2, b2, f2), f2)
                    if f2: break
                    a, b = a2, b2
            if fell: broken += 1; break
            x, v = x2, v2
        if ep % every == 0 or ep == episodes: out.append((ep, steps, broken, evaluate(Q, seed)))
    return out


SEEDS = 20
RUNS = {**{f"칸별|{k}|1": dict(k=k, episodes=2500 if k == 0 else 1000) for k in (0, 5, 20, 50)},
        **{f"담요|{k}|1": dict(k=k, episodes=2500, kind="담요") for k in (5, 20, 50)}, "하나|20|1": dict(k=20, episodes=1000, kind="하나"),
        **{f"{m}|20|{h}": dict(k=20, h=h, episodes=2500 if m == "담요" else 1000, kind=m) for m in ("칸별", "담요") for h in (5, 20)},
        **{f"{m}|20|1": dict(k=20, episodes=2500, kind=m) for m in ("마찰1.5", "마찰0.1")}, "탐색30%|0|1": dict(k=0, episodes=2500, eps=0.3)}


def reached(c, goal=0.9):
    """시험 성공률이 두 번 이어서 goal 이상이 된 첫 때의 (판, 진짜 걸음, 깨진 컵). 없으면 None"""
    return next((c[i][:3] for i in range(1, len(c)) if c[i][3] >= goal and c[i - 1][3] >= goal), None)


def after(cs, goal=0.9):
    """90%에 이른 뒤에 본 시험 가운데 다시 goal 밑으로 내려간 비율의 시드 평균"""
    s = 0
    for c in cs:
        q = [p[3] for p in c if p[0] > reached(c)[0]]; s += sum(x < goal for x in q) / len(q)
    return s / len(cs)


def median(v): v = sorted(v); n = len(v); return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def run(names=RUNS):
    """names에 든 설정만 돌려 results.json에 넣는다"""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor() as ex:
        J = {n: [ex.submit(train, s, **kw) for s in range(SEEDS)] for n, kw in RUNS.items() if n in names}
        d = {} if set(names) == set(RUNS) else json.loads((HERE / "results.json").read_text())
        d.update({n: [[[e, a, b, round(q, 2)] for e, a, b, q in x.result()] for x in j] for n, j in J.items()})
    (HERE / "results.json").write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":")))


def last(cs, n=10):
    """마지막 n번 시험(200판)의 성공률 평균: (시드 평균, 시드별 값)"""
    v = [sum(p[3] for p in c[-n:]) / n for c in cs]; return sum(v) / len(v), v


if __name__ == "__main__":
    if "--run" in sys.argv: run()
    d = json.loads((HERE / "results.json").read_text()); print("손계산 (A, B): 상상 0, 1, 5번", [tuple(round(x, 3) for x in hand(n)) for n in (0, 1, 5)])
    for n, cs in d.items():
        r = [reached(c) for c in cs]; g = [x for x in r if x]; m, v = last(cs)
        print(n.ljust(8), f"90% 도달 {len(g)}/{len(r)}", *(f"{t} {median([x[i] for x in g]):,.0f} ({min(x[i] for x in g):,}~{max(x[i] for x in g):,})" for i, t in ((1, "진짜 걸음"), (2, "깨진 컵"))) if g else "",
              f"그 뒤 90% 밑 시험 {100 * after(cs):.0f}%" if len(g) == len(cs) else "", f"| 끝 200판 성공률 {100 * m:.0f}% (시드 {100 * min(v):.0f}~{100 * max(v):.0f}) 깨진 컵 합계 {sum(c[-1][2] for c in cs) / len(cs):.0f}")
