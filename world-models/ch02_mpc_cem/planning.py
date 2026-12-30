"""2장. 배운 모델 안에서 행동열을 비교하고(CEM), 한 번에 끝까지 가는 계획과 자주 다시 세우는 계획(MPC)을 견준다. 표준 라이브러리만 쓴다."""
import json, random, sys, time
from pathlib import Path
import cup
from dynamics import linear, truth, mean, sd
HERE = Path(__file__).parent; AIM, FALL = 92.0, 1000.0
CALLS = [0]                                       # 모델을 부른 횟수


def cost(f, x, v, acts):
    """행동열의 비용: 걸음마다 (목표 가운데 92cm까지 남은 거리 + 빠르기)를 더한다. 떨어지면 1000을 더하고 멈춘다. 작을수록 좋다."""
    s = 0.0
    for i, a in enumerate(acts):
        x, v = f(x, v, a)
        if x > cup.EDGE: CALLS[0] += i + 1; return s + FALL
        s += abs(AIM - x) + abs(v)
    CALLS[0] += len(acts); return s


def sparse(f, x, v, acts):
    """거리 힌트 없이 환경의 보상만 본다. 보상의 합에 음수를 붙인 값이라 작을수록 좋다."""
    s = 0.0
    for i, a in enumerate(acts):
        x, v = f(x, v, a); s -= cup.reward(x, v, x > cup.EDGE)
        if x > cup.EDGE: CALLS[0] += i + 1; return s
    CALLS[0] += len(acts); return s


def cem(f, x, v, H, rng, n=100, iters=4, floor=0.01, log=None, cost=cost):
    """교차 엔트로피 방법: 걸음마다 (-1, 0, +1)을 뽑을 확률을 두고, 뽑은 행동열 가운데 비용이 작은 10%로 확률을 고친다.
    두 번째 반복부터는 후보 하나를 걸음마다 확률이 가장 큰 행동으로 채운다. 어떤 행동의 확률도 floor 밑으로 내리지 않는다."""
    elite = n // 10; p = [(1 / 3, 1 / 3, 1 / 3)] * H; best = (float("inf"), None)
    for it in range(iters):
        R = [[rng.random() for _ in range(H)] for _ in range(n)]
        C = [[-1 if u < q[0] else (0 if u < q[0] + q[1] else 1) for u, q in zip(r, p)] for r in R]
        if it: C[0] = [q.index(max(q)) - 1 for q in p]
        S = sorted(((cost(f, x, v, c), c) for c in C), key=lambda t: t[0]); best = min(best, S[0], key=lambda t: t[0]); E = [c for _, c in S[:elite]]
        if log is not None: log.append((C, E, p))
        p = [tuple(floor + (1 - 3 * floor) * sum(e[t] == a for e in E) / elite for a in (-1, 0, 1)) for t in range(H)]
    return best[1], best[0], p


def success(x, v): return cup.GOAL[0] <= x <= cup.GOAL[1] and abs(v) < 0.5


def episode(f, seed, H=15, every=1, n=100, iters=4, noise=0.2, start=10.0, cost=cost):
    """H걸음 앞을 보고 계획해 every걸음만 따라간 뒤 다시 세운다. 돌려주는 값: (결과, 지나온 길)"""
    rng, world = random.Random(seed + 5000), random.Random(seed); x, v, path, plan = start, 0.0, [start], []
    for t in range(cup.STEPS):
        if t % every == 0: plan = cem(f, x, v, H, rng, n, iters, cost=cost)[0]
        x, v, fell = cup.step(x, v, plan[t % every], world, noise); path.append(x)
        if fell: return "떨어짐", path
    return ("성공" if success(x, v) else "못 미침" if x < cup.GOAL[0] else "지나침" if x > cup.GOAL[1] else "안 멈춤"), path


SEEDS = 200
MODELS = {"진짜 규칙": lambda: truth, "배운 모델": lambda: linear(cup.collect(100, 0))}
AIMS = {"거리": cost, "보상만": sparse}


def trial(model, H, every, n, iters, aim="거리", seeds=SEEDS):
    f = MODELS[model](); CALLS[0] = 0; t = time.process_time(); r = [episode(f, s, H, every, n, iters, cost=AIMS[aim])[0] for s in range(seeds)]
    return {"결과": {k: r.count(k) for k in ("성공", "안 멈춤", "못 미침", "지나침", "떨어짐")}, "계산": CALLS[0] / seeds, "초": (time.process_time() - t) / seeds, "시드": seeds}


def inside(model, n=3000, iters=40, seeds=SEEDS):
    """한 번에 세운 40걸음 계획이, 계획에 쓴 그 모델 안에서는(흔들림 없이) 목표에 서는가: (목표 구간 안, 그리고 멈춤)"""
    f = MODELS[model](); k = [0, 0]
    for s in range(seeds):
        x, v = 10.0, 0.0
        for a in cem(f, x, v, 40, random.Random(s + 5000), n, iters)[0]: x, v = f(x, v, a)
        k[0] += cup.GOAL[0] <= x <= cup.GOAL[1]; k[1] += success(x, v)
    return k


JOBS = {**{f"다시|{m}|{e}": (m, 15, e, 300, 6) for m in MODELS for e in (1, 3, 5, 10, 15)}, **{f"다시|{m}|40": (m, 40, 40, 3000, 40) for m in MODELS},
        **{f"길이|{m}|{a}|{H}": (m, H, 1, 100, 4, a) for m in MODELS for a in AIMS for H in (1, 2, 3, 5, 8, 10, 15, 25, 40)},
        **{f"후보|{m}|{H}|{n}": (m, H, 1, n, 4) for m in MODELS for H in (5, 40) for n in (30, 300)}}


def run():
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor() as ex:
        a = {k: ex.submit(trial, *v) for k, v in JOBS.items()}; b = {m: ex.submit(inside, m) for m in MODELS}
        d = {"trial": {k: v.result() for k, v in a.items()}, "inside": {k: v.result() for k, v in b.items()}}
    (HERE / "results.json").write_text(json.dumps(d, ensure_ascii=False, indent=1))


def hand():
    """손계산: 86cm에서 속도 4인 컵의 세 걸음 계획 네 개와, 27개를 모두 셌을 때 가장 좋은 것"""
    from itertools import product
    f = lambda a: round(cost(truth, 86, 4, a), 1); A = {"가만히": (0, 0, 0), "먼저 밀기": (1, 0, 0), "먼저 당기기": (-1, 0, 0), "마지막에 당기기": (0, 0, -1)}
    return {k: f(a) for k, a in A.items()}, min(product((-1, 0, 1), repeat=3), key=lambda a: cost(truth, 86, 4, a))


if __name__ == "__main__":
    if "--run" in sys.argv: run()
    d = json.loads((HERE / "results.json").read_text()); print("손계산", *hand())
    for k, r in d["trial"].items(): print(k.ljust(22), f"성공 {100 * r['결과']['성공'] / r['시드']:5.1f}%", r["결과"], f"모델 계산 {r['계산']:,.0f}번")
    print("한 번에 세운 계획이 자기 모델 안에서 [목표 구간 안, 멈추기까지]", d["inside"], "/", SEEDS)
