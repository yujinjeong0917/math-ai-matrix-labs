"""0장. 행동을 넣지 않은 예측과 행동을 넣은 예측을 견주고, 미래를 먼저 그려 본 뒤 고른다. 표준 라이브러리만 쓴다."""
import random
import cup

PLANS = {"가만히 두기": [0] * 8, "한 번 밀기": [1] + [0] * 7, "두 번 밀기": [1, 1] + [0] * 6}


def future(f, x, v, acts):
    """행동열을 차례로 넣어 그린 미래 [(위치, 속도)]. 100cm를 넘으면 떨어진 것이라 멈춘다."""
    out = [(x, v)]
    for a in acts:
        x, v = f(x, v, a); out.append((x, v))
        if x > cup.EDGE: break
    return out


truth = lambda x, v, a: cup.step(x, v, a)[:2]


def ends_well(path): x, v = path[-1]; return cup.GOAL[0] <= x <= cup.GOAL[1] and abs(v) < 0.5


def least_squares(F, y):
    """오차 제곱의 합이 가장 작은 계수(정규방정식, 가우스 소거)"""
    n = len(F[0]); M = [[sum(f[i] * f[j] for f in F) for j in range(n)] + [sum(f[i] * t for f, t in zip(F, y))] for i in range(n)]
    for i in range(n):
        d = M[i][i]; M[i] = [m / d for m in M[i]]
        for r in range(n):
            if r != i: c = M[r][i]; M[r] = [a - c * b for a, b in zip(M[r], M[i])]
    return [m[n] for m in M]


def learn(eps, use_action):
    """기록에서 다음 속도를 직선 식으로 배운다. use_action이 거짓이면 무슨 행동을 했는지 보지 않는다."""
    R = [e for ep in eps for e in ep if e[0] > 0 and e[3] > 0]      # 왼쪽 벽에 닿은 걸음은 뺀다
    row = (lambda v, a: [1.0, v, float(a)]) if use_action else (lambda v, a: [1.0, v])
    w = least_squares([row(e[1], e[2]) for e in R], [e[4] for e in R])
    def f(x, v, a): v = sum(p * q for p, q in zip(w, row(v, a))); return x + v, v
    f.w = w; return f


def learn_friction(eps, split):
    """0에서 멈추고 거꾸로 가지 않는 마찰의 모양을 넣어, 미는 힘과 마찰의 크기를 배운다. split이면 젖은 곳(50~70cm)의 마찰을 따로 배운다."""
    sg = lambda v: (v > 0) - (v < 0); wet = lambda x: split and cup.WET[0] <= x < cup.WET[1]
    R = [e for ep in eps for e in ep if e[0] > 0 and e[3] > 0 and e[4] and sg(e[4]) == sg(e[1]) and abs(e[4]) < cup.VMAX - 0.01]
    w = least_squares([[float(e[2]), -sg(e[4]) * (not wet(e[0])), -sg(e[4]) * wet(e[0])][:2 + split] for e in R], [e[4] - e[1] for e in R])
    def f(x, v, a):
        v += w[0] * a; k = w[-1] if wet(x) else w[1]; v = max(0.0, v - k) if v > 0 else min(0.0, v + k); v = max(-cup.VMAX, min(cup.VMAX, v)); return x + v, v
    f.w = w; return f


def push_share(eps):
    """기록에서 당기기, 가만히 두기, 밀기를 한 비율"""
    A = [e[2] for ep in eps for e in ep if e[0] > 0 and e[3] > 0]; return [A.count(a) / len(A) for a in (-1, 0, 1)]


def step_error(f, eps):
    """한 걸음 뒤 위치 오차(cm)의 평균"""
    R = [e for ep in eps for e in ep if e[0] > 0 and e[3] > 0]
    return sum(abs(f(e[0], e[1], e[2])[0] - e[3]) for e in R) / len(R)


def choose(f, x, v, rng, most=6, n=12):
    """0~6번 밀고 가만히 두는 계획 일곱 개를 f로 그려 보고 고른다. 목표에서 끝나는 계획, 그중 가운데(92cm)에 가까운 것. 차이가 없으면 아무거나."""
    def score(k):
        p = future(f, x, v, [1] * k + [0] * (n - k)); return 1000.0 if p[-1][0] > cup.EDGE else abs(p[-1][0] - 92)
    s = [round(score(k), 6) for k in range(most + 1)]; b = min(s)
    return rng.choice([k for k in range(most + 1) if s[k] == b])


def contest(f, n=1000, seed=0):
    """시작 위치 60~85cm, 속도 0~4에서 고른 계획을 흔들림이 있는 진짜 탁자에서 해 본다: (성공, 떨어짐, 못 미침). 나머지는 목표를 지나친 것이다."""
    rng, world = random.Random(seed), random.Random(seed + 1); ok = fall = short = 0
    for _ in range(n):
        x, v = rng.uniform(60, 85), rng.uniform(0, 4); k = choose(f, x, v, rng) if f else rng.randrange(7)
        for t in range(12):
            x, v, fell = cup.step(x, v, 1 if t < k else 0, world)
            if fell: fall += 1; break
        else: ok += ends_well([(x, v)]); short += x < cup.GOAL[0]
    return ok / n, fall / n, short / n


def hopeless(n=1000, seed=0):
    """진짜 규칙으로 고를 때 만난 출발 가운데, 흔들림이 없어도 일곱 계획 모두 목표에 서지 못하는 출발의 비율"""
    rng = random.Random(seed); k = 0
    for _ in range(n):
        x, v = rng.uniform(60, 85), rng.uniform(0, 4); choose(truth, x, v, rng); k += not any(ends_well(future(truth, x, v, [1] * i + [0] * (12 - i))) for i in range(7))
    return k / n


if __name__ == "__main__":
    print("한 걸음(80cm, 속도 3):", {a: tuple(round(z, 1) for z in truth(80, 3, a)) for a in (-1, 0, 1)})
    for k, a in PLANS.items(): p = future(truth, 80, 3, a); print(k, [round(x, 1) for x, _ in p], "떨어짐" if p[-1][0] > cup.EDGE else "목표" if ends_well(p) else "못 미침")
    E, T = cup.collect(100, 0), cup.collect(100, 9999); blind, model = learn(E, False), learn(E, True)
    print("행동을 뺀 식", [round(w, 3) for w in blind.w], "행동을 넣은 식", [round(w, 3) for w in model.w])
    print("80cm, 속도 3의 다음 위치: 행동을 뺀 식", round(blind(80, 3, 0)[0], 1), "넣은 식", [round(model(80, 3, a)[0], 1) for a in (-1, 0, 1)])
    print("기록의 당기기, 두기, 밀기 비율", [round(p, 2) for p in push_share(E)], "| 80cm, 속도 3에서 가만히 두고 12걸음 뒤: 배운 식 %.1f, 진짜 %.1f" % tuple(future(f, 80, 3, [0] * 12)[-1][0] for f in (model, truth)))
    print("한 걸음 위치 오차(cm): 행동을 뺀 식 %.2f, 넣은 식 %.2f, 진짜 규칙 %.2f" % tuple(step_error(f, T) for f in (blind, model, truth)))
    for n, f in (("아무 계획이나", None), ("행동을 뺀 식", blind), ("행동을 넣은 식", model), ("0에서 멈추는 마찰", learn_friction(E, False)), ("젖은 곳 마찰도 따로", learn_friction(E, True)), ("진짜 규칙", truth)): print(n, "성공 %.1f%% 떨어짐 %.1f%% 못 미침 %.1f%%" % tuple(100 * z for z in contest(f)))
    dry = cup.WET; cup.WET = (-1, -1); print("젖은 곳이 없는 탁자에서 배우고 시험한 직선 식 성공 %.1f%%" % (100 * contest(learn(cup.collect(100, 0), True))[0])); cup.WET = dry
    print("일곱 계획 모두 목표에 못 서는 출발 %.1f%%" % (100 * hopeless()))
