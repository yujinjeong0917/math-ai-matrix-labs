"""8장. 행동을 받는 모델과 안 받는 모델, 자기 출력을 다시 넣을 때의 흔들림, 짧은 기억창. 표준 라이브러리만 쓴다."""
import math, random
import cup
dot = getattr(math, "sumprod", None) or (lambda a, b: sum(x * y for x, y in zip(a, b)))
avg = lambda v: sum(v) / len(v)
CELLS, WIDTH = 21, 5.0     # 화면 한 칸은 5cm


def fit(X, Y, ridge=1e-6):
    """최소제곱. X의 줄마다 1을 덧붙인다. 결과는 출력 칸마다 계수 한 줄"""
    X = [list(r) + [1.0] for r in X]; A = list(zip(*X)); B = list(zip(*Y)); n = len(A)
    M = [[dot(a, b) + (ridge * len(X) if i == j else 0) for j, b in enumerate(A)] + [dot(a, y) for y in B] for i, a in enumerate(A)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i])); M[i], M[p] = M[p], M[i]; d = M[i][i]; M[i] = [v / d for v in M[i]]
        for r in range(n):
            if r != i and M[r][i]: c = M[r][i]; M[r] = [u - c * v for u, v in zip(M[r], M[i])]
    W = [m[n:] for m in M]; return [list(c) for c in zip(*W)]


def run(W, x): x = list(x) + [1.0]; return [dot(w, x) for w in W]


# 1. 행동 입력: 위치와 속도에서 다음 위치와 속도를 맞힌다
def action_models(seed=0, episodes=300):
    E = [e for ep in cup.collect(episodes, seed) for e in ep if not e[6]]; Y = [(e[3], e[4]) for e in E]
    return fit([(e[0], e[1], e[2]) for e in E], Y), fit([(e[0], e[1]) for e in E], Y)


def action_test(steps=6, start=40.0):
    """같은 자리에서 멈춰 있던 컵에 같은 행동을 steps번: (진짜, 행동을 받는 모델, 안 받는 모델)의 마지막 위치"""
    With, Without = action_models(); out = {}
    for name, a in (("밀기", 1), ("가만히", 0), ("당기기", -1)):
        x, v = start, 0.0; p = [start, 0.0]; q = [start, 0.0]
        for _ in range(steps): x, v, _f = cup.step(x, v, a); p = run(With, (*p, a)); q = run(Without, q)
        out[name] = (x, p[0], q[0])
    return out


# 2. 화면을 이어 만들기: 직전 두 화면과 행동 -> 다음 화면
def screen(x):
    """컵은 이웃한 두 칸에 나뉘어 비친다. 두 칸의 합은 1"""
    p = [0.0] * CELLS; i = max(0, min(CELLS - 2, int(x // WIDTH))); f = x / WIDTH - i; p[i], p[i + 1] = 1 - f, f; return p


def screen_model(seed=0, episodes=300):
    X, Y = [], []
    for ep in cup.collect(episodes, seed):
        s = [screen(ep[0][0])] + [screen(e[3]) for e in ep if not e[6]]
        for t in range(1, len(s) - 1): X.append(s[t - 1] + s[t] + [float(ep[t][2])]); Y.append(s[t + 1])
    return fit(X, Y, 1e-4)


def film(W, seed, steps=25):
    """(진짜 화면, 매번 진짜 화면을 넣은 예측, 자기 출력을 다시 넣은 예측)"""
    rng = random.Random(seed); pol = cup.random_policy(rng); x, v = rng.uniform(5, 40), 0.0; xs, acts = [x], []
    while len(xs) < steps + 2:
        a = pol(x, v, len(xs) - 1); x, v, fell = cup.step(x, v, a, rng); acts.append(a)
        if fell: return film(W, seed + 10 ** 6, steps)
        xs.append(x)
    real = [screen(x) for x in xs]
    if W is None: return real[2:], None, None
    one, own = [], [real[0], real[1]]
    for t in range(1, steps + 1):
        one.append(run(W, real[t - 1] + real[t] + [acts[t]])); own.append(run(W, own[t - 1] + own[t] + [acts[t]]))
    return real[2:], one, own[2:]


rmse = lambda a, b: math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / len(a))


def feedback(W, films=200, steps=25):
    """걸음별 화면 오차와 가장 밝은 칸의 밝기: {이름: [(오차, 밝기)]}"""
    F = [film(W, s, steps) for s in range(films)]; out = {}
    for k, n in ((0, "real"), (1, "one"), (2, "own")): out[n] = [(avg([rmse(f[k][t], f[0][t]) for f in F]), avg([max(f[k][t]) for f in F])) for t in range(steps)]
    return out


def flat(films=200, steps=25):
    """컵이 어디 있는지 모르고 모든 칸을 똑같이 칠한 화면의 오차"""
    return avg([rmse([1 / CELLS] * CELLS, screen(x)) for x in (sum(i * WIDTH * p for i, p in enumerate(r)) for s in range(films) for r in film(None, s, steps)[0])])


# 3. 둘러보는 방: 여덟 방향에 물건이 하나씩 있다
DIRS, THINGS, MISS = 8, ("컵", "주전자", "책", "화분", "시계", "인형"), 0.01


class Room:
    """최근 window장만 보는 모델. 같은 방향을 본 가장 최근 화면과 다음 화면이 같을 확률을 기록에서 세어 배운다."""
    def __init__(s, window, seed=0, walks=2000, length=40):
        rng = random.Random(seed); s.w = window; same = tot = 0; s.count = [0] * len(THINGS)
        for _ in range(walks):
            room = [rng.randrange(len(THINGS)) for _ in range(DIRS)]; d = 0; hist = []
            for _ in range(length):
                d = (d + rng.choice((-1, 0, 1))) % DIRS; o = room[d] if rng.random() >= MISS else rng.randrange(len(THINGS))   # 1%는 잘못 찍힌다
                past = [q for e, q in hist[-window:] if e == d]
                if past: tot += 1; same += past[-1] == o
                hist.append((d, o)); s.count[o] += 1
        s.same = same / tot

    def next(s, hist, d, rng):
        past = [q for e, q in hist[-s.w:] if e == d]
        if past and rng.random() < s.same: return past[-1]
        return rng.choices(range(len(THINGS)), s.count)[0] if not past else rng.choice([k for k in range(len(THINGS)) if k != past[-1]])


def look_back(model, away, trials=2000, seed=1):
    """컵을 보다가 다른 데를 away장 보고 돌아왔을 때 컵이 그대로인 비율"""
    rng = random.Random(seed * 1000 + away); ok = 0
    for _ in range(trials):
        hist = [(0, 0)]; path = [min(i + 1, away - i, DIRS // 2) for i in range(away)] + [0]      # 옆으로 갔다가 되돌아온다
        for d in path: hist.append((d, model.next(hist, d, rng)))
        ok += hist[-1][1] == 0
    return ok / trials


def stare(model, frames, trials=2000, seed=2):
    """눈을 떼지 않고 frames장을 이어 만든 뒤에도 컵인 비율"""
    rng = random.Random(seed * 1000 + frames); ok = 0
    for _ in range(trials):
        hist = [(0, 0)]
        for _ in range(frames): hist.append((0, model.next(hist, 0, rng))); hist = hist[-model.w:]
        ok += hist[-1][1] == 0
    return ok / trials


AWAY = (1, 3, 7, 11, 15, 16, 23, 31, 47, 63, 64, 79)
if __name__ == "__main__":
    print("1. 40cm에 멈춰 있던 컵, 같은 행동 6번 뒤 위치(cm): 진짜 / 행동을 받는 모델 / 안 받는 모델")
    for n, r in action_test().items(): print("  ", n.ljust(4), *(f"{v:6.1f}" for v in r))
    print("2. 화면 오차와 가장 밝은 칸의 밝기(200편 평균)"); F = feedback(screen_model())
    print("   모든 칸을 똑같은 밝기(1/21)로 채운 화면의 오차", round(flat(), 3))
    for t in (1, 2, 3, 5, 10, 25): print(f"   {t:2d}번째", *(f"{n} {F[n][t - 1][0]:.3f} {F[n][t - 1][1]:.2f}  " for n in ("real", "one", "own")))
    print("3. 둘러보는 방(2,000번)"); R = {w: Room(w) for w in (16, 64)}
    print("   같은 방향이면 같은 물건일 확률(배운 값)", {w: round(r.same, 3) for w, r in R.items()})
    for a in AWAY: print(f"   {a:2d}장 눈을 뗌", *(f"기억 {w}장 {look_back(r, a):.3f}" for w, r in R.items()))
    for n in (1, 10, 30, 60, 100): print(f"   계속 보며 {n:3d}장", f"{stare(R[16], n):.3f}")
