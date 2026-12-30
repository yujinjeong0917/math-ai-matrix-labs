"""5장. 천에 가려진 컵을 이어서 상상하기. Dreamer가 쓰는 RSSM의 생각을 컵 하나로 줄인 작은 모형이다. 표준 라이브러리만 쓴다.
탁자의 45~85cm는 천으로 덮여 있어 그 안의 컵은 보이지 않는다. 천 밑 50~70cm에는 물기가 있는 날도, 닦여 있는 날도 있다(반반).
로봇은 컵을 몇 걸음 밀다가 손을 떼고, 천에 들어간 뒤의 자리를 상상한다."""
import math, random
import cup
CLOTH, AHEAD, SAMPLES, WET = (45.0, 85.0), 15, 200, cup.WET
KINDS = ("memory", "chance", "both")
avg = lambda v: sum(v) / len(v)
sd = lambda v: math.sqrt(sum((x - avg(v)) ** 2 for x in v) / len(v))
hidden = lambda x: CLOTH[0] <= x < CLOTH[1]


def quant(s, q): s = sorted(s); i = q * (len(s) - 1); k = int(i); return s[k] + (s[min(k + 1, len(s) - 1)] - s[k]) * (i - k)


def day(wet, f, *a):
    """물기가 있는 날(wet) 또는 닦인 날로 바꿔 f를 부르고 되돌린다."""
    cup.WET = WET if wet else (0.0, 0.0)
    try: return f(*a)
    finally: cup.WET = WET


def records(n, seed):
    """천을 덮기 전에 모은 연습 기록. 판마다 물기가 있는 날인지 반반으로 정해진다."""
    rng = random.Random(seed); return [day(rng.random() < 0.5, cup.collect, 1, rng.randrange(10 ** 9))[0] for _ in range(n)]


class Model:
    """기록에서 배우는 것: 마른 곳에서 한 걸음에 줄어드는 속도, 50~70cm에서 미끄러운 판의 비율과 그때 줄어드는 속도, 위치의 흔들림"""
    def __init__(s, episodes):
        dry, spot, N = [], [], []
        for ep in episodes:
            k = []
            for x, v, a, x2, v2, r, fell in ep:
                if x2 > 0: N.append(x2 - x - v2)
                if 0 < abs(v2) < cup.VMAX: (k if WET[0] <= x < WET[1] else dry).append(abs(v + cup.PUSH * a) - abs(v2))
            if k: spot.append(avg(k))
        s.dry, s.noise = avg(dry), sd(N); mid = (min(spot) + max(spot)) / 2; w = [k for k in spot if k < mid]
        s.p, s.wet, s.n = len(w) / len(spot), avg(w), len(spot); s.mean = s.p * s.wet + (1 - s.p) * s.dry

    def h(s, v, x, slip):
        """결정적 부분: 앞의 속도와 자리, 기억해 둔 물기가 정해지면 다음 속도는 하나로 정해진다(손을 뗀 뒤)."""
        return max(0.0, v - (slip if WET[0] <= x < WET[1] else s.dry))

    def imagine(s, x, v, kind, rng, steps=AHEAD, n=SAMPLES):
        """걸음마다의 자리 표본들
        both    물기가 있는지 한 번 뽑아 끝까지 기억하고, 자리의 우연도 뽑는다
        chance  우연은 뽑지만 물기를 기억하지 못해 걸음마다 다시 뽑는다
        memory  우연 없이 평균 하나로만 이어 간다"""
        draw = lambda: s.wet if rng.random() < s.p else s.dry
        P = [(x, v, s.mean if kind == "memory" else draw()) for _ in range(1 if kind == "memory" else n)]; out = []
        for _ in range(steps):
            Q = []
            for z, h, slip in P:
                if kind == "chance": slip = draw()
                h = s.h(h, z, slip); Q.append((z + h + (0 if kind == "memory" else rng.gauss(0, s.noise)), h, slip))
            P = Q; out.append([z for z, _, _ in P])
        return out


def slide(rng, wet):
    """밀다가 손을 뗀 한 판: 천에 막 들어간 순간의 (자리, 속도)와 그 뒤 AHEAD걸음의 진짜 자리"""
    while True:
        x, v, push = rng.uniform(10, 25), 0.0, rng.choice((5, 6))
        for t in range(40):
            x, v, _ = cup.step(x, v, 1 if t < push else 0, rng)
            if t >= push - 1 and hidden(x): break
        else: continue
        s, path = (x, v), []
        for _ in range(AHEAD): x, v, _ = cup.step(x, v, 0, rng); path.append(x)
        return s, path


def tests(n, seed):
    rng = random.Random(seed); return [day(rng.random() < 0.5, slide, rng, None) for _ in range(n)]


def compare(seed, n=100):
    """천에 들어간 뒤 AHEAD걸음째의 자리. near: 진짜 자리 ±3cm에 준 확률, hit: 80% 구간에 진짜가 든 비율, width: 그 구간의 폭, rmse: 표본 평균의 오차"""
    m = Model(records(200, seed)); rng = random.Random(seed + 1); R = {k: [] for k in KINDS}
    for (x, v), path in tests(n, seed + 500):
        y = path[-1]
        for k in KINDS:
            S = m.imagine(x, v, k, rng)[-1]; lo, hi = quant(S, .1), quant(S, .9)
            R[k].append((avg([abs(s - y) < 3 for s in S]), lo <= y <= hi, hi - lo, (avg(S) - y) ** 2))
    return {k: dict(near=avg([r[0] for r in v]), hit=avg([r[1] for r in v]), width=avg([r[2] for r in v]), rmse=math.sqrt(avg([r[3] for r in v]))) for k, v in R.items()}

def keep(p, k):
    """걸음마다 p의 확률로만 제대로 옮겨지는 예/아니오 기억이 k걸음 뒤에도 맞을 확률(틀리면 뒤집힌다)"""
    return 0.5 + 0.5 * (2 * p - 1) ** k


def imagined_value(rewards, last, g=0.9):
    """상상한 보상에, 상상이 끝난 자리의 가치를 더한다."""
    return sum(g ** i * r for i, r in enumerate(rewards)) + g ** len(rewards) * last


def track(m, x, v, path, rng, look=True, n=20000):
    """걸음마다 80% 구간과 물기가 있었을 확률. look이면 '아직 천 밖으로 나오지 않았다'는 관측으로 안 맞는 표본을 버린다.
    뽑아 둔 표본을 관측에 맞게 고치는 이 단계가 칼만 필터의 갱신에 해당한다."""
    P = [(x, v, m.wet if rng.random() < m.p else m.dry) for _ in range(n)]; out = []
    for y in path:
        Q = []
        for z, h, slip in P: h = m.h(h, z, slip); Q.append((z + h + rng.gauss(0, m.noise), h, slip))
        if look:
            assert hidden(y); K = [q for q in Q if hidden(q[0])]; Q = Q if len(K) == n else [rng.choice(K) for _ in range(n)]
        P = Q; S = [q[0] for q in P]; out.append((quant(S, .1), quant(S, .9), avg([q[2] == m.wet for q in P])))
    return out


def lost_cup():
    """물기를 닦은 날, 46cm에 한 걸음 6.8cm 속도로 들어가 천 밑에서 멈춘 컵"""
    def path(rng, x=46.0, v=6.8):
        out = []
        for _ in range(12): x, v, _ = cup.step(x, v, 0, rng); out.append(x)
        return out
    m = Model(records(200, 0)); y = day(False, path, random.Random(3))
    return m, y, track(m, 46.0, 6.8, y, random.Random(1), False), track(m, 46.0, 6.8, y, random.Random(1), True)


def reach(seeds=10, n=100):
    """둘 다 가진 모델이 진짜 자리 ±3cm에 준 확률을, 마른 바닥으로 셈해 물기(51cm)에 닿기 전에 서는 컵과 닿는 컵으로 나눠 잰다."""
    R = [[], []]
    for s in range(seeds):
        m, rng = Model(records(200, s)), random.Random(s + 1)
        for (x, v), p in tests(n, s + 500):
            S = m.imagine(x, v, "both", rng)[-1]; z, h = x, v
            while h > 0: h = max(0.0, h - 0.8); z += h
            R[z >= 51].append(avg([abs(a - p[-1]) < 3 for a in S]))
    return [(len(r), avg(r)) for r in R]


SEEDS = 10
def table(): return [compare(s) for s in range(SEEDS)]


if __name__ == "__main__":
    m = Model(records(200, 0)); print("기록에서 배운 값: 미끄러운 판의 비율", round(m.p, 2), f"({m.n}판)", "줄어드는 속도 물기", round(m.wet, 2), "마른 곳", round(m.dry, 2), "평균", round(m.mean, 2), "흔들림", round(m.noise, 2))
    R = table(); print(f"천에 들어가고 {AHEAD}걸음 뒤, 시드 {SEEDS}개 × 100판. 평균(시드 표준편차)")
    for k in KINDS: print(k.ljust(7), *(f"{q} {avg([r[k][q] for r in R]):.2f}({sd([r[k][q] for r in R]):.2f})" for q in ("near", "hit", "width", "rmse")))
    print("both를 나누면 (컵 수, 확률): 물기 전에 서는 컵, 닿는 컵", [(n, round(p, 2)) for n, p in reach()])
    print("흔들림만 쌓일 때의 표준편차: 1걸음 0.2, 15걸음", round(0.2 * math.sqrt(15), 2))
    print("걸음마다 95%만 제대로 옮기는 기억: 5, 10, 20걸음 뒤", [round(keep(.95, k), 2) for k in (5, 10, 20)])
    print("상상한 보상 0, 0, 1과 끝자리 가치 5, 할인 0.9:", round(imagined_value([0, 0, 1], 5), 2), "가치를 빼면", round(imagined_value([0, 0, 1], 0), 2))
    m, y, a, b = lost_cup(); print("닦은 날 멈춘 자리", round(y[-1], 1))
    for t in (0, 3, 6, 7, 11): print(f"{t + 1}걸음", "상상만", [round(q, 2) for q in a[t]], "안 나온 것도 관측으로", [round(q, 2) for q in b[t]])
