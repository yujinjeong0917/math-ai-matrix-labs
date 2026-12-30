"""월드 모델 트랙의 공통 가상 환경: 로봇이 컵을 밀어 탁자 끝 가까이에 세운다. 표준 라이브러리만 쓴다.
탁자는 0~100cm. 컵이 100cm를 넘으면 떨어진다. 목표는 88~96cm에 멈춰 세우는 것.
한 걸음(0.1초)마다 행동 -1(당기기), 0(가만히), +1(밀기). 50~70cm는 물이 묻어 미끄럽다."""
import random

LEFT, EDGE, GOAL, WET, VMAX, PUSH, STEPS = 0.0, 100.0, (88.0, 96.0), (50.0, 70.0), 8.0, 2.0, 40


def friction(x):
    """한 걸음에 줄어드는 속도(cm/걸음)"""
    return 0.1 if WET[0] <= x < WET[1] else 0.8


def step(x, v, a, rng=None, noise=0.2):
    """다음 (위치, 속도, 떨어졌는지). 속도 단위는 한 걸음에 움직이는 cm."""
    v += PUSH * a; f = friction(x)
    v = max(0.0, v - f) if v > 0 else min(0.0, v + f)
    v = max(-VMAX, min(VMAX, v)); x += v + (rng.gauss(0, noise) if rng and noise else 0.0)
    if x < LEFT: x, v = LEFT, 0.0
    return x, v, x > EDGE


def reward(x, v, fell):
    """떨어지면 -10, 목표 구간에 거의 멈춰 있으면 +1, 그 밖은 0"""
    return -10.0 if fell else (1.0 if GOAL[0] <= x <= GOAL[1] and abs(v) < 0.5 else 0.0)


def rollout(policy, seed=0, start=10.0, steps=STEPS, noise=0.2):
    """policy(x, v, t) -> 행동. 기록 [(x, v, a, x2, v2, r, fell)]"""
    rng = random.Random(seed); x, v, out = start, 0.0, []
    for t in range(steps):
        a = policy(x, v, t); x2, v2, fell = step(x, v, a, rng, noise)
        out.append((x, v, a, x2, v2, reward(x2, v2, fell), fell)); x, v = x2, v2
        if fell: break
    return out


def random_policy(rng, keep=0.6):
    """앞 행동을 자주 이어 가는 무작위 행동(탁자를 골고루 훑으려고)"""
    cur = [0]
    def f(x, v, t):
        if t == 0 or rng.random() > keep: cur[0] = rng.choice((-1, 0, 1, 1))
        return cur[0]
    return f


def collect(episodes, seed=0):
    rng = random.Random(seed)
    return [rollout(random_policy(rng), seed=rng.randrange(10 ** 9), start=rng.uniform(0, 90)) for _ in range(episodes)]
