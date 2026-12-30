"""1장의 숫자를 모두 다시 잰다. 1초 안팎."""
import random
import cup
from dynamics import *

SIZES, SEEDS = (5, 20, 80, 300, 1000), 5
exam = lambda: windows(cup.collect(300, 9999))       # 배울 때 쓰지 않은 기록 300판에서 뽑은 20걸음 구간


def hand():
    """작은 손계산: 마른 곳 셋(2→1.2, 3→2.2, 4→3.2)에 젖은 곳 하나(3→2.9)를 섞어 직선을 맞춘다."""
    return fit([[1.0, 2], [1, 3], [1, 4], [1, 3]], [1.2, 2.2, 3.2, 2.9], 0)


def coast(f, x, v, n=30):
    """가만히 둘 때 30걸음 동안의 위치들. 직선 식의 속도는 딱 0이 되지 않아 걸음 수를 정해 끊는다."""
    return roll(f, x, v, [0] * n)


def by_place(f, eps):
    """10cm 구간마다 한 걸음 속도 오차의 평균(cm/걸음)"""
    R = rows(eps); return [mean([abs(f(x, v, a)[1] - v2) for x, v, a, _, v2 in R if lo <= x < lo + 10]) for lo in range(0, 100, 10)]


def committee(R, degree, seed=0, k=5):
    """모델 k개. 기록을 겹치게 다시 뽑아(부트스트랩) 저마다 다른 자료로, 위치의 degree차식까지 넣은 다음 속도 식을 맞춘다."""
    rng = random.Random(seed); row = lambda x, v, a: [1.0, v, a] + [(x / 100) ** p for p in range(1, degree + 1)]
    def one():
        S = [rng.choice(R) for _ in R]; w = fit([row(*r[:3]) for r in S], [r[4] for r in S])
        return lambda x, v, a: sum(p * q for p, q in zip(w, row(x, v, a)))
    return [one() for _ in range(k)]


def recheck(f, W, every):
    """20걸음을 every걸음마다 진짜 위치로 고쳐 잡으며 예측할 때 가장 큰 순간(고쳐 잡기 직전)의 오차. W는 같은 구간."""
    return errors(f, W)[every - 1]


def shake(W, wet, seeds=4):
    """시험 구간과 같은 시작, 같은 행동으로 흔들림이 있는 컵과 없는 컵을 나란히 20걸음 민다. 두 컵이 벌어진 거리의 평균(cm)"""
    keep, cup.WET, d = cup.WET, wet, []
    for s in range(seeds):
        rng = random.Random(s)
        for x, v, acts, _ in W:
            a, b, va, vb = x, x, v, v
            for q in acts: a, va, _ = cup.step(a, va, q, rng); b, vb, _ = cup.step(b, vb, q)
            d.append(abs(a - b))
    cup.WET = keep; return mean(d)


def table():
    W = exam(); out = {"n": len(W), "진짜 규칙": errors(truth, W)}
    for n in SIZES:
        E = [cup.collect(n, s) for s in range(SEEDS)]; out[n] = {"기록": mean([len(rows(e)) for e in E])}
        for name, make in (("직선", linear), ("마찰 하나", lambda e: shaped(e, False)), ("마찰 둘", shaped)): out[n][name] = [errors(make(e), W) for e in E]
    return out


if __name__ == "__main__":
    a, b = hand(); print(f"손계산: 다음 속도 = {b:.3f} x 속도 + {a:.3f}")
    d = table(); pick = (0, 4, 9, 19); print("시험 구간", d["n"], "개. 오차는 1, 5, 10, 20걸음 뒤 위치(cm)")
    print("진짜 규칙", [round(d["진짜 규칙"][i], 2) for i in pick])
    for n in SIZES:
        for m in ("직선", "마찰 하나", "마찰 둘"):
            e = d[n][m]; print(f"{n}판({d[n]['기록']:.0f}걸음)", m, [round(mean([x[i] for x in e]), 2) for i in pick], f"20걸음 흩어짐 {min(x[19] for x in e):.2f}~{max(x[19] for x in e):.2f}")
    print("흔들림이 20걸음 동안 만드는 차이: 젖은 곳이 있을 때 %.2f, 없앴을 때 %.2f" % (shake(exam(), cup.WET), shake(exam(), (-1, -1))))
    E = cup.collect(300, 0); f = linear(E); print("직선 식 계수", [round(c, 3) for c in f.c + f.d], "모양 고친 식", [round(c, 3) for c in shaped(E).c])
    print("구간별 한 걸음 속도 오차", [round(e, 2) for e in by_place(f, cup.collect(300, 9999))])
    for x in (20, 52): print(f"{x}cm에서 속도 3으로 미끄러짐: 진짜 {coast(truth, x, 3)[-1] - x:.1f}cm, 직선 식 {coast(f, x, 3)[-1] - x:.1f}cm")
    R = rows(cup.collect(100, 0)); L = [r for r in R if r[0] < 50]; print("모든 기록", len(R), "50cm 앞까지만", len(L))
    for name, D, deg in (("3차식, 50cm 앞까지", L, 3), ("직선 식, 모든 기록", R, 0)):
        M = committee(D, deg)
        for x in (30, 60, 80, 95): p = [m(x, 3, 0) for m in M]; print(name, f"{x}cm", [round(q, 2) for q in p], f"의견 차이 {sd(p):.2f}, 진짜 {truth(x, 3, 0)[1]:.1f}")
