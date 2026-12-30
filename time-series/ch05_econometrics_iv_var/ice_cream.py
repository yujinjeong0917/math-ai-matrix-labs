"""5장. 진짜 탄력성을 아는 가상 아이스크림 가게로 내생성, 2SLS, 약한 도구, 그레인저 인과를 실험한다. 표준 라이브러리만 쓴다."""
import math, random
from operator import mul
TRUE, N = -1.5, 1000                    # 진짜 가격 탄력성, 날 수
avg = lambda v: sum(v) / len(v)
dot = lambda a, b: sum(map(mul, a, b))


def solve(a, b):
    n = len(b); a = [r[:] + [v] for r, v in zip(a, b)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(a[r][i])); a[i], a[p] = a[p], a[i]
        for r in range(n):
            if r != i: f = a[r][i] / a[i][i]; a[r] = [x - f * z for x, z in zip(a[r], a[i])]
    return [a[i][n] / a[i][i] for i in range(n)]


def ols(y, *xs):
    """상수를 넣은 최소제곱. [상수, 기울기...]"""
    X = [[1.0] * len(y), *xs]
    return solve([[dot(p, q) for q in X] for p in X], [dot(p, y) for p in X])


def days(n=N, seed=5, pass_through=.6, heat_to_milk=0.0, random_price=False):
    """하루치 가상 데이터. 값은 모두 평소와의 로그 차이(0.1이면 약 10% 높음).
    milk 우유 원가, heat 기록된 더위, crowd 기록되지 않는 수요(축제, 단체 손님)."""
    R = random.Random(seed); g = R.gauss; D = dict(milk=[], heat=[], crowd=[], price=[], sales=[])
    for _ in range(n):
        heat, crowd = g(0, 1), g(0, 1); milk = g(0, .15) + heat_to_milk * heat
        price = g(0, .138) if random_price else pass_through * milk + .08 * heat + .06 * crowd + g(0, .03)
        sales = TRUE * price + .30 * heat + .20 * crowd + g(0, .1)
        for k, v in zip(D, (milk, heat, crowd, price, sales)): D[k].append(v)
    return D


def two_stage(y, x, z):
    """2SLS. 1단계 x를 z로 예측, 2단계 y를 예측한 x로 회귀. (상수, 기울기, 1단계 기울기, 1단계 F)"""
    a0, a1 = ols(x, z); hat = [a0 + a1 * v for v in z]; b0, b1 = ols(y, hat)
    n = len(x); mz = avg(z); s2 = sum((p - q) ** 2 for p, q in zip(x, hat)) / (n - 2)
    return b0, b1, a1, a1 ** 2 * sum((v - mz) ** 2 for v in z) / s2


def rmse(D, line): return math.sqrt(avg([(q - line[0] - line[1] * p) ** 2 for p, q in zip(D["price"], D["sales"])]))


def repeat(times=300, **k):
    out = [two_stage(D["sales"], D["price"], D["milk"]) for D in (days(seed=100 + s, **k) for s in range(times))]
    b = sorted(r[1] for r in out); F = sorted(r[3] for r in out)
    return b[times // 10], b[times // 2], b[times * 9 // 10], F[times // 2]


def repeat_ols(times=300, heat=False):
    """더위를 넣거나 뺀 단순 회귀의 가격 기울기 300개 가운데 10%, 중앙, 90%"""
    b = sorted(ols(D["sales"], D["price"], *([D["heat"]] if heat else []))[1] for D in (days(seed=100 + s) for s in range(times)))
    return b[times // 10], b[times // 2], b[times * 9 // 10]


# ---- 두 변수 VAR(1)과 그레인저 인과 ----
def var_step(sales, search): return 20 + .6 * sales + .5 * search, 10 + .1 * sales + .5 * search


def leading(n=2000, seed=9, push=None):
    """내일 날씨가 오늘 검색량과 내일 판매를 함께 움직인다. push는 검색량을 억지로 더한 값(판매 식에는 없다)."""
    R = random.Random(seed); w = [R.gauss(0, 1)]
    for _ in range(n): w.append(.7 * w[-1] + R.gauss(0, 1))
    P = random.Random(seed + 1); pushed = [P.random() < .5 if push else False for _ in range(n)]
    search = [w[t + 1] + R.gauss(0, .3) + (push or 0) * pushed[t] for t in range(n)]
    sales = [100 + 8 * w[t] + R.gauss(0, 4) for t in range(n)]
    return search, sales, pushed


def granger(search, sales):
    """앞 절반으로 맞춘 두 회귀가 뒤 절반에서 내는 RMSE: (어제 판매만, 어제 검색량도)"""
    y, a, b = sales[1:], sales[:-1], search[:-1]; h = len(y) // 2
    w1, w2 = ols(y[:h], a[:h]), ols(y[:h], a[:h], b[:h])
    r = lambda f: math.sqrt(avg([(y[t] - f(t)) ** 2 for t in range(h, len(y))]))
    return r(lambda t: w1[0] + w1[1] * a[t]), r(lambda t: w2[0] + w2[1] * a[t] + w2[2] * b[t]), w2


# ---- 공적분 ----
def coint(n=1000, seed=3):
    """milk는 랜덤워크, ice는 2*milk 근처로 되돌아오는 값, other는 따로 걷는 랜덤워크"""
    R = random.Random(seed); milk, other, gap = [100.0], [200.0], [0.0]
    for _ in range(n - 1): milk.append(milk[-1] + R.gauss(0, 1)); other.append(other[-1] + R.gauss(0, 2)); gap.append(.5 * gap[-1] + R.gauss(0, 1))
    return milk, [2 * m + g for m, g in zip(milk, gap)], other


span = lambda v: max(v) - min(v)

if __name__ == "__main__":
    print("손계산: 비싼 날 대 싼 날", round(.10 / .20, 2), " 우유가 비싼 날 대 싼 날", round(-.15 / .10, 2))
    D = days(); p, q = D["price"], D["sales"]; naive = ols(q, p); ctrl = ols(q, p, D["heat"]); full = ols(q, p, D["heat"], D["crowd"]); iv = two_stage(q, p, D["milk"])
    print("판매 ~ 가격", round(naive[1], 2), "| 더위 추가", round(ctrl[1], 2), "| 숨은 수요까지 추가", round(full[1], 2), "| 2SLS", round(iv[1], 2), "| 진짜", TRUE)
    print("1단계 기울기", round(iv[2], 2), "F", round(iv[3]))
    print("300번 반복 10%, 중앙, 90%: 판매 ~ 가격", [round(x, 2) for x in repeat_ols()], "더위 추가", [round(x, 2) for x in repeat_ols(heat=True)])
    print("도구가 셀 때 300번: 10%, 중앙, 90%, F 중앙", [round(x, 2) for x in repeat()])
    print("도구가 약할 때(전달률 0.02)", [round(x, 2) for x in repeat(pass_through=.02)])
    print("우유값도 더위에 오를 때", [round(x, 2) for x in repeat(heat_to_milk=.05)])
    same, rnd = days(seed=77), days(seed=78, random_price=True)
    print("새 날의 RMSE: 평소처럼 매긴 가격 OLS", round(rmse(same, naive), 3), "2SLS", round(rmse(same, iv), 3), "| 무작위 가격 OLS", round(rmse(rnd, naive), 3), "2SLS", round(rmse(rnd, iv), 3))
    print("VAR 한 걸음", var_step(120, 40), "두 걸음", [round(x, 1) for x in var_step(*var_step(120, 40))], "Sims 계수", 6 * 6 * 4)
    a, b, w = granger(*leading()[:2]); print("그레인저: 어제 판매만", round(a, 2), "검색량 추가", round(b, 2), "계수", [round(x, 2) for x in w])
    s, y, on = leading(push=2.0); print("검색량을 억지로 올린 다음 날 판매", round(avg([y[t + 1] for t in range(len(y) - 1) if on[t]]), 2), "안 올린 다음 날", round(avg([y[t + 1] for t in range(len(y) - 1) if not on[t]]), 2))
    m, i, o = coint(); print("움직인 폭: 우유", round(span(m), 1), "아이스크림", round(span(i), 1), "| 아이스크림-2*우유", round(span([a - 2 * b for a, b in zip(i, m)]), 1), "따로 걷는 값-2*우유", round(span([a - 2 * b for a, b in zip(o, m)]), 1))
