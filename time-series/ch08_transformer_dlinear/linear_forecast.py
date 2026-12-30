"""8장. 과거 L개로 다음 H개를 한 번에 예측하는 선형 모델(최소제곱)과, 어텐션이 순서를 모른다는 작은 계산. 표준 라이브러리만 쓴다."""
import json, math, random
from pathlib import Path
HERE = Path(__file__).parent; M = 7; LS = (7, 14, 28, 56)
avg = lambda v: sum(v) / len(v)


def solve(A, B):
    """A X = B. B의 열이 여러 개여도 한 번에 푼다(부분 피벗 가우스 소거)."""
    n = len(A); a = [A[i][:] + B[i][:] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(a[r][i])); a[i], a[p] = a[p], a[i]; t = a[i]
        for r in range(i + 1, n):
            f = a[r][i] / t[i]
            if f:
                w = a[r]; a[r] = w[:i] + [x - f * z for x, z in zip(w[i:], t[i:])]
    X = [None] * n
    for i in range(n - 1, -1, -1):
        row = a[i][n:]
        for j in range(i + 1, n):
            c = a[i][j]; row = [x - c * z for x, z in zip(row, X[j])]
        X[i] = [x / a[i][i] for x in row]
    return X


def fit(y, L, H, ridge=1e-3):
    """y 안에서만 (과거 L개, 다음 H개) 짝을 만든다. 마지막 짝의 정답도 y의 끝을 넘지 않는다.
    크기는 y의 평균과 표준편차로 맞춘다. 돌려주는 W[i][h]의 i=0은 절편, i=1은 가장 오래된 날."""
    mu = avg(y); sd = math.sqrt(avg([(v - mu) ** 2 for v in y])) or 1; z = [(v - mu) / sd for v in y]
    n = len(y) - L - H + 1; k = L + H
    # C[i][j] = 모든 짝에서 창의 i번째 값과 j번째 값의 곱의 합. 한 칸 밀면 하나 더하고 하나 빼면 된다.
    C = [[0.0] * k for _ in range(k)]
    for j in range(k):
        s = sum(z[t] * z[t + j] for t in range(n)); C[0][j] = s
        for i in range(1, k - j):
            s += z[n + i - 1] * z[n + i - 1 + j] - z[i - 1] * z[i - 1 + j]; C[i][i + j] = s
    m = [sum(z[i:i + n]) for i in range(k)]
    A = [[float(n)] + m[:L]] + [[m[i]] + [C[min(i, j)][max(i, j)] + (ridge * n if i == j else 0) for j in range(L)] for i in range(L)]
    B = [m[L:]] + [C[i][L:] for i in range(L)]
    return mu, sd, solve(A, B)


def predict(model, past):
    mu, sd, W = model; x = [1.0] + [(v - mu) / sd for v in past]
    return [mu + sd * sum(a * w[h] for a, w in zip(x, W)) for h in range(len(W[0]))]


def moving_average(x, k):
    """DLinear의 추세. 양 끝은 끝값을 이어 붙여 길이를 지킨다."""
    p = (k - 1) // 2; e = [x[0]] * p + x + [x[-1]] * p; return [avg(e[i:i + k]) for i in range(len(x))]


def attend(past, q, pos=None):
    """질문 q가 과거 값들을 섞는다. 점수는 두 수의 곱, 위치를 주면 값에 위치 번호를 더한다. (가중치, 출력)"""
    key = [v + (pos[i] if pos else 0) for i, v in enumerate(past)]; e = [math.exp(q * x) for x in key]; s = sum(e)
    w = [x / s for x in e]; return w, sum(a * b for a, b in zip(w, past))


def naive(y, h): return [y[len(y) - M + i % M] for i in range(h)]
def scale(y): return sum(abs(y[t] - y[t - M]) for t in range(M, len(y))) / (len(y) - M)
def mase(act, f, q): return avg([abs(a - b) for a, b in zip(act, f)]) / q


def table(shuffle_L=28):
    """11장과 같은 시작일 12개, 과거 730일, 예측 14일. 섞기는 시험 때 넣는 과거의 순서만 바꾼다."""
    d = json.loads((HERE / "series.json").read_text()); H, C = d["horizon"], d["context"]; r = random.Random(8)
    out = {k: {} for k in ("naive", *LS, "shuffled")}; W = {}
    for n, x in d["series"].items():
        for o in d["origins"]:
            y, act = x["values"][o - C:o], x["values"][o:o + H]; q = scale(y); put = lambda k, f: out[k].setdefault(n, []).append(mase(act, f, q))
            put("naive", naive(y, H))
            for L in LS:
                m = fit(y, L, H); put(L, predict(m, y[-L:])); W[L, n, o] = m
            p = y[-shuffle_L:]; r.shuffle(p); put("shuffled", predict(W[shuffle_L, n, o], p))
    return d, out, W


if __name__ == "__main__":
    past = [1, 0, 2]; w, o = attend(past, 1); print("어텐션", [round(x, 2) for x in w], round(o, 2)); w, o = attend([2, 0, 1], 1); print("순서를 바꾸면", [round(x, 2) for x in w], round(o, 2))
    for p in (past, [2, 0, 1]): w, o = attend(p, 1, [0, .5, 1]); print("위치를 더하면", p, [round(x, 2) for x in w], round(o, 2))
    print("선형 0.2, 0.3, 0.5:", .2 * 1 + .3 * 0 + .5 * 2, .2 * 2 + .3 * 0 + .5 * 1)
    x = [10, 12, 20, 14, 14]; t = moving_average(x, 3); print("이동평균 3", [round(v, 2) for v in t], "나머지", [round(a - b, 2) for a, b in zip(x, t)])
    d, res, W = table(); S = list(d["series"]); print("방법".ljust(10), *[n.rjust(12) for n in S], "평균")
    for k, v in res.items(): print(str(k).ljust(10), *[f"{avg(v[n]):12.3f}" for n in S], f"{avg([avg(v[n]) for n in S]):.3f}", "기준선보다 나은 구간", sum(a < b for n in S for a, b in zip(v[n], res["naive"][n])))
    ex = lambda k: avg([avg([x for i, x in enumerate(v) if (n, i) != ("ml", 3)]) for n, v in res[k].items()]); print("ML 3월 30일 구간을 빼면", {k: round(ex(k), 3) for k in ("naive", 14, 28)})
    c = W[28, "calculus", d["origins"][10]][2]; w = [round(c[i][0], 2) for i in range(1, 29)]; print("Calculus, 내일(1일 뒤)의 계수, 오래된 날부터", w)
    w = [round(c[i][6], 2) for i in range(1, 29)]; print("7일 뒤", w)
