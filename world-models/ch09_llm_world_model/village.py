"""9장. 길 문장만 읽은 작은 언어 모델 안에 마을 지도가 있을까? 채점은 표준 라이브러리만 쓴다.
마을은 5x5 교차로, 길은 28개. 문장은 [출발지][목적지] 뒤에 동서남북이 이어지고 [끝]으로 닫힌다. 지나는 교차로 이름은 적지 않는다."""
import json, math, random, sys
from pathlib import Path
HERE = Path(__file__).parent; N, NODES, END, H = 5, 25, 4, 64
NAMES, MOVE = "북남서동", ((-1, 0), (1, 0), (0, -1), (0, 1))
dot = getattr(math, "sumprod", None) or (lambda a, b: sum(x * y for x, y in zip(a, b)))


def build(seed=3, cut=12):
    """길 40개 가운데 마을이 끊기지 않게 12개를 없앤다. (교차로별 네 방향의 도착지(-1은 막힘), 길의 길이)"""
    rng = random.Random(seed)
    roads = [((a, b), (a + 1, b)) for a in range(N - 1) for b in range(N)] + [((a, b), (a, b + 1)) for a in range(N) for b in range(N - 1)]; keep = list(roads); rng.shuffle(roads)
    def joined(K):
        seen, todo = {(0, 0)}, [(0, 0)]
        while todo:
            u = todo.pop()
            for q in [y for x, y in K if x == u] + [x for x, y in K if y == u]:
                if q not in seen: seen.add(q); todo.append(q)
        return len(seen) == NODES
    for e in roads:
        rest = [r for r in keep if r != e]
        if len(roads) - len(keep) < cut and joined(rest): keep = rest
    go = [[-1] * 4 for _ in range(NODES)]
    for a in range(N):
        for b in range(N):
            for d, (i, j) in enumerate(MOVE):
                q = (a + i, b + j)
                if ((a, b), q) in keep or (q, (a, b)) in keep: go[a * N + b][d] = q[0] * N + q[1]
    return go, [[1 + 0.2 * rng.random() for _ in range(4)] for _ in range(NODES)]


GO, LEN = build(); LEGAL = [[d for d in range(4) if GO[u][d] >= 0] for u in range(NODES)]


def shortest():
    """(교차로, 목적지) -> 최단 경로의 다음 방향"""
    best = {}
    for g in range(NODES):
        D = [1e9] * NODES; D[g] = 0
        for _ in range(NODES):
            for u in range(NODES):
                for d in LEGAL[u]: D[u] = min(D[u], D[GO[u][d]] + LEN[u][d])
        for u in range(NODES):
            if u != g: best[u, g] = min((D[GO[u][d]] + LEN[u][d], d) for d in LEGAL[u])[1]
    return best


BEST = shortest(); PAIRS = [(a, b) for a in range(NODES) for b in range(NODES) if a != b]; random.Random(9).shuffle(PAIRS); UNSEEN = PAIRS[:120]   # 학습에서 뺀 출발지와 목적지


def sentence(kind, rng, skip=()):
    """kind: short(최단 경로) 또는 walk(무작위 걷기, 1~15걸음 뒤 멈춘 곳이 목적지)"""
    while True:
        s = u = rng.randrange(NODES); mv = []
        if kind == "short":
            g = rng.randrange(NODES)
            if g == s or (s, g) in skip: continue
            while u != g: mv.append(BEST[u, g]); u = GO[u][mv[-1]]
        else:
            for _ in range(rng.randint(1, 15)): mv.append(rng.choice(LEGAL[u])); u = GO[u][mv[-1]]
            g = u
            if g == s or (s, g) in skip: continue
        return s, g, mv


class Net:
    """작은 순환 신경망(RNN). 토큰을 하나 읽을 때마다 숫자 64개(은닉 상태)를 고치고 다음 토큰의 점수를 낸다."""
    def __init__(s, w): s.E, s.W, s.b, s.O, s.c = w["E"], list(zip(*w["W"])), w["b"], list(zip(*w["O"])), w["c"]
    def step(s, h, tok): e = s.E[tok]; return [math.tanh(e[i] + dot(h, s.W[i]) + s.b[i]) for i in range(H)]
    def start(s, a, g): return s.step(s.step([0.0] * H, a), NODES + g)
    def move(s, h, d): return s.step(h, 2 * NODES + d)
    def score(s, h): return [dot(h, o) + c for o, c in zip(s.O, s.c)]


def drive(net, pairs, p, seed=1, limit=40, log=None):
    """모델이 고른 길로 가되, 교차로마다 확률 p로 다른 길로 보낸다(돌아간 방향은 모델에게 알려 준다). 목적지에서 [끝]을 말한 비율. log에는 (도착했는지, 걸음 수)를 남긴다."""
    rng = random.Random(seed); ok = 0
    for a, g in pairs:
        h, u, good, t = net.start(a, g), a, False, 0
        for t in range(limit):
            z = net.score(h); d = z.index(max(z))
            if d == END: good = u == g; break
            if GO[u][d] < 0: break                                            # 없는 길로 가려 했다
            if rng.random() < p:
                other = [e for e in LEGAL[u] if e != d]
                if other: d = rng.choice(other)
            u = GO[u][d]; h = net.move(h, d)
        ok += good
        if log is not None: log.append((good, t))
    return ok / len(pairs)


def late(p=0.5):
    """무작위 걷기 모델의 실패 가운데 학습 문장의 최대 길이인 15걸음을 채운 뒤에 생긴 비율"""
    log = []
    for s in range(SEEDS): drive(load("walk", s), PAIRS[120:420], p, log=log)
    bad = [t for good, t in log if not good]; return sum(t >= 15 for t in bad) / len(bad)


def states(net, n, seed, kind="walk"):
    """무작위로 걷는 동안의 (은닉 상태, 지금 교차로)"""
    rng = random.Random(seed); out = []
    for _ in range(n):
        s, g, mv = sentence(kind, rng); h, u = net.start(s, g), s
        for d in mv: u = GO[u][d]; h = net.move(h, d); out.append((h, u))
    return out


def probe(net, n=700, seed=5, kind="walk"):
    """선형 프로브: 은닉 상태 -> 교차로 25곳의 점수(최소제곱). 다른 문장에서 맞힌 비율"""
    A = states(net, n, seed, kind); cols = [list(c) for c in zip(*(h + [1.0] for h, _ in A))]; m = H + 1
    M = [[dot(a, b) + (0.0001 * len(A) if i == j else 0) for j, b in enumerate(cols)] + [sum(v for v, (_, u) in zip(a, A) if u == k) for k in range(NODES)] for i, a in enumerate(cols)]
    for i in range(m):
        p = max(range(i, m), key=lambda r: abs(M[r][i])); M[i], M[p] = M[p], M[i]; d = M[i][i]; M[i] = [v / d for v in M[i]]
        for r in range(m):
            if r != i: c = M[r][i]; M[r] = [x - c * y for x, y in zip(M[r], M[i])]
    W = list(zip(*[r[m:] for r in M])); T = states(net, n // 2, seed + 100, kind)
    return sum(max(range(NODES), key=lambda k: dot(h + [1.0], W[k])) == u for h, u in T) / len(T), A


def softmax(z): t = max(z); e = [math.exp(v - t) for v in z]; return [v / sum(e) for v in e]


def roads(net, A):
    """교차로마다 네 방향을 고를 확률의 평균. 없는 길에 확률을 주면 머릿속 지도에 가짜 길이 있는 셈"""
    P = [[0.0] * 4 for _ in range(NODES)]; n = [0] * NODES
    for h, u in A:
        n[u] += 1
        for d, v in enumerate(softmax(net.score(h)[:4])): P[u][d] += v
    return [[v / max(1, k) for v in p] for p, k in zip(P, n)]


def fake(P): return sum(P[u][d] > 0.1 for u in range(NODES) for d in range(4) if d not in LEGAL[u])   # 막힌 방향 44칸 가운데 평균 확률이 10%를 넘는 칸


def swap(net, A, seed=7):
    """은닉 상태에 (다른 교차로의 평균 - 지금 교차로의 평균)을 더한다. 그 교차로에 있는 길을 고를 확률: (바꾸기 전, 바꾼 뒤)"""
    rng = random.Random(seed); S = [[0.0] * H for _ in range(NODES)]; n = [0] * NODES
    for h, u in A: n[u] += 1; S[u] = [a + b for a, b in zip(S[u], h)]
    C = [[v / max(1, k) for v in s] for s, k in zip(S, n)]; before = after = k = 0
    for h, u in A[:2000]:
        v = rng.randrange(NODES)
        if v == u: continue
        on = lambda q: sum(softmax(net.score(q)[:4])[d] for d in LEGAL[v]); k += 1
        before += on(h); after += on([a + b - c for a, b, c in zip(h, C[v], C[u])])
    return before / k, after / k


def ngram(n=4, train=20000, test=2000):
    """바로 앞 n-1개 방향만 보는 n-gram. (가장 자주 이어진 방향이 실제로 있는 길인 비율, 아무 방향이나 고를 때의 비율, 둘째 걸음부터 '방금 온 길로 되돌아가기'를 고른 비율)"""
    rng = random.Random(0); C = {}; ok = tot = any_ = back = later = 0
    for i in range(train + test):
        s, g, mv = sentence("walk", rng, UNSEEN); u = s
        for t, d in enumerate(mv):
            key = tuple(mv[max(0, t - n + 1):t])
            if i < train: C.setdefault(key, [0] * 4)[d] += 1
            else: c = C.get(key, [1, 0, 0, 0]); b = c.index(max(c)); ok += b in LEGAL[u]; later += t > 0; back += t > 0 and b == mv[t - 1] ^ 1; any_ += len(LEGAL[u]) / 4; tot += 1
            u = GO[u][d]
    return ok / tot, any_ / tot, back / later


def next_legal(net, n=300, seed=11):
    """무작위로 걷는 문장에서 가장 높은 점수를 준 방향이 실제로 있는 길인 비율"""
    A = states(net, n, seed); return sum(max(range(4), key=lambda d: net.score(h)[d]) in LEGAL[u] for h, u in A) / len(A)


KINDS, SEEDS, DETOUR = ("none", "short", "walk"), 3, (0, 0.05, 0.1, 0.25, 0.5)
def load(kind, seed): return Net(json.loads((HERE / "weights.json").read_text())[f"{kind}|{seed}"])


def measure(kind, seed):
    net = load(kind, seed); acc, A = probe(net); r = dict(probe=acc, probe_short=probe(net, kind="short")[0], roads=roads(net, A), swap=swap(net, A), legal=next_legal(net))
    if kind != "none": r["known"] = [drive(net, PAIRS[120:420], p) for p in DETOUR]; r["unseen"] = [drive(net, UNSEEN, p) for p in DETOUR]
    return r


if __name__ == "__main__":
    f = HERE / "results.json"
    if "--run" in sys.argv:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor() as ex:
            J = {f"{k}|{s}": ex.submit(measure, k, s) for k in KINDS for s in range(SEEDS)}; g, w = ex.submit(ngram), ex.submit(late); f.write_text(json.dumps({"ngram": g.result(), "late": w.result(), **{k: v.result() for k, v in J.items()}}))
    R = json.loads(f.read_text()); avg = lambda k, q: sum(q(R[f"{k}|{s}"]) for s in range(SEEDS)) / SEEDS
    print("마을 지도(교차로마다 갈 수 있는 방향)")
    for a in range(N): print("  ", " ".join("".join(NAMES[d] if d in LEGAL[a * N + b] else "." for d in range(4)) for b in range(N)))
    print("길 수", sum(map(len, LEGAL)) // 2, "| 최단 경로 문장 예", *(lambda s: (s[0], s[1], "".join(NAMES[d] for d in s[2])))(sentence("short", random.Random(4))))
    print("다음 방향이 실제로 있는 길인 비율: 아무 방향", round(R["ngram"][1], 3), "4-gram", round(R["ngram"][0], 3), *(f"{k} {avg(k, lambda r: r['legal']):.3f}" for k in KINDS))
    print("4-gram이 둘째 걸음부터 되돌아가는 방향을 고른 비율", round(R["ngram"][2], 3))
    for k in ("short", "walk"):
        for part in ("known", "unseen"): print(k.ljust(6), part.ljust(7), "우회 비율별 도착", *(f"{p}: {avg(k, lambda r: r[part][i]):.2f}" for i, p in enumerate(DETOUR)))
    print("walk의 우회 50% 실패 가운데 15걸음을 채운 뒤에 생긴 비율", round(R["late"], 3))
    for k in KINDS: print(k.ljust(6), f"막힌 방향 44칸 가운데 확률 10%를 넘게 준 칸 {avg(k, lambda r: fake(r['roads'])):.1f}", f"| 프로브로 교차로 맞히기 {avg(k, lambda r: r['probe']):.3f} (최단 경로 문장에서는 {avg(k, lambda r: r['probe_short']):.3f})", f"| 상태를 다른 교차로로 바꾸면 그곳의 길을 고를 확률 {avg(k, lambda r: r['swap'][0]):.3f} -> {avg(k, lambda r: r['swap'][1]):.3f}")
