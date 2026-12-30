"""작은 RNN을 학습해 weights.json에 저장한다. 이 파일만 numpy가 필요하다: pip install numpy
모델 하나에 문장 64개씩 20,000번(문장 128만 개). 모델 6개를 나란히 학습해 몇 분 걸린다."""
import json, random
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from village import H, HERE, NODES, SEEDS, UNSEEN, sentence


def fresh(seed):
    g = np.random.default_rng(seed)
    return {"E": g.normal(size=(2 * NODES + 4, H)) * .3, "W": np.linalg.qr(g.normal(size=(H, H)))[0] * .95, "b": np.zeros(H), "O": g.normal(size=(H, 5)) * .1, "c": np.zeros(5)}


def batch(S):
    T = max(len(m) for *_, m in S) + 2; X, Y, M = np.zeros((len(S), T), int), np.zeros((len(S), T), int), np.zeros((len(S), T))
    for i, (s, g, m) in enumerate(S):
        X[i, :2] = s, NODES + g; X[i, 2:2 + len(m)] = [2 * NODES + d for d in m]; Y[i, 1:2 + len(m)] = m + [4]; M[i, 1:2 + len(m)] = 1
    return X, Y, M


def grads(p, X, Y, M):
    hs = [np.zeros((len(X), H))]; r = np.arange(len(X)); g = {k: np.zeros_like(v) for k, v in p.items()}; back = 0
    for t in range(X.shape[1]): hs.append(np.tanh(p["E"][X[:, t]] + hs[-1] @ p["W"] + p["b"]))
    for t in range(X.shape[1] - 1, -1, -1):
        h = hs[t + 1]; z = h @ p["O"] + p["c"]; q = np.exp(z - z.max(1, keepdims=True)); q /= q.sum(1, keepdims=True); q[r, Y[:, t]] -= 1; q *= M[:, t][:, None] / M.sum()
        g["O"] += h.T @ q; g["c"] += q.sum(0); a = (back + q @ p["O"].T) * (1 - h * h); np.add.at(g["E"], X[:, t], a); g["W"] += hs[t].T @ a; g["b"] += a.sum(0); back = a @ p["W"].T
    return g


def train(kind, seed, steps=20000, lr=.003):
    p = fresh(seed); rng = random.Random(seed); m = {k: np.zeros_like(v) for k, v in p.items()}; v = {k: np.zeros_like(x) for k, x in p.items()}; skip = set(UNSEEN)
    for i in range(1, steps + 1 if kind != "none" else 1):
        g = grads(p, *batch([sentence(kind, rng, skip) for _ in range(64)])); c = min(1, 1 / np.sqrt(sum((x ** 2).sum() for x in g.values()))); a = lr * (1 if i < steps * .7 else .2)
        for k in p: m[k] = .9 * m[k] + .1 * c * g[k]; v[k] = .999 * v[k] + .001 * (c * g[k]) ** 2; p[k] -= a * m[k] / (1 - .9 ** i) / (np.sqrt(v[k] / (1 - .999 ** i)) + 1e-8)
    return {k: np.round(x, 3).tolist() for k, x in p.items()}


if __name__ == "__main__":
    with ProcessPoolExecutor() as ex:
        J = {f"{k}|{s}": ex.submit(train, k, s) for k in ("none", "short", "walk") for s in range(SEEDS)}
        (HERE / "weights.json").write_text(json.dumps({k: j.result() for k, j in J.items()}, separators=(",", ":")))
