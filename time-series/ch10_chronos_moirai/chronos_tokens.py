"""10장. 첫 Chronos가 숫자를 토큰으로 바꾸는 방법, 패치 수, any-variate attention의 짝 수. 표준 라이브러리만 쓴다."""
import json, math
from pathlib import Path
HERE = Path(__file__).parent
BINS, SPECIAL, LIMIT = 4094, 2, 15.0          # 논문: 구간 4,094개 + PAD, EOS = 어휘 4,096개
STEP = 2 * LIMIT / (BINS - 1)                 # 이웃한 대푯값 사이 간격
avg = lambda v: sum(v) / len(v)


def mean_scale(v): return avg([abs(x) for x in v])
def to_bin(x, s): return min(BINS - 1, max(0, math.floor((x / s + LIMIT) / STEP + .5)))
def from_bin(k, s): return (k * STEP - LIMIT) * s
def encode(v):
    s = mean_scale(v); return s, [to_bin(x, s) for x in v]
def tokens(n, patch=1): return math.ceil(n / patch)
def pairs(n, patch=1, variates=1): return (tokens(n, patch) * variates) ** 2


def load():
    d = json.loads((HERE / "series.json").read_text()); return d, json.loads((HERE / "predictions.json").read_text())


def context(d, name, i=10, L=512):
    """i번째 시작일(기본 2026-10-12) 바로 앞 L일. 첫 Chronos의 최대 컨텍스트가 512다."""
    o = d["origins"][i]; return d["series"][name]["values"][o - L:o]


def summary(v):
    s, k = encode(v); err = avg([abs(x - from_bin(b, s)) for x, b in zip(v, k)])
    return dict(scale=s, step=STEP * s, values=len(set(v)), bins=len(set(k)), err=err, daily=avg([abs(a - b) for a, b in zip(v[1:], v)]))


def coverage(P, d, model="chronos-2"):
    H = d["horizon"]; hit = []
    for n, x in d["series"].items():
        for o in d["origins"]:
            q = P["models"][model][f"{n}|{o}"]; hit += [a <= y <= b for a, y, b in zip(q[0], x["values"][o:o + H], q[8])]
    return avg(hit)


if __name__ == "__main__":
    v = [100, 120, 140, 160, 180]; s, k = encode(v)
    print("간격", round(STEP, 5), "어휘", BINS + SPECIAL); print("평균 절댓값", s, "나눈 값", [round(x / s, 3) for x in v], "구간 번호", k, "되돌린 값", [round(from_bin(b, s), 1) for b in k])
    print("원래 단위 간격", round(STEP * s, 2), "140.0과 140.4의 번호", to_bin(140, s), to_bin(140.4, s), "141.0은", to_bin(141, s))
    d, P = load()
    for n in d["series"]: print(n.ljust(12), {a: round(b, 2) for a, b in summary(context(d, n)).items()})
    c = context(d, "seoul_temp"); kel = [round(x + 273.15, 2) for x in c]; print("켈빈".ljust(10), {a: round(b, 2) for a, b in summary(kel).items()})
    w = context(d, "calculus"); s, k = encode(w); same = {}
    for x, b in zip(w, k): same.setdefault(b, set()).add(x)
    big = max(same.items(), key=lambda t: len(t[1])); print("Calculus에서 한 번호에 모인 값", big[0], sorted(big[1]), "두 값 이상 모인 번호", sum(len(x) > 1 for x in same.values()))
    print("서울 마지막 14일 섭씨", c[-14:], "번호", encode(c)[1][-14:]); print("켈빈 번호", encode(kel)[1][-14:], "되돌린 섭씨", [round(from_bin(b, encode(kel)[0]) - 273.15, 1) for b in encode(kel)[1][-14:]])
    m = context(d, "ml", 3); s, k = encode(m); i = m.index(max(m)); print("ML 최댓값", max(m), "평균 절댓값", round(s), "배수", round(max(m) / s, 1), "잘림", k[i] == BINS - 1, "상한", round(15 * s))
    for L in (512, 730): print(L, "일 토큰", tokens(L), "->", tokens(L, 16), "짝", pairs(L), "->", pairs(L, 16), "여섯 변량", tokens(L, 16) * 6, pairs(L, 16, 6))
    print("Chronos-2 80% 구간 적중", round(coverage(P, d), 3))
