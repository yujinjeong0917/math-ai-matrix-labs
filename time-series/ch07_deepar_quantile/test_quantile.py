import unittest
import quantile as q


class T(unittest.TestCase):
    def test_hand(self):
        self.assertEqual((round(q.pinball(120, 100, .9), 9), round(q.pinball(80, 100, .9), 9)), (18, 2)); d = [80, 90, 100, 110, 120]
        self.assertEqual([round(q.cost(s, d, 3, 1), 9) for s in d], [60, 38, 24, 18, 20]); self.assertEqual(q.quantile(d, .75), 110)
        # 핀볼 손실의 합이 가장 작은 값도 75% 분위수다
        self.assertEqual(min(d, key=lambda f: sum(q.pinball(y, f, .75) for y in d)), 110)

    def test_errors_use_past_only(self):
        y = [float((i * 7) % 11 + i % 7) for i in range(500)]; E = q.run(y, .3, .1, 14)[3]
        self.assertEqual([len(E[0]), len(E[13])], [365, 352])      # 14일 뒤 오차는 결과가 이미 나온 날만 센다

    def test_intervals(self):
        D, R = q.intervals(); r = lambda x: round(x, 2)
        self.assertEqual((r(q.hits(R, "same")), r(q.hits(R, "one")), r(q.width(R, "same")), r(q.width(R, "one")), round(q.loss(R, "same"), 3), round(q.loss(R, "one"), 3)), (.78, .61, 2.99, 1.86, .482, .509))
        self.assertEqual((r(q.hits(R, "same", range(7, 14))), r(q.hits(R, "one", range(7, 14))), r(q.hits(R, "same", [0]))), (.79, .60, .65))
        self.assertEqual([r(q.hits([x for x in R if x["name"] == n], "same")) for n in D["series"]], [.68, .83, .67, .74, .93, .82])
        self.assertEqual(r(q.avg([q.avg([abs(a - b) for a, b in zip(x["act"], x["point"])]) / x["scale"] for x in R])), 1.31)      # 11장 지수평활과 같다

    def test_global(self):
        f = lambda L: [round(q.avg([q.avg(v[i]) for v in q.global_vs_local(L).values()]), 2) for i in range(3)]
        self.assertEqual([f(L) for L in (28, 56, 112, 365, 730)], [[2.31, 1.46, 1.42], [1.50, 1.47, 1.42], [1.40, 1.50, 1.42], [1.39, 1.48, 1.42], [1.46, 1.44, 1.42]])
        g = q.global_vs_local(28); med = lambda i: sorted(x for v in g.values() for x in v[i]); m = lambda s: round((s[35] + s[36]) / 2, 2)
        self.assertEqual((m(med(0)), m(med(1)), round(g["korea"][0][0], 2), round(g["korea"][1][0], 2)), (.79, .78, 53.99, 1.06))
        drop = lambda i: round(q.avg([q.avg(v[i][1:] if n == "korea" else v[i]) for n, v in g.items()]), 2)      # 53.99가 나온 구간을 뺀 평균
        self.assertEqual((drop(0), drop(1)), (1.58, 1.46))
        naive = {n: round(q.avg(v[2]), 2) for n, v in g.items()}; self.assertEqual((naive["weather"], naive["ml"]), (2.80, 2.45))      # 지난주 값의 평균이 1을 넘는 까닭
