import random, unittest
import dream as d


class T(unittest.TestCase):
    def test_compression(self):
        v, base, e = d.v_errors(); self.assertEqual((round(base, 2), round(e[1], 2), round(e[3], 2), round(e[7], 3)), (0.32, 0.21, 0.11, 0.025))

    def test_mixture(self):
        xs = d.release(); (a, m1, s1), (b, m2, s2) = d.fit_mixture(xs)
        self.assertEqual([round(q, 1) for q in (d.avg(xs), m1, m2)], [57.4, 53.3, 62.3]); self.assertEqual((round(a, 2), round(b, 2), round(s1, 2), round(s2, 2)), (0.55, 0.45, 0.78, 0.85))
        self.assertEqual(sum(abs(x - d.avg(xs)) < 1 for x in xs), 0)

    def test_temperature_by_hand(self):
        f = lambda t: d.tempered([0.25, 0.75], t)[0]
        self.assertEqual((round(f(0.5), 3), round(f(1), 3), round(f(2), 2)), (0.1, 0.25, 0.37)); self.assertAlmostEqual(f(0.1), 1 / 59050, 9)

    def test_rare_cell(self):
        p, _, n = d.Dream(d.cup.collect(d.EPISODES, 0)).seen[(19, 0)]; self.assertEqual((p, n), (0.25, 1))

    def test_recompute_two(self):
        J = d.runs()
        for s, t in ((0, 0.1), (3, 0.5)):
            r = d.one(s, t); self.assertAlmostEqual(r["real"], J[f"{t}|{s}"]["real"], 6); self.assertAlmostEqual(r["dream"], J[f"{t}|{s}"]["dream"], 6)

    def test_half_count(self):
        S = d.summary(d.runs()); self.assertEqual([round(S[f"half0.1,{t}"]["real"][0]) for t in (0.5, 1.0, 1.5)], [79, 87, 75])
        self.assertEqual((round(0.5 / 11, 3), round(1 - (1 - 0.5 / 11) ** 40, 2)), (0.045, 0.84)); self.assertEqual(round(d.avg([x < 58 for x in d.release(20000, seed=1)]), 2), 0.51)

    def test_page_numbers(self):
        J = d.runs(); S = d.summary(J); r = lambda t, k: tuple(round(x) for x in S[t][k])
        self.assertEqual([r(t, "dream")[0] for t in ("0.1", "0.25", "0.5", "1.0", "1.5")], [113, 95, 78, 16, 0])
        self.assertEqual([r(t, "real") for t in ("0.1", "0.25", "0.5", "1.0", "1.5", "2.0")], [(21, 36), (61, 42), (86, 10), (72, 21), (14, 17), (11, 20)])
        self.assertEqual((r("None", "real"), r("random", "real")), ((95, 3), (17, 3)))
        self.assertEqual((sum(J[f"0.1|{s}"]["dream"] > 100 for s in range(20)), sum(J[f"0.1|{s}"]["fall"] > 0.5 for s in range(20))), (13, 15))
        self.assertEqual((round(S["0.1"]["fall"][0], 2), round(S["0.5"]["fall"][0], 2), S["1.0"]["fall"][0]), (0.77, 0.04, 0))


if __name__ == "__main__": unittest.main()
