import unittest
import regression as g


class T(unittest.TestCase):
    @classmethod
    def setUpClass(c): c.d = g.load(); c.t = g.table(c.d); c.m = lambda s, k: [round(g.avg(x[k]), 2) for x in c.t.values()]

    def test_hand(self):
        a, b = g.line([1, 2, 3, 4, 5], [10, 12, 11, 15, 17]); self.assertEqual((round(a, 2), round(b, 2), round(a + 6 * b, 2)), (7.9, 1.7, 18.1))
        self.assertAlmostEqual(sum(y - a - b * x for x, y in zip(range(1, 6), [10, 12, 11, 15, 17])), 0)
        a, b = g.line([1, 2, 3, 4], [20, 24, 22, 30]); self.assertAlmostEqual(b, 2.8); self.assertAlmostEqual(a + 5 * b, 31)

    def test_coupon(self):
        f = lambda X: [round(x, 6) for x in g.ols(X, [y for *_, y in g.CAFE])]
        self.assertEqual(f([[1, c] for c, _, _ in g.CAFE]), [120, 50]); self.assertEqual(f([[1, c, w] for c, w, _ in g.CAFE]), [100, 10, 80])

    def test_naive_above_one_because_of_2026(self):
        self.assertGreater(max(self.t["ml"]["naive"]), 20)  # 3월 2일 구간

    def test_october(self):
        w = g.window(self.d["series"]["calculus"]["values"], self.d["origins"][10])
        self.assertEqual([round(x) for x in w["by_day"]], [39, 125, 113, 106, 2, -191, -195]); self.assertEqual(round(w["w"][1], 1), -2.6)
        self.assertEqual({k: round(x) for k, x in w["mae"].items()}, {"line": 140, "dummy": 68, "naive": 87})

    def test_table(self):
        self.assertEqual(self.m("line"), [2.86, 1.02, 3.22, 1.29, .5, .92]); self.assertEqual(self.m("dummy"), [3.01, .93, 3.05, 1.28, .52, .97]); self.assertEqual(self.m("naive"), [2.8, .79, 2.45, 1.08, .45, .93])
        A = {k: round(g.avg([g.avg(x[k]) for x in self.t.values()]), 2) for k in ("line", "dummy", "naive")}; self.assertEqual(A, {"line": 1.63, "dummy": 1.63, "naive": 1.42})
        W = [sum(a < b for a, b in zip(x["dummy"], x["line"])) for x in self.t.values()]; self.assertEqual((W[1], W[2], W[5]), (9, 10, 1))

    def test_random_split_looks_better(self):
        A, S = g.split_gap(self.d); m = lambda q: round(g.avg([g.avg(x) for x in q.values()]), 2)
        self.assertEqual((m(A), m(S)), (1.63, 1.30)); self.assertEqual(sum(y < x for n in A for x, y in zip(A[n], S[n])), 55)
        self.assertEqual([n for n in A if g.avg(S[n]) >= g.avg(A[n])], ["ml"])


if __name__ == "__main__": unittest.main()
