import unittest
from compare import *

r2 = lambda v: [round(x, 2) for x in v]


class T(unittest.TestCase):
    @classmethod
    def setUpClass(c): c.W = exam(); c.E = cup.collect(300, 0)

    def test_hand(self):
        a, b = hand(); self.assertEqual((round(a, 3), round(b, 3)), (-0.625, 1.0))
        self.assertEqual([round(coast(truth, x, 3)[-1] - x, 1) for x in (20, 52)], [4.2, 20.4])
        self.assertEqual([round(coast(linear(self.E), x, 3)[-1] - x, 1) for x in (20, 52)], [16.4, 16.4])

    def test_error_grows(self):
        pick = lambda e: r2(e[i] for i in (0, 4, 9, 19)); self.assertEqual(len(self.W), 1606)
        self.assertEqual(pick(errors(truth, self.W)), [0.16, 0.38, 0.61, 1.15])
        E = [cup.collect(80, s) for s in range(SEEDS)]
        for make, want in ((linear, [0.35, 2.43, 4.94, 8.44]), (lambda e: shaped(e, False), [0.24, 1.49, 2.96, 4.95]), (shaped, [0.16, 0.37, 0.59, 1.11])):
            e = [errors(make(x), self.W) for x in E]; self.assertEqual(pick([mean([x[i] for x in e]) for i in range(20)]), want)

    def test_shake(self):
        self.assertEqual(r2([shake(self.W, cup.WET), shake(self.W, (-1, -1))]), [1.14, 0.77]); self.assertEqual(r2(linear(self.E).d), [-0.02, 0.86, 1.59])

    def test_more_data_same_shape(self):
        e = [mean([errors(linear(cup.collect(n, s)), self.W)[19] for s in range(SEEDS)]) for n in (20, 1000)]; self.assertEqual(r2(e), [8.82, 8.39])
        self.assertEqual(r2(shaped(self.E).c), [2.0, 0.8, 0.1])

    def test_place(self):
        self.assertEqual(r2(by_place(linear(self.E), cup.collect(300, 9999))), [0.24, 0.27, 0.28, 0.26, 0.28, 0.48, 0.53, 0.29, 0.3, 0.31])

    def test_committee(self):
        R = rows(cup.collect(100, 0)); L = [r for r in R if r[0] < 50]; gap = lambda M, x: round(sd([m(x, 3, 0) for m in M]), 2)
        A, B = committee(L, 3), committee(R, 0); self.assertEqual((len(R), len(L)), (2454, 1269))
        self.assertEqual([gap(A, x) for x in (30, 60, 80, 95)], [0.03, 0.15, 0.77, 1.68]); self.assertEqual(gap(B, 60), 0.01)
        self.assertEqual(round(mean([m(60, 3, 0) for m in B]), 2), 2.59)


if __name__ == "__main__": unittest.main()
