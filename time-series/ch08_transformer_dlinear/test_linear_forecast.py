import math, unittest
import linear_forecast as f
r2 = lambda x: round(x, 2)


class T(unittest.TestCase):
    @classmethod
    def setUpClass(c): c.d, c.res, c.W = f.table()

    def mean(self, k): return r2(f.avg([f.avg(v) for v in self.res[k].values()]))

    def test_attention_ignores_order(self):
        w, a = f.attend([1, 0, 2], 1); v, b = f.attend([2, 0, 1], 1); self.assertEqual(([r2(x) for x in w], r2(a)), ([.24, .09, .67], 1.58)); self.assertAlmostEqual(a, b)
        self.assertEqual([r2(math.exp(x)) for x in (1, 0, 2)] + [r2(sum(map(math.exp, (1, 0, 2))))], [2.72, 1, 7.39, 11.11])
        self.assertEqual([r2(f.attend(p, 1, [0, .5, 1])[1]) for p in ([1, 0, 2], [2, 0, 1])], [1.75, 1.35])

    def test_fit_matches_direct_least_squares(self):
        y = self.d["series"]["calculus"]["values"][:200]; L, H = 5, 3; mu, sd, W = f.fit(y, L, H, 0); z = [(v - mu) / sd for v in y]
        X = [[1.0] + z[t:t + L] for t in range(len(z) - L - H + 1)]; Y = [z[t + L:t + L + H] for t in range(len(X))]
        D = f.solve([[sum(p[i] * p[j] for p in X) for j in range(L + 1)] for i in range(L + 1)], [[sum(p[i] * q[h] for p, q in zip(X, Y)) for h in range(H)] for i in range(L + 1)])
        for a, b in zip(W, D):
            for p, q in zip(a, b): self.assertAlmostEqual(p, q, 6)

    def test_no_future(self):
        """시작일 뒤의 값을 바꿔도 가중치와 예측이 그대로여야 한다."""
        o = self.d["origins"][0]; v = self.d["series"]["calculus"]["values"][:]; a = f.predict(f.fit(v[o - 730:o], 14, 14), v[o - 14:o]); v[o:] = [10 ** 6] * len(v[o:]); self.assertEqual(a, f.predict(f.fit(v[o - 730:o], 14, 14), v[o - 14:o]))

    def test_page_numbers(self):
        self.assertEqual([self.mean(k) for k in ("naive", 7, 14, 28, 56, "shuffled")], [1.42, 1.41, 1.34, 1.44, 1.53, 1.97])
        self.assertEqual(sum(a < b for n in self.res[14] for a, b in zip(self.res[14][n], self.res["naive"][n])), 37)
        self.assertTrue(all(f.avg(self.res["shuffled"][n]) > f.avg(self.res[28][n]) for n in self.res[28]))

    def test_without_spike_window(self):
        ex = lambda k: r2(f.avg([f.avg([x for i, x in enumerate(v) if (n, i) != ("ml", 3)]) for n, v in self.res[k].items()])); self.assertEqual((ex(28), ex("naive")), (1.40, 1.44))

    def test_exercise(self):
        self.assertEqual([(L + 1, 730 - L - 14 + 1) for L in (28, 56)], [(29, 689), (57, 661)]); self.assertEqual(len(self.W[28, "ml", self.d["origins"][3]][2]), 29); self.assertEqual((336 - 16) // 8 + 2, 42)  # PatchTST는 끝을 한 조각 더 채운다

    def test_spike_echo(self):
        o = self.d["origins"][3]; v = self.d["series"]["ml"]["values"]; p = f.predict(self.W[28, "ml", o], v[o - 28:o]); self.assertEqual((min(v[o - 28:o - 24]), max(v[o - 28:o - 24])), (16576, 22017)); self.assertEqual(round(max(p), -2), 7600); self.assertLess(min(p), 0)
        self.assertEqual((r2(self.res[28]["ml"][3]), r2(self.res["naive"]["ml"][3])), (6.15, .65)); self.assertEqual(self.d["series"]["calculus"]["values"][self.d["origins"][10] - 1], 1149)


if __name__ == "__main__": unittest.main()
