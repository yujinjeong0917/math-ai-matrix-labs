import unittest
import ice_cream as t
r2 = lambda v: [round(x, 2) for x in v]


class T(unittest.TestCase):
    def test_estimates(self):
        D = t.days(); p, q = D["price"], D["sales"]; iv = t.two_stage(q, p, D["milk"])
        self.assertEqual(r2([t.ols(q, p)[1], t.ols(q, p, D["heat"])[1], t.ols(q, p, D["heat"], D["crowd"])[1], iv[1], iv[2]]), [.46, -.47, -1.46, -1.38, .62])
        self.assertEqual(round(iv[3]), 790)
        cov = lambda a, b: t.avg([x * y for x, y in zip(a, b)]) - t.avg(a) * t.avg(b)      # 도구 하나면 두 공분산의 비와 같다
        self.assertAlmostEqual(iv[1], cov(D["milk"], q) / cov(D["milk"], p), 8)

    def test_repeats(self):
        self.assertEqual(r2(t.repeat()[:3]), [-1.67, -1.49, -1.35]); self.assertEqual(r2(t.repeat(pass_through=.02)), [-7.52, -.18, 6.76, 1.11])
        b = t.repeat(heat_to_milk=.05); self.assertEqual((round(b[1], 2), round(b[3])), (-.70, 1409)); self.assertEqual((round(t.repeat_ols()[1], 2), round(t.repeat_ols(heat=True)[1], 2)), (.40, -.56))

    def test_predict_versus_intervene(self):
        D = t.days(); a, b = t.ols(D["sales"], D["price"]), t.two_stage(D["sales"], D["price"], D["milk"]); s, r = t.days(seed=77), t.days(seed=78, random_price=True)
        self.assertEqual(r2([t.rmse(s, a), t.rmse(s, b), t.rmse(r, a), t.rmse(r, b)]), [.27, .36, .46, .38])

    def test_granger_search_never_enters_sales(self):      # 같은 난수에서 검색량만 억지로 올려도 판매는 그대로다
        self.assertEqual(t.leading()[1], t.leading(push=2.0)[1])

    def test_var_granger_coint(self):
        self.assertEqual(t.var_step(120, 40), (112, 42)); a, b, _ = t.granger(*t.leading()[:2]); self.assertEqual(r2([a, b]), [9.27, 4.50])
        s, y, on = t.leading(push=2.0); m = lambda k: t.avg([y[i + 1] for i in range(len(y) - 1) if on[i] == k]); self.assertEqual((round(m(True), 1), round(m(False), 1)), (99.5, 99.8))
        m, i, o = t.coint(); self.assertEqual([round(t.span(v)) for v in (m, i, [a - 2 * b for a, b in zip(i, m)])], [38, 77, 8])
