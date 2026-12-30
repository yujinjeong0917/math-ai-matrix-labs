import random, unittest
import unit_root as u
r2 = lambda v: [round(x, 2) for x in v]


class T(unittest.TestCase):
    def test_hand(self):
        self.assertEqual(u.diff([100, 103, 105, 109, 112]), [3, 2, 4, 3]); self.assertEqual(u.diff(u.HAND), [4, -2, 1, -2, 4]); self.assertEqual(r2(u.dickey_fuller(u.HAND)), [-1.8, -5.2]); g, t = u.dickey_fuller(u.HAND); self.assertEqual(round(g / t, 3), .346)
        y = [50, 80, 55, 85, 60, 90]; self.assertEqual((u.diff(y), u.diff(y, 2)), ([30, -25, 30, -25, 30], [5] * 4))

    def test_two_rising_lines(self):
        self.assertEqual([round(x, 1) for x in u.spread(u.trend_path)], [2, 2, 2]); self.assertEqual([round(x, 1) for x in u.spread(u.drift_path)][::2], [10, 20.1])
        self.assertEqual((r2(u.forecast_test(u.trend_path)), r2(u.forecast_test(u.drift_path))), ([1.64, 2.35], [7.61, 4.35]))

    def test_dickey_fuller_threshold(self):
        n = u.null_dist(101, 10000); self.assertEqual((round(u.cut(n), 2), round(u.avg([x < -1.66 for x in n]), 2)), (-2.89, .45)); self.assertEqual(round(u.cut(u.null_trend()), 2), -3.45)
        self.assertEqual(round(u.cut(u.null_dist(730, 10000)), 2), -2.88)
        y = u.drift_path(random.Random(1), 60); self.assertAlmostEqual(u.df_fast(y), u.dickey_fuller(y)[1])

    def test_real_data(self):
        V = u.load(); w = V["weather"]; self.assertEqual([round(u.avg(w[i:i + 182])) for i in range(0, 728, 182)], [818, 3130, 7525, 7983])
        want = {"weather": [-3.21, -1.81, -1.77], "calculus": [-12.23, -4.28, -2.49], "ml": [-8.65, -7.44, -5.53], "korea": [-9.8, -4.43, -3.4], "calculus_ko": [-8.25, -5.29, -6.46], "seoul_temp": [-2.65, -1.34, -1.24]}
        for n, t in want.items(): self.assertEqual(r2(u.dickey_fuller(V[n], k)[1] for k in (0, 7, 14)), t)
        self.assertEqual(round(u.dickey_fuller(V["calculus"], 14, True)[1], 2), -3.46)
        self.assertEqual([round(x) for x in u.stds(V["calculus"]).values()], [513, 425, 375, 438, 480])

    def test_best_difference_depends_on_data(self):
        s = {n: u.stds(y) for n, y in u.load().items()}
        self.assertEqual([n for n in s if min(s[n], key=s[n].get) == "d7"], ["calculus"]); self.assertEqual(sum(min(x, key=x.get) == "d1" for x in s.values()), 5); self.assertTrue(all(x["d7d7"] > x["d7"] for x in s.values()))

    def test_over_differencing(self):
        e = u.noise(); d = u.diff(e); self.assertEqual((round(u.sd(e) ** 2, 1), round(u.sd(d) ** 2, 1), round(u.acf1(d), 1)), (1, 2, -.5))


if __name__ == "__main__": unittest.main()
