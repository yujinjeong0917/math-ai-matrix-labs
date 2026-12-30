import unittest
import timesfm_check as t


class T(unittest.TestCase):
    def test_hand(self):
        self.assertEqual((t.patches(730), t.patches(1000), t.steps(256), t.steps(256, 32), t.steps(300)), (23, 32, 2, 8, 3))
        mu, sd, z = t.standardize([100, 120, 140, 160, 180])
        self.assertEqual((mu, round(sd, 2), round(z[0], 2), round(mu + 2 * sd, 1)), (140, 28.28, -1.41, 196.6))

    def test_page_numbers(self):
        Ls, err, base, hit, d = t.table(); a = lambda x: round(t.avg([t.avg(v) for v in x.values()]), 2)
        self.assertEqual([a(err[L]) for L in Ls], [1.26, 1.26, 1.25, 1.19, 1.15, 1.13]); self.assertEqual(a(base), 1.42)
        self.assertEqual(sum(x < y for n in base for x, y in zip(err[730][n], base[n])), 59)
        self.assertEqual((round(t.avg(hit[730]), 2), round(t.avg(hit[14]), 2)), (0.78, 0.75))
        self.assertEqual(sum(x < y for n in base for x, y in zip(err[14][n], base[n])), 46)
        self.assertEqual([round(t.without_spike(x, d), 2) for x in (base, err[14], err[730])], [1.13, 0.99, 0.86])
