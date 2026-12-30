import math, unittest
import kalman as k


class T(unittest.TestCase):
    def test_hand(self):
        K, m, P = k.update(20, 4, 24, 1); self.assertEqual((K, round(m, 10), round(P, 10)), (.8, 23.2, .8))
        self.assertEqual(tuple(round(x, 10) for x in k.update(20, 4, 24, 16)), (.2, 20.8, 3.2)); self.assertAlmostEqual(k.steady_gain(3.2, 1), .8)
        self.assertAlmostEqual(k.steady_gain(1, 25), .181, 3); a = .3; self.assertAlmostEqual(k.steady_gain(a * a / (1 - a), 1), a)      # q/R = a^2/(1-a)

    def test_exercise(self):
        K, m, P = k.update(10, 2, 13, 4); self.assertEqual((round(K, 4), round(m, 4), round(P, 4)), (.3333, 11, 1.3333))

    def test_page_numbers(self):
        true, z = k.data(); q = k.choose_q(z, 25); out, _ = k.kalman(z, q, 25); s = k.SPLIT; r = lambda v: round(k.rmse(v[s:], true[s:]), 2)
        self.assertEqual((q, r(z), r(k.moving(z, 7)), r([o[3] for o in out])), (1, 4.98, 2.89, 2.66))
        ses = k.ses(z, k.steady_gain(q, 25), z[0]); self.assertLess(max(abs(a - o[3]) for a, o in zip(ses[s:], out[s:])), 1e-9)
        band = k.avg([abs(a - o[3]) <= 1.28155 * math.sqrt(o[4]) for a, o in zip(true[s:], out[s:])]); self.assertEqual(round(band, 2), .68)

    def test_missing_days(self):
        true, z = k.data(); a, b = k.GAPS[1]; zz = [None if a <= t < b else x for t, x in enumerate(z)]; out, _ = k.kalman(zz, 1, 25); w = lambda t: round(2 * 1.28155 * math.sqrt(out[t][4]), 1)
        self.assertEqual((w(a - 1), w(b - 1), w(b)), (5.5, 11.0, 8.5)); self.assertEqual(sum(abs(true[t] - out[t][3]) <= 1.28155 * math.sqrt(out[t][4]) for t in range(a, b)), 7)

    def test_repeat(self):
        rep = k.repeat(); self.assertTrue(all(b < a for a, b, _ in rep)); self.assertEqual((round(min(r[2] for r in rep), 2), round(max(r[2] for r in rep), 2)), (.60, .78))

    def test_coverage_depends_on_q(self):
        self.assertEqual([round(k.coverage_by_q(q), 2) for q in (1, 4.75)], [.67, .82]); true, _ = k.data()
        self.assertEqual(round(k.avg([(b - a) ** 2 for a, b in zip(true, true[1:])]), 2), 4.75)
        self.assertEqual(round(k.change_ratio(true), 1), 3.6); self.assertEqual({k.choose_q(k.data(seed=s)[1], 25) for s in range(1, 13)}, {1, 2})
        T, z = k.data(1); q = k.choose_q(z, 1); r = lambda v: round(k.rmse(v[k.SPLIT:], T[k.SPLIT:]), 2); self.assertEqual((r(z), r([o[3] for o in k.kalman(z, q, 1)[0]])), (1.0, .91))
