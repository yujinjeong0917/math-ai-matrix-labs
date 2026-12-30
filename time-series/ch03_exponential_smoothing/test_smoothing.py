import unittest
import smoothing as s


class T(unittest.TestCase):
    @classmethod
    def setUpClass(c): c.d = s.load(); c.r = s.rolling(c.d, s.BASIC | {"hw": s.holt_winters})

    def test_hand(self):
        self.assertEqual(s.ses([20, 24, 22, 30], .5), [20, 22, 22, 26]); self.assertEqual(round(s.ses([20, 24, 22, 30], .2)[-1], 2), 22.83); self.assertEqual(30 * .5 + 22 * .25 + 24 * .125 + 20 * .125, 26)
        self.assertEqual([round(x, 6) for x in s.season_step(100, -40, 70, .5, .2)], [105, -39]); self.assertAlmostEqual(s.ses([50, 60, 40], .3)[-1], 49.1)
        self.assertEqual([round(sum(s.weights(a, 7)), 2) for a in (.5, .2)], [.99, .79])

    def test_same_as_chapter_11(self):
        """11장 showdown.py의 출력과 같은 값이어야 한다."""
        want = {"naive": [2.796, .795, 2.452, 1.076, .452, .926, 1.416], "ets": [2.240, .664, 2.578, .997, .451, .919, 1.308]}
        for m, w in want.items():
            v = [s.avg(x) for x in self.r[m].values()]; self.assertEqual([round(x, 3) for x in v + [s.avg(v)]], w)
        self.assertEqual(round(s.avg([s.avg(x) for x in self.r["hw"].values()]), 2), 1.33)

    def test_wins(self):
        e, n = self.r["ets"], self.r["naive"]; w = [sum(a < b for a, b in zip(e[k], n[k])) for k in e]; self.assertEqual((w, sum(w)), ([9, 9, 3, 9, 7, 6], 43))
        k = sum(s.avg([e[x][i] - n[x][i] for x in e]) < 0 for i in range(12)); self.assertEqual((k, round(s.sign_p(k, 12), 2)), (8, .39)); self.assertEqual(round(s.sign_p(k, 12) / 2, 2), .19)

    def test_october(self):
        o = self.d["origins"][10]; v = self.d["series"]["calculus"]["values"]; f = lambda g: round(s.avg([abs(a - b) for a, b in zip(v[o:o + 14], g(v[o - 730:o], 14))])); self.assertEqual((f(s.BASIC["naive"]), f(s.BASIC["ets"])), (87, 75))

    def test_spike(self):
        a = s.spike_alpha(self.d); self.assertEqual([x for x, _ in a], [.5] * 3 + [.9] * 9); self.assertEqual({y for _, y in a}, {.3, .5}); z = s.after_spike(self.d)
        self.assertEqual([round(s.avg(c), 2) for c in zip(*z)], [.79, .50, .62])


if __name__ == "__main__": unittest.main()
