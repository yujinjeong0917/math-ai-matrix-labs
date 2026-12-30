import unittest
import spurious as g
r2 = lambda v: [round(x, 2) for x in v]


class T(unittest.TestCase):
    def test_hand(self):
        y = [10, 30] * 3; self.assertEqual(r2([g.acf(y, 1), g.acf(y, 2), g.acf([1, 2, 3, 4, 5], 1)]), [-.83, .67, .4])

    def test_acf_calculus(self):
        c = g.recent(g.load()["calculus"]); self.assertEqual(r2([g.acf(c, k) for k in (1, 4, 7, 14, 21, 28)]), [.72, .23, .62, .48, .4, .25]); self.assertEqual(round(1.96 / len(c) ** .5, 2), .15)

    def test_simulation(self):
        want = {50: (.4, .68, .06), 200: (.38, .82, .05), 800: (.42, .91, .06)}
        for n, w in want.items():
            s = g.simulate(n); self.assertEqual((round(s["med"][0], 2), round(s["reject"][0] + 1e-9, 2), round(s["reject"][1] + 1e-9, 2)), w)
        s = g.simulate(50); i = max(range(g.RUNS), key=lambda i: s["level"][i]); a, b = s["pairs"][i]
        self.assertEqual(r2([s["level"][i], s["change"][i], *s["big"]]), [.96, .07, .37, 0]); self.assertEqual(sum(x == y for x, y in zip(g.diff(a), g.diff(b))), 28)
        self.assertEqual(round(sorted(g.acf(g.residual(p, q), 1) for p, q in s["pairs"])[500], 2), .82)

    def test_real_pairs(self):
        V = g.load(); self.assertEqual(r2(g.three(V["calculus"], V["korea"])), [.44, -.06, -.04]); self.assertEqual(r2(g.three(V["calculus"], V["ml"])), [.52, .19, 0])


if __name__ == "__main__": unittest.main()
