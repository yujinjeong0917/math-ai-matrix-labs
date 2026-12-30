import unittest
import value_model as v


class T(unittest.TestCase):
    def test_tree_by_hand(self):
        N, Q, log = v.search()
        self.assertEqual([a for a, _, _ in log], [(0,), (1,), (1, 0), (1, 0)]); self.assertEqual([u[0] for _, u, _ in log], [[0.4, 0.35, 0.25], [0.3, 0.35, 0.25], [0.38, 0.95, 0.35], [0.45, 1.05, 0.43]])
        self.assertEqual((N[(0,)], N[(1,)], N.get((2,), 0), round(Q[(0,)], 2), round(Q[(1,)], 2)), (1, 3, 0, 0.1, 0.9))

    def test_page_numbers(self):
        J = v.runs(); g = lambda f: tuple(round(x) for x in v.stat(J, f)); k = lambda n, i: g(lambda r: r["k"][str(n)][i])
        self.assertEqual([k(n, 0) for n in (4, 8, 16, 24)], [(58, 4), (59, 5), (66, 4), (100, 0)]); self.assertEqual([k(n, 1) for n in (2, 4, 6, 8)], [(100, 0), (100, 0), (96, 2), (98, 2)])
        self.assertEqual(g(lambda r: r["random"])[0], 48); self.assertEqual([g(lambda r: r["grain"][q][i])[0] for q in ("0.0", "0.1") for i in (0, 1)], [100, 100, 100, 100])
        self.assertEqual([g(lambda r: r["left"][n][i])[0] for n in ("restore4", "restore24", "value4") for i in (0, 1)], [100, 77, 57, 0, 63, 100])
        self.assertEqual([g(lambda r: r["new"][n])[0] for n in ("restore", "value", "random")], [100, 100, 54])

    def test_push_and_misses(self):
        self.assertEqual([round(q, 1) for q in v.reaches()], [6.0, 13.6, 24.0]); self.assertEqual(v.misses(), (79, 79))

    def test_recompute_one(self):
        R = v.rows(v.records(v.TRAIN, 0)); J = v.runs()[0]; self.assertEqual(len(R), J["rows"])
        self.assertEqual([v.play(v.Latent(W, R).act, 5000) for W in (v.restore_code(R, 4), v.value_code(R, 4))], J["k"]["4"])


if __name__ == "__main__": unittest.main()
