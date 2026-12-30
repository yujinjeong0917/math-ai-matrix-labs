import unittest
from futures import *


class T(unittest.TestCase):
    def test_hand(self):
        self.assertEqual([round(truth(80, 3, a)[0], 1) for a in (-1, 0, 1)], [80.2, 82.2, 84.2])
        P = {k: future(truth, 80, 3, a) for k, a in PLANS.items()}
        self.assertEqual([round(x, 1) for x, _ in P["한 번 밀기"]][:7], [80, 84.2, 87.6, 90.2, 92.0, 93.0, 93.2])
        self.assertEqual([round(p[-1][0], 1) for p in P.values()], [84.2, 93.2, 101.0]); self.assertEqual([ends_well(p) for p in P.values()], [False, True, False])

    def test_action_input(self):
        E, T_ = cup.collect(100, 0), cup.collect(100, 9999); a, b = learn(E, False), learn(E, True)
        self.assertEqual([round(step_error(f, T_), 2) for f in (a, b, truth)], [1.05, 0.37, 0.16])
        self.assertEqual({round(a(80, 3, k)[0], 1) for k in (-1, 0, 1)}, {83.1}); self.assertEqual([round(b(80, 3, k)[0], 1) for k in (-1, 0, 1)], [81.0, 82.6, 84.2])
        self.assertEqual([tuple(round(100 * z, 1) for z in contest(f)) for f in (None, a, b, truth)], [(11.0, 57.0, 27.6), (11.0, 57.0, 27.6), (18.6, 3.1, 75.5), (70.6, 0.1, 15.4)])

    def test_why_linear_undershoots(self):
        E = cup.collect(100, 0); f = learn(E, True); end = lambda g: round(future(g, 80, 3, [0] * 12)[-1][0], 1)
        self.assertEqual((end(f), end(truth)), (95.4, 84.2)); self.assertEqual([round(p, 2) for p in push_share(E)], [0.25, 0.28, 0.47])
        self.assertEqual([round(100 * contest(learn_friction(E, s))[0], 1) for s in (False, True)], [50.3, 70.6]); self.assertEqual(round(100 * hopeless(), 1), 28.0)
        self.assertEqual([round(1000 * z) for z in contest(f)], [186, 31, 755])


if __name__ == "__main__": unittest.main()
