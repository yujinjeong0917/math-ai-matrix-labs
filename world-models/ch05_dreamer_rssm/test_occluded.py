import math, unittest
import cup, occluded as o


class T(unittest.TestCase):
    def test_hand(self):
        self.assertEqual([round(o.keep(.95, k), 2) for k in (5, 10, 20)], [0.80, 0.67, 0.56])
        self.assertEqual((round(o.imagined_value([0, 0, 1], 5), 3), round(o.imagined_value([0, 0, 1], 0), 2)), (4.455, 0.81))
        self.assertEqual(round(o.imagined_value([0, 1, 1], 2), 3), 3.168); self.assertEqual(round(0.2 * math.sqrt(15), 2), 0.77)

    def test_learned(self):
        m = o.Model(o.records(200, 0)); self.assertEqual([round(q, 2) for q in (m.p, m.wet, m.dry, m.mean, m.noise)], [0.48, 0.1, 0.8, 0.46, 0.2]); self.assertEqual(cup.WET, (50.0, 70.0))

    def test_page_table(self):
        R = o.table(); g = lambda k, q: round(o.avg([r[k][q] for r in R]), 2)
        self.assertEqual([g(k, "near") for k in o.KINDS], [0.15, 0.23, 0.52]); self.assertEqual([g(k, "hit") for k in o.KINDS], [0, 0.15, 0.79])
        self.assertEqual([round(g(k, "rmse"), 1) for k in o.KINDS], [8.6, 8.5, 8.3])

    def test_absence_is_information(self):
        m, y, a, b = o.lost_cup(); w = lambda t: round(t[1] - t[0], 1)
        self.assertEqual((round(y[-1], 1), w(a[0]), w(a[7]), w(b[6]), w(b[7])), (72.5, 0.5, 16.3, 13.4, 1.6)); self.assertEqual((round(b[6][2], 2), round(b[7][2], 2)), (0.48, 0.04)); self.assertEqual([(n, round(p, 2)) for n, p in o.reach()], [(96, 0.9), (904, 0.48)])


if __name__ == "__main__": unittest.main()
