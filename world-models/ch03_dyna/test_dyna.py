import json, unittest
from dyna import *

d = json.loads((HERE / "results.json").read_text())
steps = lambda n: round(median([reached(c)[1] for c in d[n]])); cups = lambda n: round(median([reached(c)[2] for c in d[n]])); end = lambda n: round(100 * last(d[n])[0])

HAND = [(0.0, 0.2), (0.038, 0.36), (0.327, 0.738)]


class T(unittest.TestCase):
    def test_hand(self):
        self.assertEqual([tuple(round(x, 3) for x in hand(n)) for n in (0, 1, 5)], HAND)
        Q = [[0.0] * 3 for _ in range(NS)]; update(Q, 89, 1.2, 1, 90, 0.4, 1.0, False); self.assertAlmostEqual(Q[cell(89, 1.2)][1], 0.2)
        update(Q, 87, 3.0, 1, 89, 1.2, 0.0, False); self.assertAlmostEqual(Q[cell(87, 3.0)][1], 0.2 * 0.95 * 0.2)

    def test_saved_runs_are_reproducible(self):
        """저장한 결과의 앞부분을 다시 돌려 똑같은지 본다"""
        for n, ep in (("칸별|0|1", 200), ("칸별|20|1", 40), ("담요|20|5", 40), ("하나|20|1", 40)):
            kw = dict(RUNS[n], episodes=ep); self.assertEqual([[e, a, b, round(q, 2)] for e, a, b, q in train(3, **kw)], d[n][3][:ep // 20], n)

    def test_page_numbers(self):
        self.assertTrue(all(reached(c) for v in d.values() for c in v)); K = ("0", "5", "20", "50")
        self.assertEqual([steps(f"칸별|{k}|1") for k in K], [35818, 6856, 5895, 4684]); self.assertEqual([cups(f"칸별|{k}|1") for k in K], [26, 14, 9, 8])
        self.assertEqual([end(n) for n in ("칸별|0|1", "담요|5|1", "담요|20|1", "담요|50|1", "하나|20|1")], [99, 89, 80, 67, 100])
        self.assertEqual([round(sum(c[-1][2] for c in d[n]) / SEEDS) for n in ("칸별|0|1", "담요|5|1", "담요|20|1", "담요|50|1")], [75, 242, 297, 298])
        self.assertEqual([(steps(n), end(n)) for n in ("하나|20|1", "마찰0.1|20|1", "마찰1.5|20|1", "담요|20|1")], [(5478, 100), (11112, 100), (7766, 100), (14900, 80)])
        self.assertEqual([round(100 * after(d[n])) for n in ("칸별|0|1", "칸별|20|1", "하나|20|1", "마찰0.1|20|1", "마찰1.5|20|1", "담요|20|1")], [4, 0, 0, 2, 1, 36])
        self.assertTrue(all(min(p[3] for p in c if p[0] > reached(c)[0]) < 0.5 for c in d["담요|20|1"]))
        self.assertEqual((steps("탐색30%|0|1"), round(sum(c[-1][2] for c in d["마찰1.5|20|1"]) / SEEDS)), (36906, 162))
        self.assertEqual([steps(f"칸별|20|{h}") for h in (1, 5, 20)], [5895, 3104, 2400]); self.assertEqual([end(f"담요|20|{h}") for h in (1, 5, 20)], [80, 82, 90])


if __name__ == "__main__": unittest.main()
