import unittest
from statistics import median
import analysis as A, showdown as s
r2 = lambda x: round(x, 2)


class T(unittest.TestCase):
    @classmethod
    def setUpClass(c): c.d, c.res, c.cover = A.load()

    def test_no_future_in_context_and_no_overlap(self):
        o, H = self.d["origins"], self.d["horizon"]
        self.assertTrue(all(b - a >= H for a, b in zip(o, o[1:]))); self.assertGreaterEqual(o[0], self.d["context"])
        self.assertEqual(str(A.day(self.d, o[0])), "2026-01-05"); self.assertTrue(all(b - a == 28 for a, b in zip(o, o[1:])))

    def test_hand(self):
        self.assertEqual(s.seasonal_naive(list(range(1, 15)), 8), [8, 9, 10, 11, 12, 13, 14, 8])
        self.assertAlmostEqual(A.sign_p([-1] * 12), 1 / 2048); self.assertEqual(round(A.sign_p([-1] * 9 + [1] * 3), 3), .146); self.assertEqual(round(A.sign_p([-1] * 10 + [1] * 2), 3), .039)

    def test_table(self):
        want = {"seasonal-naive": [2.80, .79, 2.45, 1.08, .45, .93], "ets": [2.24, .66, 2.58, 1.0, .45, .92], "seasonal-ar": [2.68, .76, 2.36, .97, .51, .86], "timesfm-2.5": [2.38, .50, 2.06, .82, .39, .62], "chronos-2": [2.27, .47, 2.06, .86, .43, .60]}
        for m, w in want.items(): self.assertEqual([r2(A.avg(v)) for v in self.res[m].values()], w, m)
        self.assertEqual([r2(A.overall(self.res, m)) for m in want], [1.42, 1.31, 1.36, 1.13, 1.11])

    def test_spike_and_median(self):
        o = self.d["origins"][2]; v = self.d["series"]["ml"]["values"]; self.assertEqual((min(v[o:o + 4]), max(v[o:o + 4]), round(A.avg(v[o - 28:o]))), (16576, 22017, 2317))
        self.assertTrue(all(r["ml"][2] > 19 for r in self.res.values()))
        self.assertEqual([r2(A.overall(self.res, m, skip={("ml", 2)})) for m in ("timesfm-2.5", "chronos-2", "ets")], [.86, .85, 1.02]); self.assertEqual([r2(A.overall(self.res, m, median)) for m in ("timesfm-2.5", "chronos-2")], [.77, .82])

    def test_why_baseline_is_not_one(self):
        b = self.res["seasonal-naive"]; self.assertEqual((r2(A.avg([A.avg(v) for n, v in b.items() if n not in ("weather", "ml")])), r2(A.overall(self.res, "seasonal-naive", skip={("ml", 2)}))), (.81, 1.13))
        v = self.cover["chronos-2"]["ml"]; self.assertEqual((r2(A.avg(v)), r2(A.avg(v[:28] + v[42:]))), (.70, .69))  # 3월 구간을 빼도 거의 같다

    def test_weather(self):
        w = {m: self.res[m]["weather"] for m in self.res}; v = self.d["series"]["weather"]["values"]; y = lambda i: v[self.d["origins"][i] - 730:self.d["origins"][i]]; act = lambda i: round(A.avg(v[self.d["origins"][i]:self.d["origins"][i] + 14]))
        self.assertEqual([sum(a < b for a, b in zip(w["ets"], w[m])) for m in ("timesfm-2.5", "chronos-2")], [8, 7])
        self.assertEqual([r2(A.avg([x for i, x in enumerate(w[m]) if i != 4])) for m in ("ets", "timesfm-2.5", "chronos-2")], [2.02, 1.98, 2.03])
        self.assertEqual((act(4), round(A.avg(s.ets(y(4), 14))), act(6), round(A.avg(s.ets(y(6), 14)))), (17777, 15467, 10883, 15191)); self.assertEqual((r2(w["ets"][6]), r2(w["timesfm-2.5"][6])), (4.91, 2.93))
        P = s.json.loads((s.HERE / "predictions.json").read_text())["models"]["timesfm-2.5"]; self.assertEqual(round(A.avg(P[f"weather|{self.d['origins'][4]}"][4])), 13095)
        self.assertTrue({A.ets_alpha(y(i))[0] for i in range(12)} <= {.7, .9})

    def test_significance(self):
        for a, b, days, p, mean, lo, hi in (("chronos-2", "seasonal-naive", 12, .0005, -.30, -.41, -.20), ("chronos-2", "ets", 10, .039, -.19, -.28, -.11), ("ets", "seasonal-naive", 8, .388, -.11, -.22, -.00), ("chronos-2", "timesfm-2.5", 8, .388, -.01, -.07, .03)):
            g = A.by_date(self.res, a, b); q = A.bootstrap(g); self.assertEqual((sum(x < 0 for x in g), r2(A.avg(g)), r2(q[0]), r2(q[1])), (days, mean, lo, hi)); self.assertAlmostEqual(A.sign_p(g), p, 3)
        for k in (2, 3): q = A.bootstrap(g, k); self.assertTrue(q[0] < 0 < q[1])
        q = A.bootstrap(A.by_date(self.res, "ets", "seasonal-naive"), 2); self.assertTrue(q[0] < 0 < q[1])
        self.assertEqual([A.wins(self.res, m, "seasonal-naive") for m in ("timesfm-2.5", "chronos-2")], [59, 56])

    def test_leak_and_coverage(self):
        a, b = A.leak_demo(self.d); self.assertEqual((r2(A.avg(list(a.values()))), r2(A.avg(list(b.values())))), (.61, 1.42))
        c = {m: r2(A.avg([x for v in r.values() for x in v])) for m, r in self.cover.items()}; self.assertEqual(c, {"timesfm-2.5": .78, "chronos-2": .80}); self.assertEqual([r2(A.avg(self.cover["chronos-2"][n])) for n in ("ml", "seoul_temp")], [.70, .88])


if __name__ == "__main__": unittest.main()
