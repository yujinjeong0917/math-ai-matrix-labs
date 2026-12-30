import unittest
import adoption as A, showdown as s
r2 = lambda x: round(x, 2)


class T(unittest.TestCase):
    @classmethod
    def setUpClass(c): c.d, c.res, c.cover = s.evaluate(); c.S = A.summaries(c.res, A.raw_mae(c.d))

    def test_same_as_chapter_11(self):
        self.assertEqual({m: r2(v["mean"]) for m, v in self.S.items()}, {"seasonal-naive": 1.42, "ets": 1.31, "seasonal-ar": 1.36, "timesfm-2.5": 1.13, "chronos-2": 1.11})

    def test_summary_changes_winner(self):
        best = lambda k: min(self.S, key=lambda m: self.S[m][k]); self.assertEqual((best("mean"), best("median"), best("raw")), ("chronos-2", "timesfm-2.5", "chronos-2"))
        self.assertEqual([r2(self.S[m]["median"]) for m in ("timesfm-2.5", "chronos-2")], [.77, .82])

    def test_past_winner(self):
        _, got, late = A.pick_then_test(self.res); self.assertEqual((r2(got), r2(late["timesfm-2.5"]), min(late, key=late.get)), (.75, .71, "timesfm-2.5"))
        first = {m: A.avg([A.avg(v[:6]) for v in r.values()]) for m, r in self.res.items()}; self.assertEqual(min(first, key=first.get), "chronos-2"); self.assertEqual(r2(late["chronos-2"]), .75)

    def test_intermittent(self):
        y = [0, 0, 0, 5, 0, 0, 0, 0, 5, 0]; self.assertEqual([A.mae(y, [f] * 10) for f in (0, 1)], [1, 1.6]); self.assertEqual([r2(A.rmse(y, [f] * 10)) for f in (0, 1)], [2.24, 2])

    def test_action(self):
        a, y = A.shop(); w = A.fit_action(a, y); self.assertEqual([round(x, 1) for x in w] + [round(A.avg(y), 1)], [50.0, 19.9, -9.6, 55.4])
        on, off = sum(A.rollout(w, [1] * 7)), sum(A.rollout(w, [0] * 7)); self.assertEqual((round(on), round(off), round(on - off)), (432, 350, 82))

    def test_day_eight(self):
        w = A.fit_action(*A.shop()); on, off = A.rollout(w, [1] * 7 + [0]), A.rollout(w, [0] * 8); self.assertEqual((round(sum(on) - sum(off)), round(off[-1] - on[-1])), (72, 10))

    def test_exercise(self): self.assertEqual((3404 * 50, round(3404 * 50 / 3600), round(2.3 * 50)), (170200, 47, 115))


if __name__ == "__main__": unittest.main()
