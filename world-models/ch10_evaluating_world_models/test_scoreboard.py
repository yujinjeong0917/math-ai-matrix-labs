import json, unittest
import scoreboard as s
import cup
D = json.loads((s.HERE / "results.json").read_text()); T = s.table(D)


class Page(unittest.TestCase):
    def test_page_numbers(self):
        r = {k: (round(a, 2), round(100 * b), round(c, 2), round(100 * p, 1), round(100 * q)) for k, (a, b, c, p, q, _) in T.items()}
        self.assertEqual(r, {"copy": (0.2, 0, 0, 0, 0), "blind": (0.16, 13, 0, 0, 46), "line": (0.09, 12, 1.01, 98.5, 88), "dark": (0.11, 12, 0.91, 99.5, 93), "nofall": (0.12, 9, 0.91, 99.5, 0)})
        self.assertEqual([round(100 * T[k][5]) for k in ("line", "dark")], [3, 3])
        step = lambda k, t: round(s.avg([x[k]["screen"][t - 1] for x in D["cheap"]]), 2)
        self.assertEqual((step("nofall", 1), step("dark", 1), step("nofall", 10), step("dark", 10)), (0.02, 0.11, 0.18, 0.09))
        self.assertTrue(step("nofall", 4) < step("dark", 4) and step("nofall", 5) > step("dark", 5)); self.assertEqual(len(s.PLANS), 69)
        real = [r for t in D["plan"]["real"] for r in t]; self.assertEqual((real.count("success"), len(real)), (189, 200))

    def test_why_real_rules_score_lower(self):
        """실패는 모두 목표 안에서 움직이는 중에 끝난 것이고, 잡음을 없애면 모두 성공한다"""
        e = D["ending"]; r = e["real|0.2"]; self.assertEqual((sum(x[0] for x in r), sum(x[1] for x in r), sum(x[1] and x[2] for x in r)), (189, 200, 11))
        self.assertEqual([round(100 * s.avg([x[3] for x in e[k + "|0.2"]]), 1) for k in ("real", "line", "dark", "nofall")], [11.7, 1.6, 1.4, 1.3])
        for k in ("real", "line", "dark", "nofall"): self.assertEqual(sum(x[0] for x in e[k + "|0"]), 200)
        push = lambda m: s.predict(m, 91.0, 0.0, [1, 0, 0, 0])[-1][0] - 91; M = s.models(0)
        self.assertAlmostEqual(push(cup.step), 1.6); self.assertTrue(all(push(M[k]) > 4 for k in ("line", "dark", "nofall")))

    def test_baselines(self):
        W = s.windows(); self.assertEqual((round(s.avg(s.blank(W)), 2), round(1 - 894 / 2000, 2)), (0.14, 0.55))
        self.assertEqual([round(x, 2) for x in s.dark_split(W)], [0.45, 0.0, 0.15])

    def test_real_rules_never_violate(self):
        W = s.windows(); self.assertEqual(sum(w[3][-1] is None for w in W), 894); self.assertEqual(s.violations(lambda x, v, a: cup.step(x, v, a), W), 0)

    def test_picture_scene(self):
        real, wrong = (s.predict(m, 62.0, 4.0, [1] * 10) for m in (cup.step, s.models(0)["nofall"]))
        self.assertEqual([p is None for p, _ in real], [False] * 5 + [True] * 5); self.assertTrue(all(p is not None and p <= 100 for p, _ in wrong))

    def test_recompute(self):
        """학습 기록 한 벌의 네 지표와 계획 10번을 다시 계산해 저장값과 맞춘다"""
        now = s.cheap(0)
        for k in s.NAMES: self.assertAlmostEqual(s.avg(now[k]["screen"]), s.avg(D["cheap"][0][k]["screen"]), places=6); self.assertAlmostEqual(now[k]["falls"][0], D["cheap"][0][k]["falls"][0], places=6)
        self.assertEqual(s.trials("line", 0, 10), D["plan"]["line"][0][:10])


if __name__ == "__main__": unittest.main()
