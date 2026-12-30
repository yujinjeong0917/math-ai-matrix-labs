import json, unittest
import jepa as j
R = json.loads((j.HERE / "results.json").read_text()); C = R["compare"]
avg = lambda q, k: round(sum(C[f"{q}|{s}"][k] for s in range(5)) / 5, 1)


class Page(unittest.TestCase):
    def test_hand(self):
        """동전 던지기 칸: 0.5라고 답할 때 제곱 오차가 가장 작고, 그래도 칸마다 0.25가 남는다"""
        loss = lambda g: (g ** 2 + (1 - g) ** 2) / 2
        self.assertEqual((loss(0.5), loss(0), min(loss(i / 100) for i in range(101))), (0.25, 0.5, 0.25))

    def test_screen_keeps_position(self):
        self.assertAlmostEqual(sum(10 * i * v for i, v in enumerate(j.screen(63.0, [0.0] * 11)[:11])), 63.0)

    def test_page_numbers(self):
        self.assertEqual([avg(q, "screen") for q in ("clean", "0", "0.5", "0.9", "0.99")], [12.2, 12.0, 13.4, 29.2, 29.3])
        self.assertEqual([avg(q, "rep") for q in ("clean", "0", "0.5", "0.9", "0.99")], [0.9, 0.9, 0.9, 0.9, 1.8])
        self.assertEqual(avg("0", "base"), 29.3)
        self.assertEqual(round(sum(C[f"0|{s}"]["loss_bg"] / (C[f"0|{s}"]["loss_bg"] + C[f"0|{s}"]["loss_cup"]) for s in range(5)) / 5, 2), 0.88)
        self.assertEqual(round(sum(C[f"0.99|{s}"]["share_rep"] for s in range(5)) / 5, 2), 0.5)

    def test_collapse(self):
        end = {r: [sum(c[r]["1500"][k] for c in R["collapse"]) / 5 for k in range(3)] for r in ("none", "stop", "spread")}
        self.assertLess(end["none"][0], 1e-12); self.assertEqual(round(end["none"][2], 1), 29.3)
        self.assertEqual((round(end["spread"][0], 3), round(end["spread"][2], 1)), (0.011, 0.9)); self.assertEqual(round(end["stop"][2], 1), 3.4)

    def test_collapse_middle(self):
        """30번째까지는 프로브가 작은 표현을 읽는다. 100번째 표준편차는 1억분의 1보다 작다"""
        m = lambda i, k: sum(c["none"][i][k] for c in R["collapse"]) / 5
        self.assertEqual((round(m("30", 1), 4), round(m("30", 2), 1)), (0.0007, 19.7)); self.assertLess(max(c["none"]["100"][1] for c in R["collapse"]), 1e-8)
        self.assertEqual(round(max(C[f"0.99|{s}"]["rep"] for s in range(5)), 1), 5.4)

    def test_recompute_one_seed(self):
        """저장한 결과 가운데 시드 0 하나를 다시 계산해 맞춰 본다"""
        now = j.compare(0.9, 0)
        for k in ("screen", "rep"): self.assertAlmostEqual(now[k], C["0.9|0"][k], places=4)
        got = j.collapse(0, ("none",), 300)["none"]
        self.assertAlmostEqual(got[10][0], R["collapse"][0]["none"]["10"][0], places=6)


if __name__ == "__main__": unittest.main()
