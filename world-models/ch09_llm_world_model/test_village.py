import json, random, unittest
import village as v
R = json.loads((v.HERE / "results.json").read_text()); avg = lambda k, q: sum(q(R[f"{k}|{s}"]) for s in range(v.SEEDS)) / v.SEEDS
pct = lambda k, part: [round(100 * avg(k, lambda r: r[part][i])) for i in range(5)]


class Page(unittest.TestCase):
    def test_village(self):
        self.assertEqual((sum(map(len, v.LEGAL)) // 2, sum(4 - len(l) for l in v.LEGAL), len(v.PAIRS) - len(v.UNSEEN)), (28, 44, 480))
        s, g, mv = v.sentence("short", random.Random(4)); self.assertEqual((s, g, "".join(v.NAMES[d] for d in mv)), (7, 9, "서서북동동동동남"))

    def test_open_share(self): self.assertEqual(sum(map(len, v.LEGAL)), 56)

    def test_ngram(self): self.assertEqual([round(100 * x) for x in R["ngram"]], [96, 64, 89])

    def test_page_numbers(self):
        self.assertEqual((pct("short", "known"), pct("walk", "known")), ([100, 78, 69, 40, 16], [84, 85, 84, 81, 50]))
        self.assertEqual(pct("short", "unseen")[0], 30); self.assertEqual(round(100 * R["late"]), 86)
        self.assertEqual([round(100 * avg(k, lambda r: r["probe"])) for k in ("walk", "short", "none")], [99, 26, 26])
        self.assertEqual([round(100 * avg(k, lambda r: r["probe_short"])) for k in ("short", "none")], [75, 65])
        self.assertEqual([[round(100 * avg(k, lambda r: r["swap"][i])) for i in (0, 1)] for k in ("walk", "short")], [[56, 99], [56, 57]])
        self.assertEqual([round(avg(k, lambda r: v.fake(r["roads"]))) for k in ("walk", "short")], [0, 31])

    def test_recompute(self):
        """저장된 가중치로 일부를 다시 계산해 results.json과 맞춰 본다"""
        for k in ("short", "walk"):
            net = v.load(k, 0); self.assertAlmostEqual(v.drive(net, v.PAIRS[120:420], 0.1), R[f"{k}|0"]["known"][2], places=9)
        self.assertAlmostEqual(v.probe(v.load("walk", 0))[0], R["walk|0"]["probe"], places=2)


if __name__ == "__main__": unittest.main()
