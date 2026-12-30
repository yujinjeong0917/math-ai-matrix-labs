import unittest
import chronos_tokens as c
r = round


class T(unittest.TestCase):
    @classmethod
    def setUpClass(k): k.d, k.P = c.load()

    def test_hand(self):
        s, k = c.encode([100, 120, 140, 160, 180]); self.assertEqual((s, k), (140, [2144, 2163, 2183, 2202, 2222])); self.assertEqual((r(c.STEP, 5), r(c.STEP * s, 2), r(c.from_bin(2202, s), 1)), (.00733, 1.03, 159.6))
        self.assertEqual([c.to_bin(x, s) for x in (140, 140.4, 141)], [2183, 2183, 2184]); self.assertEqual(c.BINS + c.SPECIAL, 4096); self.assertEqual(r(1e6 * c.STEP, -1), 7330)
        self.assertEqual((c.to_bin(-99, 1), c.to_bin(99, 1)), (0, 4093))  # 범위 밖은 끝 칸
        self.assertLess(abs(c.from_bin(c.to_bin(0, s), s)), c.STEP * s)

    def test_zero_and_clip(self):
        self.assertEqual(r(c.from_bin(c.to_bin(0, 140), 140), 1), .5); w = 2 * c.LIMIT / 4092; self.assertAlmostEqual(2046 * w - c.LIMIT, 0)  # 공식 코드의 대푯값 4,093개에는 0이 있다
        self.assertEqual({c.to_bin(x, 100) for x in (1500, 2000, 9000)}, {4093})

    def test_real(self):
        w = c.context(self.d, "calculus"); m = c.summary(w); self.assertEqual((r(m["scale"]), r(m["step"], 1), m["values"], m["bins"], r(m["err"], 1), r(m["daily"])), (1570, 11.5, 404, 102, 2.9, 131))
        self.assertEqual({c.to_bin(x, m["scale"]) for x in (1579, 1580, 1581, 1582, 1583, 1585)}, {2184}); self.assertEqual(r(c.from_bin(2184, m["scale"]), 1), 1582.5)

    def test_kelvin(self):
        v = c.context(self.d, "seoul_temp"); a, b = c.summary(v), c.summary([r(x + 273.15, 2) for x in v])
        self.assertEqual((r(a["scale"], 1), r(b["scale"], 1), r(a["step"], 2), r(b["step"], 2), a["values"], a["bins"], b["values"], b["bins"]), (17.4, 289.6, .13, 2.12, 266, 224, 266, 22))

    def test_pairs(self):
        self.assertEqual((c.tokens(512, 16), c.pairs(512), c.pairs(512, 16)), (32, 262144, 1024)); self.assertEqual((3 * c.pairs(128, 16), c.pairs(128, 16, 3)), (192, 576)); self.assertEqual((10 * c.pairs(128, 16), c.pairs(128, 16, 10)), (640, 6400)); self.assertEqual(c.pairs(128, 16, 10), 10 * 10 * c.pairs(128, 16))

    def test_chronos2(self):
        self.assertEqual(r(c.coverage(self.P, self.d), 2), .80); o = self.d["origins"][9]; q = self.P["models"]["chronos-2"][f"seoul_temp|{o}"]
        self.assertEqual(sum(a <= x <= b for a, x, b in zip(q[0], self.d["series"]["seoul_temp"]["values"][o:o + 14], q[8])), 11)


if __name__ == "__main__": unittest.main()
