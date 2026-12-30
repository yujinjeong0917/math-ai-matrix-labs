import unittest
import genworld as g


class Page(unittest.TestCase):
    def test_action(self):
        r = {k: tuple(round(x, 1) for x in v) for k, v in g.action_test().items()}
        self.assertEqual(r, {"밀기": (66.7, 66.6, 45.7), "가만히": (40.0, 41.7, 45.7), "당기기": (14.8, 16.7, 45.7)})

    def test_records(self):
        E = [e[2] for ep in g.cup.collect(300, 0) for e in ep if not e[6]]; self.assertEqual([round(100 * E.count(a) / len(E)) for a in (1, -1)], [48, 26])
        q = (1 - 0.01 * 5 / 6) ** 2; self.assertEqual(round(100 * (1 - q), 1), 1.7)                            # 앞뒤 기록이 어긋날 확률
        s = g.Room(16).same; self.assertEqual(round(1 / 6 + 5 / 6 * (s - (1 - s) / 5) ** 100, 2), 0.27)       # 컵으로 되돌아온 경우까지 센 계산값

    def test_feedback(self):
        F = g.feedback(g.screen_model())
        self.assertEqual([round(F[n][t - 1][0], 3) for n, t in (("one", 1), ("own", 1), ("one", 25), ("own", 5))], [0.098, 0.098, 0.104, 0.166])
        self.assertEqual(round(g.flat(), 3), 0.173)

    def test_memory(self):
        s, l = g.Room(16), g.Room(64); p = lambda m, a: round(100 * g.look_back(m, a))
        self.assertEqual(round(s.same, 3), 0.983)
        self.assertEqual((p(s, 15), p(s, 16), p(l, 63), p(l, 64)), (98, 16, 98, 16))
        self.assertEqual((round(100 * g.stare(s, 10)), round(100 * g.stare(s, 100))), (84, 27))


if __name__ == "__main__": unittest.main()
