import unittest
import arima as a


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.D, cls.R = a.experiment()

    def test_hand(self):
        self.assertEqual(a.ar1(50, .5, 120, 3), [110, 105, 102.5])
        self.assertEqual(a.ma1(100, .5, [120, 104]), ([(100, 20), (110, -6)], 97)); self.assertEqual(a.diff([100, 103, 107, 112]), [3, 4, 5])
        self.assertEqual((round(a.aic(500, 100, 3), 1), round(a.aic(490, 100, 6), 1)), (166.9, 170.9))

    def test_recovers_known_ar(self):
        d = [1.0, -2.0]
        for _ in range(60): d.append(3 + .5 * d[-1] - .8 * d[-2])
        self.assertEqual([round(x, 3) for x in a.fit_ar(d, 2)[0]], [3, .5, -.8])

    def test_page_numbers(self):
        R = self.R; f = lambda g: round(a.mean_by(R, g), 2)
        self.assertEqual([f(lambda r: r["past"][p]) for p in a.PS], [1.52, 1.47, 1.35, 1.23, 1.14, 1.07])
        self.assertEqual([f(lambda r: r["future"][p]) for p in a.PS], [1.40, 1.41, 1.36, 1.36, 1.49, 1.54])
        self.assertEqual(round(a.mean_by(R, lambda r: r["future"][14]), 3), 1.355)      # 11장 seasonal-ar과 같다
        self.assertEqual((f(lambda r: r["airline"]), f(lambda r: r["naive"]), f(lambda r: r["future"][r["pick"]])), (1.36, 1.42, 1.59))
        self.assertEqual((sum(r["pick"] == 56 for r in R), sum(r["airline"] < r["naive"] for r in R), sum(r["future"][14] < r["naive"] for r in R)), (61, 40, 37))
        s = lambda n, p: round(a.avg([r["future"][p] for r in R if r["name"] == n]), 2)
        self.assertEqual((s("ml", 14), s("ml", 56), s("weather", 14), s("weather", 56), s("korea", 14), s("korea", 56)), (2.36, 3.72, 2.68, 2.37, .97, .88))
        no = [r for r in R if r["name"] != "ml"]
        self.assertEqual((round(a.mean_by(no, lambda r: r["future"][14]), 2), round(a.mean_by(no, lambda r: r["future"][56]), 2)), (1.15, 1.11))

    def test_spike_window(self):  # 급등(3월 2~5일) 8주 뒤인 4월 27일에 시작한 ml 구간
        r = next(r for r in self.R if r["name"] == "ml" and r["origin"] == 847)
        self.assertEqual((round(r["future"][14], 2), round(r["future"][56], 2)), (1.82, 9.42))
        self.assertEqual(self.D["series"]["ml"]["values"][791:795], [16792, 21733, 22017, 16576])
