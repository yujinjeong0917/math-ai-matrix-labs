import json, unittest
from planning import *

d = json.loads((HERE / "results.json").read_text()); T_ = d["trial"]; rate = lambda k: 100 * T_[k]["결과"]["성공"] / T_[k]["시드"]


class T(unittest.TestCase):
    def test_hand(self):
        c, best = hand(); self.assertEqual(c, {"가만히": 11.6, "먼저 밀기": 24.8, "먼저 당기기": 15.2, "마지막에 당기기": 9.2}); self.assertEqual(best, (0, 0, -1))

    def test_saved_runs_are_reproducible(self):
        """저장한 설정 두 개를 시드 200개로 다시 돌려 똑같은지 본다"""
        for k in ("길이|배운 모델|거리|1", "길이|배운 모델|거리|2"):
            r = trial(*JOBS[k]); self.assertEqual((r["결과"], r["계산"]), (T_[k]["결과"], T_[k]["계산"]))

    def test_page_numbers(self):
        self.assertEqual([rate(f"다시|배운 모델|{k}") for k in (1, 3, 5, 10, 15, 40)], [92.5, 95.0, 81.0, 56.5, 24.0, 60.0])
        self.assertEqual([rate(f"다시|진짜 규칙|{k}") for k in (1, 3, 5, 10, 15, 40)], [90.5, 84.5, 97.5, 99.5, 99.0, 98.0])
        inside_goal = lambda k: (T_[k]["결과"]["성공"] + T_[k]["결과"]["안 멈춤"]) / 2; self.assertEqual([inside_goal(f"다시|배운 모델|{k}") for k in (1, 3, 5, 10, 15, 40)], [100, 100, 100, 79, 34, 82])
        self.assertEqual([rate(f"길이|배운 모델|거리|{h}") for h in (1, 2, 5, 15, 40)], [0.0, 98.5, 96.5, 79.0, 48.5]); self.assertEqual([rate(f"길이|진짜 규칙|거리|{h}") for h in (2, 40)], [97.5, 64.0])
        self.assertEqual([rate(f"길이|배운 모델|보상만|{h}") for h in (8, 15, 25, 40)], [5.0, 19.5, 55.5, 37.5]); self.assertEqual(d["inside"], {"진짜 규칙": [200, 196], "배운 모델": [199, 129]})
        self.assertEqual([round(T_[k]["계산"], -3) for k in ("다시|배운 모델|3", "다시|배운 모델|1", "다시|배운 모델|40")], [317000, 904000, 3952000])


if __name__ == "__main__": unittest.main()
