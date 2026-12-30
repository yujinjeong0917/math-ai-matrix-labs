"""TimesFM 2.5와 Chronos-2를 돌려 예측을 predictions.json에 저장한다.
pip install timesfm==3.0.2 chronos-forecasting==2.3.2 torch
가중치: google/timesfm-2.5-200m-pytorch, amazon/chronos-2 (Hugging Face)
지표 계산은 이 파일이 아니라 표준 라이브러리만 쓰는 showdown.py가 한다."""
import json, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).parent
data = json.loads((HERE / "series.json").read_text())
H, CTX = data["horizon"], data["context"]
QS = [.1, .2, .3, .4, .5, .6, .7, .8, .9]
jobs = [(n, o) for n in data["series"] for o in data["origins"]]
ctx = [np.array(data["series"][n]["values"][o - CTX:o], dtype=np.float32) for n, o in jobs]
out = {"timesfm-2.5": {}, "chronos-2": {}}
torch.manual_seed(0)

import timesfm
m = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch",
    revision="1d952420fba87f3c6dee4f240de0f1a0fbc790e3", torch_compile=False)
m.compile(timesfm.ForecastConfig(max_context=1024, max_horizon=128, normalize_inputs=True,
    use_continuous_quantile_head=True, force_flip_invariance=True, infer_is_positive=False, fix_quantile_crossing=True))
t = time.time(); pt, q = m.forecast(horizon=H, inputs=ctx); t1 = time.time() - t
for k, (n, o) in enumerate(jobs):  # q의 0번은 평균, 1~9번이 10~90% 분위수
    out["timesfm-2.5"][f"{n}|{o}"] = np.round(q[k, :H, 1:].T, 3).tolist()

from chronos import BaseChronosPipeline
p = BaseChronosPipeline.from_pretrained("amazon/chronos-2",
    revision="29ec3766d36d6f73f0696f85560a422f50e8498c", device_map="cpu")
t = time.time(); qs, mean = p.predict_quantiles([torch.tensor(c) for c in ctx], prediction_length=H, quantile_levels=QS); t2 = time.time() - t
for k, (n, o) in enumerate(jobs):
    out["chronos-2"][f"{n}|{o}"] = np.round(np.asarray(qs[k]).reshape(H, 9).T, 3).tolist()
(HERE / "predictions.json").write_text(json.dumps({"quantiles": QS, "models": out}, ensure_ascii=False))
print("jobs", len(jobs), "timesfm s", round(t1, 2), "chronos s", round(t2, 2))
