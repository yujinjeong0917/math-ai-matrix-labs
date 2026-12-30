"""과거 길이를 바꿔 가며 TimesFM 2.5를 돌리고 가운데 값(중앙값)과 10%, 90% 분위수를 predictions.json에 저장한다.
pip install timesfm==3.0.2 torch  /  가중치: google/timesfm-2.5-200m-pytorch (Apache-2.0)
지표 계산은 표준 라이브러리만 쓰는 timesfm_check.py가 한다."""
import json
from pathlib import Path
import numpy as np, timesfm, torch
HERE = Path(__file__).parent; d = json.loads((HERE / "series.json").read_text()); H = d["horizon"]
torch.manual_seed(0)
m = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch",
    revision="1d952420fba87f3c6dee4f240de0f1a0fbc790e3", torch_compile=False)
m.compile(timesfm.ForecastConfig(max_context=1024, max_horizon=128, normalize_inputs=True, use_continuous_quantile_head=True,
    force_flip_invariance=True, infer_is_positive=False, fix_quantile_crossing=True))
jobs = [(n, o) for n in d["series"] for o in d["origins"]]; out = {}
for L in (14, 28, 56, 112, 365, 730):
    _, q = m.forecast(horizon=H, inputs=[np.array(d["series"][n]["values"][o - L:o], dtype=np.float32) for n, o in jobs])
    for k, (n, o) in enumerate(jobs):  # 0번 칸은 평균, 1번이 10%, 5번이 중앙값, 9번이 90%
        out[f"{L}|{n}|{o}"] = [np.round(q[k, :H, c], 2).tolist() for c in (1, 5, 9)]
(HERE / "predictions.json").write_text(json.dumps(out))
