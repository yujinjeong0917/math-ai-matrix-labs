"""11장 · SVD: 손계산과 같은 숫자를 만드는 결정적 실험.

무엇을 재는가: 2x3 행렬의 특잇값(행렬이 방향마다 늘리는 크기), 큰 것 하나만 남긴 근사와 그 오차를 구한다.
입력 없음. A = [[1, 1, 0], [0, 1, 1]]이 고정돼 있다.
출력: 특잇값 [1.732051, 1.0], 랭크 1 근사 [[0.5, 1.0, 0.5], [0.5, 1.0, 0.5]], 오차 1.0. 장 본문 숫자와의 대응은 README로 확인 필요.
실행하면 결과를 results/ch11.json에 저장한다. 이 파일은 numpy가 필요하다.
"""
from pathlib import Path
import json
import numpy as np

def compute():
    # A A^T = [[2,1],[1,2]]의 고윳값 3, 1의 제곱근이 특잇값. 부호는 환경마다 다를 수 있어 곱한 결과만 내보낸다
    A=np.array([[1.,1.,0.],[0.,1.,1.]])
    U,s,Vt=np.linalg.svd(A)
    A1=s[0]*np.outer(U[:,0],Vt[0])
    return {'singular_values': np.round(s, 6).tolist(), 'rank1': np.round(A1, 6).tolist(),
            'rank1_error': round(float(np.linalg.norm(A-A1)), 6)}

if __name__ == "__main__":
    result = compute()
    # 같은 폴더의 results/에 JSON으로 저장한다(폴더가 없으면 만든다). 사이트 본문 숫자와 대조하는 재현 기록
    target = Path(__file__).with_name("results") / "ch11.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
