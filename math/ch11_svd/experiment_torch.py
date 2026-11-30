"""11장 · SVD: 같은 입력을 PyTorch로 대조하는 실험.

무엇을 재는가: experiment.py(numpy)와 같은 계산을 PyTorch로 해서 결과가 같은지 대조한다. 이 파일은 torch가 필요하다.
대상: 2x3 행렬의 특잇값, 큰 것 하나만 남긴 근사와 그 오차를 구한다.
출력: experiment.py와 같다. 장 본문 숫자와의 대응은 README로 확인 필요.
"""
import torch

def compute():
    # numpy와 같은 값을 내도록 float64를 쓴다. 소수 여섯째 자리 반올림은 float 잡음 제거용
    A=torch.tensor([[1.,1.,0.],[0.,1.,1.]],dtype=torch.float64)
    U,s,Vt=torch.linalg.svd(A)
    A1=s[0]*torch.outer(U[:,0],Vt[0])
    return {'singular_values': [round(float(v),6) for v in s], 'rank1': [[round(float(v),6) for v in row] for row in A1],
            'rank1_error': round(float(torch.linalg.norm(A-A1)),6)}

if __name__ == "__main__":
    print(compute())
