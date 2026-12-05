"""Check the normal equations with independent double-precision residual arithmetic."""
import json
import torch
from unittest.mock import patch
from fit_state import device
from adapt_issue import restore_adapt
from adapt_score import data
from adapt_model import ROOT
@torch.inference_mode()
def main():
    device();_,d=next(data('source_selection'))
    p=[d[k][:2] for k in ('x','b','v')];m=restore_adapt('process',42,'');out=[]
    old=torch.linalg.solve
    def spy(a,b):
        x=old(a,b)
        if a.ndim==6 and a.shape[-1]==20:
            A=a.double();B=b.double();X=x.double()
            # The explicit CPU check avoids device matmul precision-policy differences.
            xx=old(A.cpu(),B.cpu());aa=A.cpu();bb=B.cpu()
            rel=lambda r,x:float(r.abs().max()/x.abs().max().clamp_min(1e-15))
            out.append(dict(tf32=torch.backends.cuda.matmul.allow_tf32,precision=torch.get_float32_matmul_precision(),
                cpu64_res=rel(aa@X.cpu()-bb,bb),gpu64_res=rel(A@X-B,B),gpu32_res=rel(a@x-b,b),
                cpu64_solution_delta=rel(xx-X.cpu(),xx),self_cpu64_res=rel(aa@xx-bb,bb),lambda_min=float(torch.linalg.eigvalsh(aa).min()),
                lambda_max=float(torch.linalg.eigvalsh(aa).max()),solve_dtype=str(x.dtype),a_shape=list(a.shape)))
        return x
    with patch('torch.linalg.solve',spy):m(*p)
    (ROOT/'solver_audit.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
