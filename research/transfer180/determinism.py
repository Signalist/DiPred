"""Locate backend limitations when a bitwise deterministic training backward is required."""
import os
import torch
from .registry import *

def inspect():
    setup(42);native=Native();model=Closed(42)
    obs=Observations(episodes('train')[0]);h=obs.h
    b=native(h);c=model.delta(h,b,h,torch.zeros_like(h),0).detach().requires_grad_()
    torch.use_deterministic_algorithms(True)
    error=None
    try:
        h2=b+c;b2=differentiable(native,h2)
        z=b2+model.delta(h2,b2,h,c,1)
        torch.autograd.grad((z-obs.label(1)).square().mean(),c)
    except RuntimeError as exc:
        error=str(exc)
        if 'determin' not in error.lower():raise
    finally:torch.use_deterministic_algorithms(False)
    save(RESULTS/'retraining-diagnostic.json',dict(seed=42,deterministic_backward_passed=error is None,
        backend_message=error,torch=torch.__version__,workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG')))

if __name__=='__main__':inspect()
