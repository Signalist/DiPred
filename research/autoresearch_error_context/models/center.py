"""Reissue the source champion from observations for fits whose cache stores only endpoints."""
import torch
_engine=None

@torch.inference_mode()
def affine_center(z):
    if 'affine' in z['p']:return z['p']['affine'].cuda()
    global _engine
    if _engine is None:
        from release import Endpoints
        _engine=Endpoints()
    x=z['x'].cuda()
    b,v=_engine.bv(x)
    return _engine.aff.from_fields(x,_engine.bank(x,b,v))
