"""Single-stage residual prediction with a causal explicit endpoint path."""
import torch

from research.corrector_cross_window_spacetime.model import historical_residual, network
from research.corrector_residual_feedback.model import base, encode


def design(observed, native, norm, scale, branch, history):
    current = base(observed, native, norm)
    if branch=="CR0":
        zero = torch.zeros_like(observed)
        return encode(current, (zero, zero, zero), (0,0,0), scale)
    assert history.shape==observed.shape
    if branch=="R-local":
        return encode(current, (history, history, history), (1,0,0), scale)
    assert branch=="R-endpoint"
    last=history[:, :, -1:]
    trend=last-history[:, :, -2:-1]
    return encode(current, (history, last.expand_as(history), trend.expand_as(history)), (1,1,1), scale)


def features(data, study, scale):
    history=historical_residual(data.x, data.previous_p)
    return history, {b:design(data.x,data.p,study.norm,scale,b,history)
                     for b in ("CR0","R-local","R-endpoint")}
