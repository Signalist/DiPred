"""Simple additive predictions. Only observed history and native forecast are inputs."""
import torch
from research.corrector_simple_baseline.model import network
from research.structured_residual.core import Corrector


def build(kind):
    return (Corrector("C") if kind in ("flat","flat_common") else network("cpu")).cuda()


def delta(model, kind, h, b, mean, scale):
    if kind in ("flat","flat_common"):
        x = (h-mean)/scale
        return model(x,x,(b-mean)/scale)*(scale if kind=="flat" else .02)
    if kind == "local":
        return model((h-mean)/scale,(b-mean)/scale)*.02
    if kind == "relative":
        center = h.mean(2,keepdim=True)
        return model((h-center)/.02,(b-center)/.02)*.02
    raise ValueError(kind)
