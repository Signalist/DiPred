"""Recover the exact ordinary SimpleRes refit on newly issued native fields."""

import json

import torch

from fit_state import restored
from revision_data import REFS
from state_data import OUT, UNIT


ISSUED_REFS = (*REFS, "simple_release")


@torch.inference_mode()
def compare_simple(pool):
    normal = json.loads((OUT/"cache.json").read_text())["normalization"]
    x = pool["x"]
    mean = x.new_tensor(normal["mean"]).reshape(1,2,1,1,1)
    std = x.new_tensor(normal["std"]).reshape(1,2,1,1,1)
    q = pool["native"]
    model = restored("simple_fit",42)
    result = []
    for xpart,qpart in zip(x.split(8),q.split(8)):
        result.append(qpart+UNIT*model.encoder((xpart-mean)/std,(qpart-mean)/std))
    pool["simple_release"] = pool["simple_refit"]
    pool["simple_refit"] = torch.cat(result)
    assert pool["simple_refit"].isfinite().all()
