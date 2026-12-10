"""Read only the six source manifests; hold the affine centers fixed for all refits."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from issued import bundle, HERE as SOURCE
from ordinary import makeunits
from fit_reverse import rates
from fit_state import device
from spatial_cycle import center_net

HERE = Path(__file__).resolve().parent
TRAIN = ('fit', 'sim_fit', 'train')
VAL = ('source_selection', 'sim_validation', 'valid')
ROLES = TRAIN + VAL


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(history):
    obj = center_net('history' if history else 'signed')
    sets = {}
    for role in ROLES:
        src = bundle(role)
        x, z, y = [v.cuda() for v in src['data']]
        with torch.no_grad():
            center = torch.cat([obj(a, b) for a, b in zip(x.split(8), z.split(8))])
        meta = src['rows']
        units = None
        if role in TRAIN:
            units = torch.as_tensor(pd.DataFrame(meta).domain.map(makeunits(src)).to_numpy(),
                                    device='cuda', dtype=x.dtype)
        sets[role] = dict(x=x, z=z, y=y, c=center, rows=meta, unit=units, rates=rates(meta))
    return sets
