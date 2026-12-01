"""Capacity-matched training-data control for the forced-wake source operator."""
import hashlib
import json
from pathlib import Path
from types import FunctionType

import numpy as np
import torch
from torch import nn
from long_piv import backbone
from long_piv.vendor.fourier2d import FNO2d
from complement.data import SEEDS, records, read
from reliability.backbone import configure

ROOT = Path(__file__).resolve().parent
MODELS = ROOT/'models'
OUT = ROOT/'results'


class SmallFourier(backbone.FourierForecast):
    def __init__(self):
        nn.Module.__init__(self)
        self.operator = FNO2d([4,4], [4,4], width=8, layers=[8]*3, fc_dim=24,
                              in_dim=42, out_dim=40, pad_ratio=[.10,.10])
        nn.init.normal_(self.operator.fc3.weight, std=.002)
        nn.init.zeros_(self.operator.fc3.bias)
        y,x = torch.meshgrid(torch.linspace(-1,1,32), torch.linspace(-1,1,64), indexing='ij')
        self.register_buffer('coordinates',torch.stack([x,y])[None])


def path(domain, seed):
    return MODELS/f'small_{domain}_{seed}.pt'


def train():
    configure()
    domain='forced'
    rows=[dict(r,start=s) for r in records('forced_fit') for s in np.linspace(0,3730,6,dtype=int)]
    data=read(rows,0,260)
    # Share the exact chunk sampler, optimizer and 1/2/4-block unrolled training with the big operator.
    scope=dict(backbone.train.__globals__, FourierForecast=SmallFourier, RESULTS=OUT, path=path)
    trainer=FunctionType(backbone.train.__code__,scope)
    for seed in SEEDS:
        trainer(domain,seed,data)
    model=SmallFourier().cuda()
    model.load_state_dict(torch.load(path(domain,42)))
    model.eval().requires_grad_(False)
    h=data[:1,:,:20].clone().requires_grad_(True)
    output=model(model(h))
    grad=torch.autograd.grad(output.square().mean(), h)[0]
    assert torch.isfinite(grad).all() and grad.norm()>0 and not any(p.requires_grad for p in model.parameters())
    logs=dict(source='forced_fit',files=len(records('forced_fit')),prefixes=len(rows),steps=backbone.STEPS,
              widths=[8,8,8],modes=[4,4],seeds=list(SEEDS),capacity_choices=1,
              common_training_code_sha256=hashlib.sha256(Path(backbone.__file__).read_bytes()).hexdigest(),
              frozen_two_window_input_gradient_l2=float(grad.norm()),all_parameters_frozen_at_inference=True)
    (OUT/'small_training.json').write_text(json.dumps(logs,indent=2)+'\n')


if __name__=='__main__':
    train()
