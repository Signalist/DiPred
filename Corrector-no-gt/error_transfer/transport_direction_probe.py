"""Check whether local registration helps identify signed downstream error responses."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from flow import CHECKPOINT, Native, sha
from .data import Episodes
from .matched_full_score import load
from .signed_child_response import (BATCH, R, STEPS, RESPONSE_FLOOR, collect, fit,
                                    physically_balanced, score, summarize)
from .transport_split_corrector import ARMS, LAGS, ORDER, PATCH, WIDTH, observed_fields

TAG = "transport_direction_probe"


class RegisteredDirection(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.encode = nn.Conv3d(8,WIDTH,3,stride=(1,2,2),padding=1)
        self.geometry = nn.Conv3d(12,WIDTH,1)
        self.read = nn.Sequential(nn.Conv3d(WIDTH,WIDTH,(3,1,1),padding=(1,0,0)),nn.SiLU(),nn.Conv3d(WIDTH,2,1))
        nn.init.normal_(self.read[-1].weight,std=.05)
        nn.init.zeros_(self.read[-1].bias)
        self.register_buffer("order",torch.tensor(ORDER),persistent=False)

    def forward(self, v):
        fields, center = v.split((8,2),1)
        # Restore the common velocity origin already visible in the prefix.
        # Both fields are already divided by that prefix's physical unit.
        raw = fields[:,2:4]+center
        history = fields[:,:2]+center
        cues = observed_fields(raw,history,1.,self.arm,self.order)
        z = self.encode(fields.contiguous(memory_format=torch.channels_last_3d))
        return self.read(F.silu(z+self.geometry(cues).repeat_interleave(2,3).repeat_interleave(2,4)))


def augment(bank, core):
    prefixes, h, v, targets, children = bank
    center, unit = core.prepare(prefixes)[:2]
    augmented = torch.cat((v,(center/unit).expand(-1,-1,v.shape[2],-1,-1)),1)
    return prefixes,h,augmented,targets,children


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    native=Native()
    core,digest,_=load(native,"independent",args.seed)
    core.requires_grad_(False)
    source=Episodes("dipred","fit")
    source_keys,old_bank,source_budget=collect(native,core,source,"fit")
    bank=augment(old_bank,core)
    del old_bank
    groups, held=physically_balanced(source_keys)
    cfg=dict(seed=args.seed,core=digest,backbone=sha(CHECKPOINT),code=sha(Path(__file__)),
             training_source=sha(Path(__file__).with_name("signed_child_response.py")),
             geometry_source=sha(Path(__file__).with_name("transport_split_corrector.py")),
             order=ORDER,lags=LAGS,patch=PATCH,held_re=held,source=source_budget,steps=STEPS,
             batch=BATCH,response_floor=RESPONSE_FLOOR,training_calls_per_arm=8*BATCH*STEPS)
    readers={arm:fit(native,core,bank,groups,args.seed,arm,cfg,reader_factory=RegisteredDirection,
                     tag=TAG,reverse_output=False) for arm in ARMS}
    dev=Episodes("dipred","dev")
    dev_keys,old_bank,dev_budget=collect(native,core,dev,"dev")
    dev_bank=augment(old_bank,core)
    del old_bank
    subsets=[("dev",dev_keys,dev_bank)]
    mask=source_keys.condition.isin(held)
    for role,keep in (("fit",~mask),("held_re",mask)):
        indices=torch.tensor(source_keys.index[keep].to_list(),device="cuda")
        subsets.append((role,source_keys.loc[keep].reset_index(drop=True),tuple(v[indices] for v in bank)))
    tables, counts=[], {}
    for role,keys,samples in subsets:
        rows,counts[role]=score(native,core,readers,samples,keys,role,arms=ARMS,reverse_output=False)
        tables.append(rows)
    result=pd.concat(tables)
    result.to_csv(R/f"{TAG}_files.csv.gz",index=False)
    (R/f"{TAG}_{args.seed}_budget.json").write_text(json.dumps(dict(**cfg,dev=dev_budget,evaluation_calls=counts),
                                                               indent=2)+"\n")
    summarize(result,tag=TAG,arms=ARMS)
