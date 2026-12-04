"""Estimate the residual after Direct from local single-forecast features."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import pandas as pd
from driven import SPEEDS, motion_context, move
from modes import ROOT as PARENT
from state_data import UNIT

ROOT=Path(__file__).resolve().parent
AGES=(7,6,5,4)

def inputs(pixel):
    # Parent format: physical component and spatial coordinates folded together.
    return pixel[:,:,:4,:].reshape(-1,2,32,64,80).permute(0,1,4,2,3).contiguous()

class Source(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm=arm
        self.encode=nn.Conv2d(80,48,1)
        self.mix=nn.Conv2d(48,48,1)
        self.out=nn.Conv2d(48,20,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,x):
        n=x.size(0)
        h=F.silu(self.encode(x.flatten(0,1)))
        if self.arm=='local':
            padded=F.pad(h[:,24:],(1,1,1,1),mode='replicate')
            chunks=[h[:,:24]]
            for k,(dy,dx) in enumerate((a,b) for a in range(3) for b in range(3) if (a,b)!=(1,1)):
                chunks.append(padded[:,3*k:3*k+3,dy:dy+32,dx:dx+64])
            h=torch.cat(chunks,1)
        return self.out(F.silu(self.mix(h))).reshape(n,2,20,32,64)*UNIT


def speeds(pixel):
    return pixel.new_tensor(SPEEDS)[motion_context(pixel)[:,:len(SPEEDS)].argmax(-1)]


def coefficients(state='true_previous',target='after_direct'):
    table=pd.read_csv(PARENT/'carrier_coefficients.csv')
    row=table.query("state==@state and target==@target and policy=='history_speed'").iloc[0]
    return tuple(float(row[f'lag{lag}']) for lag in AGES)


def transported(source,speed,weights):
    total=torch.zeros_like(source)
    for lag,weight in zip(AGES,weights):
        # No source exists before the forecast origin. Sum only available terms.
        seq=source[:,:,:-lag]
        offset=(speed*lag)[:,None].expand(-1,seq.size(2))
        total[:,:,lag:]+=weight*move(seq,offset)
    return total
