"""Predict an unrestricted physical correction and a trajectory-utility state."""

import torch
from torch import nn
from torch.nn import functional as F

from dense_hindcast import DenseHead, design, sample_scale


ARMS = ("point","current_utility","within_file","cross_file","motion_within_file")
ANCHORS = ("strong_history","ordinary")


class UtilityModel(nn.Module):
    def __init__(self, scale, arm, width=16):
        super().__init__()
        self.scale = scale
        self.arm = arm
        self.head = DenseHead(width)
        self.alternate = nn.Conv3d(2,12,1,bias=False)
        self.utility = nn.Conv3d(width,2,1)

    def forward(self, x, h, combo, q, error, anchors=ANCHORS):
        fields = dict(zip(ANCHORS,(h,combo)))
        others = dict(zip(ANCHORS,(combo,h)))
        n = len(x)
        count = len(anchors)
        base = torch.cat([fields[a] for a in anchors])
        alternate = torch.cat([others[a] for a in anchors])
        prefix = torch.cat([x]*count)
        native = torch.cat([q]*count)
        tag = torch.cat([q.new_full((n,),ANCHORS.index(a)) for a in anchors])
        state = x[:,:,-5:].diff(dim=2) if self.arm=="motion_within_file" else error
        features, support, _ = design(prefix,native,base,tag,torch.cat([state]*count))
        extra = self.alternate(((alternate-base)/sample_scale(prefix)).asinh())
        delta, local = self.head(features+extra,support,self.scale,return_state=True)
        future = dict(zip(anchors,(base+delta).split(n)))
        contrast = F.avg_pool3d(self.utility(local).float(),(1,4,4)).tanh()
        return future,dict(zip(anchors,contrast.split(n))),local
