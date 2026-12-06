"""A corrector that can learn revision utility with only one issue at inference."""

import torch
from torch import nn
from torch.nn import functional as F

from error_type_model import causal, damped_backcast, framewise, lag


ARMS = ("point", "aligned_revision", "donor_revision", "same_issue")
ANCHORS = ("strong_history", "ordinary")
TILE = (1, 8, 8)


def observed_errors(x):
    """The two four-frame signed errors are fully verified inside X."""
    pieces = []
    for cut in (12, 16):
        actual = x[:, :, cut:cut+4]
        pieces.append((actual-damped_backcast(x[:, :, :cut],4)).mean(2))
    return torch.cat(pieces,dim=1)


def tile_average(field):
    return F.avg_pool3d(field.float(), TILE)


class RevisionCorrector(nn.Module):
    def __init__(self, scale, width=14):
        super().__init__()
        self.scale = scale
        self.observed = nn.Conv2d(8,width,5,stride=2,padding=2)
        self.query = nn.Conv2d(16,width,5,stride=2,padding=2)
        self.start = nn.Conv3d(2*width,width,1)
        self.first = nn.Conv3d(width,width,3,padding=(0,1,1))
        self.later = nn.Conv3d(width,width,3,dilation=(2,1,1),padding=(0,1,1))
        self.risk = nn.Conv3d(width,1,1)
        self.decode = nn.Conv2d(2*width+1,8,3,padding=1)
        nn.init.zeros_(self.decode.weight)
        nn.init.zeros_(self.decode.bias)

    def forward(self, x, h, combo, native, anchors=ANCHORS):
        baseline = dict(zip(ANCHORS,(h,combo)))
        other = dict(zip(ANCHORS,(combo,h)))
        n = len(x)
        tag = len(anchors)
        c = torch.cat([baseline[a] for a in anchors])
        alt = torch.cat([other[a] for a in anchors])
        prefix = torch.cat([x]*tag)
        q = torch.cat([native]*tag)
        last = prefix[:,:,-1:]
        old = prefix[:,:,-5:-4]
        cue = torch.cat(((last-old).squeeze(2),(last-prefix.mean(2,True)).squeeze(2),observed_errors(prefix)),1)
        context = F.silu(self.observed((cue/self.scale).asinh()))
        time = torch.linspace(.05,1,c.shape[2],device=c.device)[None,None,:,None,None]
        lead = time.expand(len(c),1,-1,*c.shape[-2:])
        anchor = torch.cat([torch.full_like(lead[:n],ANCHORS.index(a)) for a in anchors])
        relative = (c-last,q-c,alt-c,c-lag(c,prefix,1),c-lag(c,prefix,4),q-lag(q,prefix,1),q-last)
        features = torch.cat((*(f.div(self.scale).asinh() for f in relative),lead,anchor),dim=1)
        instantaneous = F.silu(framewise(self.query,features))
        memory = context.unsqueeze(2).expand(-1,-1,c.shape[2],-1,-1)
        z = F.silu(self.start(torch.cat((instantaneous,memory),1)))
        z = z + F.silu(causal(self.first,z))
        z = z + F.silu(causal(self.later,z,spacing=2))
        raw = self.risk(z)
        risk = F.avg_pool3d(raw.float(), (1,4,4))
        coded = torch.cat((z, instantaneous, raw),1)
        delta = framewise(lambda v: F.pixel_shuffle(self.decode(v),2),coded).float()*self.scale
        return dict(zip(anchors,(c+delta).split(n))), dict(zip(anchors,risk.split(n))), z
