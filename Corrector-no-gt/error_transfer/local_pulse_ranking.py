"""Rank localized residual corrections jointly within each DiPred window."""
import torch
from torch import nn
from torch.nn import functional as F

from .local_pulse_credit import DOSE, FEATURES, FRAMES, HALVES, KINDS, MODES, REGIONS
from .local_pulse_credit_score import FEATURE_FLOOR

TAG = "local_pulse_ranking"
ARMS = ("absolute","ranked","shuffled")
WIDTH = 32
MODES_PER_CASE = len(MODES)


def split(field):
    """Expose the half-window and spatial band without losing phase or channels."""
    return field.unflatten(2,(HALVES,-1)).unflatten(-1,(REGIONS,-1)).permute(0,2,5,1,3,4,6)


def local_inputs(ctx, h, raw, prediction, prefix, lead, metadata):
    center, scale = ctx[:2]
    n, channels, _, height, width = raw.shape
    slab = split(prediction-raw)
    average = slab.mean(dim=4,keepdim=True)
    wave = slab-average
    waveforms = torch.stack((wave,wave.flip(4),average.expand_as(wave)),dim=3)
    cells = width//REGIONS
    taper = torch.sin(torch.pi*(torch.arange(cells,device=raw.device)+.5)/cells).square()
    local = waveforms*taper
    power = local.square().mean((4,5,6,7))/(REGIONS*HALVES)
    unit = scale.reshape(n,1,1,1)
    nonzero = power > (1.e-5*unit).square()
    delta = local*torch.where(nonzero,DOSE*unit/power.clamp_min(1.e-24).sqrt(),0.)[...,None,None,None,None]

    common = torch.cat(tuple((v-center)/scale for v in (h,raw,prefix))+((prediction-raw)/scale,),dim=1)
    base = split(common)
    base = F.adaptive_avg_pool3d(base.flatten(0,2),(2,2,2)).flatten(1).unflatten(0,(n,HALVES,REGIONS))
    base = base.unsqueeze(3).expand(-1,-1,-1,len(KINDS),-1)
    motion = F.adaptive_avg_pool3d((delta/unit[...,None,None,None,None]).flatten(0,3),(2,2,2))
    motion = motion.flatten(1).unflatten(0,(n,HALVES,REGIONS,len(KINDS)))
    lead_feature = raw.new_full((*power.shape,1),lead/(lead+80))
    placement = metadata.expand(n,-1,-1,-1,-1)
    out = torch.cat((base,motion,lead_feature,placement,(power/unit.square()).log1p().unsqueeze(-1)),dim=-1)
    return delta.flatten(1,3),out.flatten(1,3)


def metadata(device):
    return torch.tensor([[float(half),region/(REGIONS-1),float(kind==KINDS[0]),
                          float(kind==KINDS[1]),float(kind==KINDS[2])]
                         for half,region,kind in MODES],device=device).reshape(1,HALVES,REGIONS,len(KINDS),5)


def topology(shuffled):
    """Map physical or scrambled neighborhoods back to the original candidate indices."""
    order = torch.arange(MODES_PER_CASE).reshape(HALVES,REGIONS,len(KINDS))
    if shuffled:
        permutation = torch.tensor(((2,0,3,1),(1,3,0,2)))
        order = order.gather(1,permutation[:,:,None].expand_as(order))
    idx = torch.arange(REGIONS)
    other_half = order.flip(0)
    left = order.index_select(1,(idx-1).clamp_min(0))
    right = order.index_select(1,(idx+1).clamp_max(REGIONS-1))
    inverse = order.flatten().argsort()
    return torch.stack(tuple(i.flatten()[inverse] for i in (other_half,left,right)))


class ModeHead(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(FEATURES,WIDTH),nn.SiLU())
        self.read = nn.Sequential(nn.Linear(5*WIDTH,WIDTH),nn.SiLU(),nn.Linear(WIDTH,2))
        self.register_buffer("neighbors",topology(arm=="shuffled"),persistent=False)

    def forward(self, x):
        z = self.embed(x)
        global_state = z.mean(dim=1,keepdim=True).expand_as(z)
        context = tuple(z.index_select(1,idx) for idx in self.neighbors)
        return self.read(torch.cat((z,global_state,*context),dim=2))


def release_choice(scores, delta):
    n = len(scores)
    best, selected = scores[...,0].max(dim=1)
    batch = torch.arange(n,device=scores.device)
    positive = scores[batch,selected,1]>=0
    sign = (2*positive.to(delta.dtype)-1)*(best>0)
    chosen = delta[batch,selected]
    group = selected//len(KINDS)
    half,region = group//REGIONS,group%REGIONS
    _, c, t, h, w = chosen.shape
    area = chosen.new_zeros((n,HALVES,REGIONS,c,t,h,w))
    area[batch,half,region] = chosen*sign.reshape(n,1,1,1,1)
    return area.permute(0,3,1,4,5,2,6).reshape(n,c,HALVES*t,h,REGIONS*w)


class RankedCorrector(nn.Module):
    def __init__(self, anchor, head, mean, std):
        super().__init__()
        self.anchor = anchor
        self.head = head
        self.register_buffer("mean",mean)
        self.register_buffer("std",std)
        self.register_buffer("placement",metadata(mean.device),persistent=False)

    def prepare(self,prefix):
        return self.anchor.prepare(prefix),prefix

    def issue(self,native,context,history,t):
        ctx,prefix = context
        raw,a,b = self.anchor.issue(native,ctx,history,t)
        if t==0:
            return raw,a,b
        delta,x = local_inputs(ctx,history,raw,raw+a+b,prefix,t,self.placement)
        scores = self.head(((x-self.mean)/self.std.clamp_min(FEATURE_FLOOR)).clamp(-10,10))
        return raw,a,b+release_choice(scores,delta)
