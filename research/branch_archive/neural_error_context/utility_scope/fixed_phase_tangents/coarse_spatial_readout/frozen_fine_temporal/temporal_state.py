"""Matched spatial state and direct temporal convolution over issued forecasts."""

import torch
from torch import nn
from torch.nn import functional as F

from hidden_resolution import block_mean, detailed, grow

ARMS = {
    "convolution": ("convolution","aligned"),
    "state_one": ("state_one","aligned"),
    "state_four": ("state_four","aligned"),
    "convolution_misaligned": ("convolution","misaligned"),
}


@torch.no_grad()
def temporal_features(fields, auxiliary, frozen, build_control=True):
    x,b,h = (fields[k].cuda() for k in ("x","b","h"))
    v = frozen.cuda()
    context, _, scale = detailed(({**fields,"hidden":v},None,auxiliary))
    terminal = x[:,:,-1:]
    clock = x.new_tensor([r["rate"] for r in fields["rows"]])[:,None,None,None,None]

    def difference(k):
        return torch.diff(torch.cat((terminal,k),dim=2),dim=2)

    dv = difference(v)
    induced = torch.cat((difference(b)-dv, difference(h)-dv, dv),dim=1)
    small = F.avg_pool3d(induced / (clock * scale), (1,2,2))
    path = (small - block_mean(small)).asinh()
    queries = dict(aligned=torch.cat((context["aligned"],path),1))
    if build_control:
        displaced = path.roll(5,dims=2)
        torch.testing.assert_close(displaced.square().sum((1,2,3,4)),path.square().sum((1,2,3,4)),
                                   rtol=3e-6,atol=2e-7)
        queries["misaligned"] = torch.cat((context["aligned"],displaced),1)
    return queries,v,scale


class FineTemporalState(nn.Module):
    def __init__(self,width=12):
        super().__init__()
        if width % 4:
            raise ValueError("Width must be divisible by the number of distinct lag groups")
        self.spatial = nn.Conv3d(54,width,(1,3,3),padding=(0,1,1))
        self.window = nn.Linear(20,20,bias=False)
        self.transition = nn.Conv3d(2*width,width,(1,3,3),padding=(0,1,1))
        self.readout = nn.Conv3d(2*width,4,1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)
        self.lanes = width//4

    def sequential(self, issued, initial, lags):
        history = [initial]*4
        for feature in issued.split(1,dim=2):
            prior = torch.cat([history[-lag][:,i*self.lanes:(i+1)*self.lanes]
                               for i,lag in enumerate(lags)],dim=1)
            history.append(self.transition(torch.cat((feature,prior),1)).tanh())
        return torch.cat(history[4:],2)

    def parallel(self, issued, initial):
        window = torch.cat((initial.expand(-1,-1,4,-1,-1),issued),2)
        # The lag groups form a causal temporal convolution on a finite input window.
        delays = [z[:,:,4-lag:24-lag] for lag,z in enumerate(window.split(self.lanes,1),1)]
        return self.transition(torch.cat((issued,*delays),1)).tanh()

    def evolution(self,query,mode):
        now = F.silu(self.spatial(query))
        full = self.window(now.movedim(2,-1)).movedim(-1,2)
        given = F.silu(now + full)
        initial = given.mean(2,keepdim=True)
        if mode == "convolution":
            state = self.parallel(given,initial)
        elif mode in ("state_one","state_four"):
            lags = (1,1,1,1) if mode=="state_one" else (1,2,3,4)
            state = self.sequential(given,initial,lags)
        else:
            raise ValueError(f"Invalid temporal path {mode}")
        return given,state

    def forward(self,query,anchor,scale,mode):
        given,state=self.evolution(query,mode)
        middle,fine = self.readout(torch.cat((given,state),1)).split(2,1)
        middle = grow(F.avg_pool3d(middle,(1,2,2)),2)
        low = grow(F.avg_pool3d(fine,(1,2,2)),2)
        fine_detail = (middle-block_mean(middle))+(fine-low)
        return anchor + grow(fine_detail,2)*scale,state
