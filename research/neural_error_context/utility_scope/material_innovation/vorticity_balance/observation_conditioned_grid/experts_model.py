"""Learn an observation-conditioned mixture of two trainable signed vector heads."""

import torch
from torch import nn

from actual_transfer_model import ActualPredictorReadout
from conditioned_model import CONTEXT_DIM
from fit_predictor_span import project

ARMS = ("expert_aligned","expert_motion","expert_clock","expert_frozen")
CONTEXT = dict(expert_aligned="conditioned",expert_motion="motion_fingerprint",
               expert_clock="clock_only",expert_frozen="conditioned")


class ResidualExperts(nn.Module):
    def __init__(self, measured, numerical, freeze=False):
        super().__init__()
        self.experts = nn.ModuleList((ActualPredictorReadout(),ActualPredictorReadout()))
        for model, state in zip(self.experts,(measured,numerical)):
            model.load_state_dict(state)
            model.requires_grad_(not freeze)
        self.mixer = nn.Sequential(nn.Linear(CONTEXT_DIM+1,24),nn.SiLU(),nn.Linear(24,20))
        self.gains = nn.Parameter(torch.zeros(2))
        nn.init.zeros_(self.mixer[-1].weight)
        nn.init.zeros_(self.mixer[-1].bias)

    def forward(self, item, i, arm):
        q,s,r,v,d = item.fine.reading(i,0,"pooled_free")
        context = item.context(i,CONTEXT[arm])
        fields = [h(q,s,r,v,d,"pooled_free")[1] for h in self.experts]
        rating = self.mixer(context).sigmoid()
        choice = rating[:,None,:,None,None]
        gain = 1.5*(5*self.gains).tanh()
        vector = gain[0]*choice*fields[0]+gain[1]*(1-choice)*fields[1]
        corrected = project(vector,d,item.fine.native[i]-item.fine.centers[i,1])
        return v+corrected, corrected, rating


@torch.inference_mode()
def predict(model, item, arm):
    i = torch.arange(len(item),device=item.normalized.device)
    results = [model(item,ids,arm) for ids in i.split(8)]
    return tuple(torch.cat(v) for v in zip(*results))
