"""Calibrate signed direction magnitudes from lawful observed hindcast episodes."""
import torch
from torch import nn

from support_data import TOKEN_KEY, TOKEN_VALUE

ARMS = ("aligned_support", "misplaced_support", "unsigned_support", "activity_only")


def strip_context(features):
    # The original proposal saw the 24-channel auxiliary cross moment block.
    # Remove those label channels here so the second-stage ablation is explicit.
    return torch.cat((features[..., :19],features[..., 19+24:]),dim=-1)


def context_values(data, arm):
    if arm == "misplaced_support":
        return data["misplaced"]
    values = data["paired"]
    if arm == "activity_only":
        return torch.zeros_like(values)
    if arm == "unsigned_support":
        return torch.cat((values[...,:9].abs(),values[...,9:]),dim=-1)
    return values


class Reliability(nn.Module):
    def __init__(self, feature_width, hidden=24):
        super().__init__()
        self.query_features = nn.Sequential(nn.Conv2d(feature_width+2,hidden,1),nn.SiLU(),
            nn.Conv2d(hidden,hidden,3,padding=1),nn.SiLU())
        self.token_keys = nn.Sequential(nn.Linear(TOKEN_KEY,hidden),nn.Tanh())
        self.token_values = nn.Sequential(nn.Linear(TOKEN_KEY+TOKEN_VALUE,hidden),nn.SiLU(),
            nn.Linear(hidden,hidden),nn.Tanh())
        self.readout = nn.Sequential(nn.Linear(2*hidden,hidden),nn.SiLU(),nn.Linear(hidden,2))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, features, coefficients, scale, key, values):
        normalized = (coefficients/scale.clamp_min(1e-9)[...,None]).clamp(-1,1)
        merged = torch.cat((features,normalized),-1).movedim(-1,1).contiguous()
        request = self.query_features(merged).movedim(1,-1)
        keys = self.token_keys(key)
        scores = torch.einsum("bxyh,bxyth->bxyt",request,keys)*keys.shape[-1]**-.5
        association = scores.softmax(-1)
        token = self.token_values(torch.cat((key,values),-1))
        context = torch.einsum("bxyt,bxyth->bxyh",association,token)
        gain = 2*self.readout(torch.cat((request,context),-1)).sigmoid()
        # Keep amplitudes within the previously registered physical bound.
        updated = (coefficients*gain).clamp(-scale[...,None],scale[...,None])
        return updated,gain,association
