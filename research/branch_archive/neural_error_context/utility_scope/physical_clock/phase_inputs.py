"""Retrained control with auxiliary signed errors removed and input width preserved."""
import torch

NO_SUPPORT = "center_no_support"
MISPAIRED_SUPPORT = "center_mispaired_support"
CONTEXT_CONTROLS=(NO_SUPPORT,MISPAIRED_SUPPORT)


def readout_input(features,arm):
    if arm not in CONTEXT_CONTROLS:
        return features
    cross=features[...,19:43]
    block=torch.zeros_like(cross) if arm==NO_SUPPORT else cross.roll((1,2),dims=(1,2))
    return torch.cat((features[...,:19],block,features[...,43:]),dim=-1)
