"""Deploy the unchanged spatial affine architecture with legal candidates and no family metadata."""
import torch
from risk_data import HERE
from affine_stack import Affine
from history import experts


def field_bank(h,b,v,library,route,history):
    if route=='issued':
        return library[:,:,[0,1,2,3,3,2,1]] if history else library
    base=h[:,:,[0,1,5,3,4]]
    if history:
        return torch.cat((base,h[:,:,2:3],h[:,:,:1]),2)
    return torch.cat((base,v[:,:,None],b[:,:,None]),2)


def model():
    m=Affine()
    torch.nn.init.zeros_(m.logits[-1].weight)
    torch.nn.init.zeros_(m.logits[-1].bias)
    return m
