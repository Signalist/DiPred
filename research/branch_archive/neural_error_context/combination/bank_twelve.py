"""The identical new history predictor appended to the previous eleven forecast controls."""
import json
import sys
import numpy as np
import torch
from combine_data import ROOT,Library,meta,expand_weights
from combine_fit import soft,xgb
from spectral_state import terms,Transfer

TWELFTH='spectral_history'


class AugmentedLibrary(Library):
    def __init__(self):
        super().__init__()
        self.histonly=Transfer('x_only').cuda().eval()
        self.histonly.load_state_dict(torch.load(ROOT.parent/'spec_x_only_orig_42.pt',map_location='cuda')['weights'])

    @torch.inference_mode()
    def __call__(self,x,b,v):
        arr,fields,inv=super().__call__(x,b,v)
        h=arr[:,:,8]
        _,f,p,rms=terms(x,inv,h,inv)
        hist=inv+torch.fft.irfft2(self.histonly(f,p)*rms,s=x.shape[-2:],norm='ortho')
        return torch.cat((arr,hist[:,:,None]),2),fields,inv


def full_or_subset(a,k):
    if k==12:return a
    return np.concatenate((a[...,:k],a[...,12:12+k],a[...,24:]),-1)


class TwelfthCombination:
    """Raw [B,2,20,32,64] physical tensors in, one physical forecast per sample out."""
    def __init__(self,arm='stack12',track='multi'):
        if track not in ('multi','matched') or arm not in ('fforma12','stack12'):raise ValueError((track,arm))
        self.lib=AugmentedLibrary();self.tree=xgb.Booster(params={'nthread':2})
        self.tree.load_model(str(ROOT/track/f'combine_{arm}.json'));self.tree.set_param({'nthread':2})

    @torch.inference_mode()
    def __call__(self,x,b,v):
        arr,f,_=self.lib(x,b,v);z=meta(x,arr,f).cpu().numpy()
        p=soft(self.tree.inplace_predict(np.ascontiguousarray(z.reshape(-1,z.shape[-1])),predict_type='margin'))
        w=torch.from_numpy(p.reshape(*z.shape[:-1],12)).to(x.device)
        return (arr*expand_weights(w)).sum(2)
