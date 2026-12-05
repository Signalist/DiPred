import argparse,json
import numpy as np
import pandas as pd
import torch
from bank_twelve import AugmentedLibrary,TwelfthCombination
from weighted_twelve import WeightedTwelve
from spectral_history import SpectralHistory
from combine_data import ROOT,device,source
from extended_score import Extended

@torch.inference_mode()
def check(track):
    device();x,b,v,y,rows=source('source_selection')
    x,b,v=(q[:2].cuda() for q in (x,b,v));m=Extended(track)
    arr,p=m.predict(x,b,v)
    hw=SpectralHistory()(x)
    maxerr=lambda a,b:float((a-b).abs().max())
    errors={'field_s_vs_official':maxerr(hw,arr[:,:,11])}
    for kind in ('fforma12','stack12'):errors[kind+'_standalone']=maxerr(TwelfthCombination(kind,track)(x,b,v),p[kind])
    errors['dense12_standalone']=maxerr(WeightedTwelve(track)(x,b,v),p['weighted12_42'])
    assert max(errors.values())<2e-7,errors
    (ROOT/f'field_parity_{track}.json').write_text(json.dumps(errors,indent=2)+'\n')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('track',choices=['multi','matched']);check(a.parse_args().track)
