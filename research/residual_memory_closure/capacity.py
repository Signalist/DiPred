"""Count fitted coefficients and dense multiply-accumulates on one actual source window."""
import pandas as pd
import torch
from torch import nn
from research.temporal_residual.data import CACHE
from .common import MODELS,OUT
from .model import Closure
from .regional import Regional


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    x,b=torch.load(CACHE/"validation.pt",map_location="cpu");h=x[:1,:,:20].contiguous();b=b[:1]
    rows=[]
    for kind,width in [("FULL",32),("POOL",32),("FULL",64),("CARRY",32),("RESET",32),("OPEN",32),("DAMP",32),
                       ("RFULL",32),("RPOOL",32),("RTIED",32),("RLOW",32),("RSHRINK",32)]:
        regional=kind.startswith("R") and kind!="RESET"
        head=Regional(kind) if regional else Closure(kind,width)
        counts=[]
        def count(layer,args,result):
            counts.append(result.numel()*(layer.in_channels//layer.groups)*layer.kernel_size[0]*layer.kernel_size[1])
        hooks=[m.register_forward_hook(count) for m in head.modules() if isinstance(m,nn.Conv2d)]
        head.correct(h,b,b)
        for hook in hooks:hook.remove()
        gradient_params=sum(v.numel() for v in head.parameters())
        reg=(1 if kind=="RTIED" else 16)*(110 if kind=="RLOW" else 200)*40 if regional else 0
        rows.append(dict(kind=kind,width=width,gradient_parameters=gradient_params,jointly_fitted_normal_equations=reg,
                         new_coefficients=gradient_params+reg,release_conv_macs=sum(counts),
                         regional_matrix_macs=32*64*200*40 if regional else 0,latent_values_carried=(width//2)*8*16 if kind in ("CARRY","OPEN","DAMP") else 0,
                         physical_temporal_coordinates_before_normalization=30 if kind in ("POOL","RPOOL","RLOW") else 120,
                         inactive_measurement_parameters=0 if regional else head.measurement.weight.numel()))
    pd.DataFrame(rows).to_csv(OUT/"capacity.csv",index=False)
if __name__=="__main__":main()
