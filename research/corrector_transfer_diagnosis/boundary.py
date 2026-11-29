"""Measure which prior-window leads can influence archived CNN outputs."""
import torch

from research.corrector_incremental_factorial.core import load_head, step_row
from research.corrector_incremental_structure.model import inputs
from research.corrector_simple_baseline.fit import table

from .protocol import OUT


def boundary_support(view,models,basis):
    case=next(i for i,r in enumerate(view.data.cases) if (r["file"],r["start"])==("26700_0.h5",400))
    records=[]
    for arm in ("A0_EN","AE0_EN","AE1_EN"):
        item=models[arm]["spec"]
        cfg=item["config"]["model"]
        net=load_head(item,step_row(item,6000),basis,view.target.device).eval().requires_grad_(False)
        conv=[layer for layer in net.cnn if isinstance(layer,torch.nn.Conv3d)]
        assert len(conv)==3 and all(layer.padding_mode=="zeros" and layer.padding==(1,1,1) for layer in conv)
        radius=sum(layer.kernel_size[0]//2 for layer in conv)
        z=inputs(view,slice(case,case+1),cfg).detach().requires_grad_(True)
        y=net(z)
        for lead in (1,2,3,10,19,20):
            jac,=torch.autograd.grad(y[0,0,lead-1,16,32],z,retain_graph=True)
            current=jac[0,:10].abs().sum((0,2,3))
            history=jac[0,10:].abs().sum((0,2,3))
            for i,(a,b) in enumerate(zip(current.tolist(),history.tolist()),1):
                support=abs(lead-i)<=radius
                assert support or (a==0 and b==0)
                records.append(dict(arm=arm,lead=lead,input_lead=i,physical_lag=20+lead-i,cnn_radius=radius,
                                    zero_padding=True,geometric_support=support,current_gradient=a,history_gradient=b))
    table(OUT/"boundary_support.csv",records)
