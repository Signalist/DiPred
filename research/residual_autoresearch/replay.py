"""Separate equality of trained weights, physical predictions and deterministic retraining."""
import contextlib
import tempfile
from pathlib import Path
from unittest.mock import patch
import torch
from research.temporal_residual.data import simple
from . import state_train
from .state import State
from .record import OUT,MODELS,experiment,write,sha


def refit(root,fit,val):
    root.mkdir()
    with patch.object(state_train,"OUT",root),patch.object(state_train,"MODELS",root),patch.object(state_train,"experiment",lambda *a:contextlib.nullcontext({})):
        state_train.train("S-LT",271,400,fit,val)
    return torch.load(root/"S-LT-271-400.pt",map_location="cpu")["model"]


@torch.no_grad()
def physical(original,replica,val):
    a,b=State("S-LT").cuda(),State("S-LT").cuda();a.load_state_dict(original);b.load_state_dict(replica)
    sums=torch.zeros(3,dtype=torch.float64,device="cuda");count=0
    for x,y in zip(val[0].split(6),val[1].split(6)):
        p=a(x).double()*.02;q=b(x).double()*.02;y=y.double()*.02
        sums+=torch.stack([(p-q).square().sum(),(p-y).square().sum(),(q-y).square().sum()]);count+=p.numel()
    v=sums.cpu().numpy()/count
    return dict(physical_rms_difference=float(v[0]**.5),original_mse=float(v[1]),refit_mse=float(v[2]),relative_mse_change=float(v[2]/v[1]-1))


def main():
    source=MODELS/"S-LT-271-400.pt";original=torch.load(source,map_location="cpu")["model"]
    cfg=dict(head_seed=271,simple_seed=42,steps=400,deterministic_pair=True,original_rms_tolerance=1e-6,relative_mse_tolerance=1e-4)
    with experiment("REFIT-FUNCTION","REFIT-S-LT-271-400","Compare deterministic refits and physical outputs of archived training",cfg) as cost:
        spec=simple(42);fit=state_train.dataset("fit",spec);val=state_train.dataset("validation",spec)
        with tempfile.TemporaryDirectory() as tmp:
            legacy=refit(Path(tmp)/"original-kernels",fit,val)
            torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
            first=refit(Path(tmp)/"first",fit,val);second=refit(Path(tmp)/"second",fit,val)
        errors={k:float((legacy[k]-v).abs().max()) for k,v in original.items()}
        repeat=max(float((first[k]-v).abs().max()) for k,v in second.items())
        metrics=physical(original,legacy,val)
        result=dict(original_sha=sha(source),max_abs_by_tensor=errors,original_tensors_exact=all(v==0 for v in errors.values()),
            deterministic_pair_max_abs=repeat,deterministic_pair_exact=(repeat==0),**metrics,**cfg)
        write(OUT/"refit.json",result);cost["result"]="refit.json"
        assert repeat==0,repeat
        assert metrics["physical_rms_difference"]<=cfg["original_rms_tolerance"]
        assert abs(metrics["relative_mse_change"])<=cfg["relative_mse_tolerance"]


if __name__=="__main__":main()
