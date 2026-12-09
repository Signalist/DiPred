"""Apply a learned local field correction to already issued legal forecasts."""

import argparse
from pathlib import Path

import torch

from differential_data import Support
from local_corrector import LocalCorrector, MODES, assemble, observed_features


EXTRA=("direct_raw","direct_signed","direct_shifted")


@torch.no_grad()
def issue(weights,method,inputs,helper=None):
    keys={"observed","rate","native","history","anchor"}
    if set(inputs)!=keys:
        raise ValueError(f"Expected fields {sorted(keys)}")
    x,b,h,a=(torch.as_tensor(inputs[k],device="cuda",dtype=torch.float32) for k in
             ("observed","native","history","anchor"))
    rate=torch.as_tensor(inputs["rate"],device="cuda")
    assert x.shape==b.shape==h.shape==a.shape
    assert x.ndim==5 and x.shape[1:]==(2,20,32,64)
    helper=Support() if helper is None else helper
    q=assemble(x,b,h,a,rate,observed_features(x,rate,helper))
    if method=="direct_raw":
        q["backtest"]=torch.zeros_like(q["backtest"])
    if method=="direct_shifted":
        e=q["backtest"]
        q["backtest"]=e.roll((max(1,e.shape[-2]//4),max(1,e.shape[-1]//2)),dims=(-2,-1))
    mode="parallel_direct" if method in EXTRA else method
    model=LocalCorrector(mode).cuda().eval()
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    return model(**q).cpu()


def main():
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method",choices=MODES+EXTRA)
    parser.add_argument("weights",type=Path)
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    p=torch.load(a.input,map_location="cpu",weights_only=True)
    torch.save({"prediction":issue(a.weights,a.method,p)},a.output)


if __name__=="__main__":
    main()
