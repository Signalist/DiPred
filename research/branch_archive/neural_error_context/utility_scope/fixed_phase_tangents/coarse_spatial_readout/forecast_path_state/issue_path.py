"""Issue the path corrector from a precomputed forecast and observed history."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch

from path_model import MODES, PathCorrector


HERE=Path(__file__).resolve().parent
spec=spec_from_file_location("known_forecast_issue",HERE.parent/"native_reference_access"/"issue.py")
assert spec is not None and spec.loader is not None
query_generator=module_from_spec(spec)
spec.loader.exec_module(query_generator)


@torch.no_grad()
def issue(weights,mode,fields,device="cuda"):
    required={"observed","history","reference","rate","native"}
    if set(fields)!=required:
        raise ValueError(f"Expected fields {sorted(required)}")
    p={k:torch.as_tensor(v,device=device) for k,v in fields.items()}
    q,scale=query_generator.network_query(**p)
    model=PathCorrector(mode).to(device).eval()
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    delta,_=model(q,scale)
    return p["reference"]+delta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=MODES)
    p.add_argument("weights",type=Path)
    p.add_argument("inputs",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--device",default="cuda")
    args=p.parse_args()
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    fields=torch.load(args.inputs,map_location="cpu",weights_only=True)
    x=issue(args.weights,args.mode,fields,args.device)
    torch.save({"prediction":x.cpu()},args.output)


if __name__=="__main__":
    main()
