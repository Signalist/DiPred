"""Issue one correction from already published, target-free forecast fields."""

import argparse
from pathlib import Path

import torch

from spatial_model import SpatialCorrector, haar


ARMS=("mixed_w16","first_weighted","parallel","inherited_native","strict_history")


def network_query(observed,history,reference,rate,native=None):
    assert observed.ndim==5 and observed.shape[1:3]==(2,20)
    assert observed.shape==history.shape==reference.shape
    batch,_,steps,height,width=observed.shape
    assert height%2==width%2==0
    rate=torch.as_tensor(rate,device=observed.device,dtype=observed.dtype).reshape(batch)
    scale=observed.square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(1e-4)
    last=observed[:,:,-1:].expand_as(observed)
    absent=torch.zeros_like(observed)
    difference=absent if native is None else native-history
    physical=(observed,last,absent if native is None else native,history,reference,difference)
    q=haar(torch.cat(physical,dim=1)/scale)
    empty=q.new_zeros((batch,32,steps,height//2,width//2))
    shape=(batch,1,steps,height//2,width//2)
    time=torch.arange(1,steps+1,device=observed.device,dtype=observed.dtype).reshape(1,1,steps,1,1)/20
    dt=rate.reshape(batch,1,1,1,1)/2
    return torch.cat((q,empty,time.expand(shape),dt.expand(shape)),dim=1).contiguous(),scale


@torch.no_grad()
def issue(weight,arm,fields,device="cuda"):
    assert arm in ARMS
    required={"observed","history","rate"}
    if arm!="strict_history":
        required.add("reference")
    if arm not in ("strict_history","inherited_native"):
        required.add("native")
    if set(fields)!=required:
        raise ValueError(f"Expected fields {sorted(required)}")
    f={k:torch.as_tensor(v,device=device) for k,v in fields.items()}
    ref=f["history"] if arm=="strict_history" else f["reference"]
    query,scale=network_query(f["observed"],f["history"],ref,f["rate"],f.get("native"))
    model=SpatialCorrector(width=16).to(device).eval()
    model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    delta,_=model(query,scale,arm!="parallel")
    return ref+delta


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=ARMS)
    parser.add_argument("weights",type=Path)
    parser.add_argument("inputs",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--device",default="cuda")
    args=parser.parse_args()
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    fields=torch.load(args.inputs,map_location="cpu",weights_only=True)
    result=issue(args.weights,args.arm,fields,args.device)
    torch.save({"prediction":result.cpu()},args.output)


if __name__=="__main__":
    main()
