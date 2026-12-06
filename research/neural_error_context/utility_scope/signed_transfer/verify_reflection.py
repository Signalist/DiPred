"""Check the learned reflection constraint on physical source velocity."""
import argparse
import json
from pathlib import Path

import torch

from direction_data import HERE,device,prepare,by_ref,features_from
from reflection_alignment import GROUP,ReflectionInnovation,transform,vectors
from alignment_inputs import DIRECTION

def field(x,swap):
    rows,cols=swap
    axes=tuple(i for i,v in ((3,rows),(4,cols)) if v)
    b=x.flip(axes) if axes else x
    return b*b.new_tensor([1-2*cols,1-2*rows])[None,:,None,None,None]

def support(data,swap):
    rows,cols=swap
    x=data.flip([i for i,v in ((4,rows),(5,cols)) if v])
    factors=x.new_tensor([1-2*cols,1-2*rows])[None,None,None,:,None,None]
    x=x.clone()
    for ids in (slice(6,8),slice(8,10)):
        x[:,:,:,ids]*=factors
    return x

@torch.inference_mode()
def run(out,seed,steps):
    device()
    raw=prepare("sim_validation")
    x,s,q=[raw[k][:4].cuda().float() for k in ("x","support","refs")]
    ref=by_ref(q)
    untransformed=features_from(x,s,ref)
    checks=[]
    for a in ("free","history_free"):
        k=DIRECTION.get(a,0)
        st=torch.load(out/f"{a}_{seed}_{steps}.pt",map_location="cpu")
        assert st["issue_operator"]=="reflection"
        model=ReflectionInnovation(st["width"],a).cuda().eval()
        model.load_state_dict(st["weight"])
        f=[untransformed[m][:,k] for m in ("mag","odd","u")]
        scale=untransformed["unit"]
        y=model(*f,scale)
        for swap in GROUP:
            target=features_from(field(x,swap),support(s,swap),{n:field(v,swap) for n,v in ref.items()})
            observed=[target[n][:,k] for n in ("mag","odd","u")]+[target["unit"]]
            expected=transform(*f,scale,swap)
            feat_max=[float((u-v).abs().max()) for u,v in zip(observed,expected)]
            equivariance=float((model(*expected)-vectors(y,*swap)).abs().max())
            real_delta=float((model(*observed)-vectors(y,*swap)).abs().max())
            assert max(feat_max)<.008 and equivariance<1e-6 and real_delta<3e-5,(a,swap,feat_max,equivariance,real_delta)
            checks.append(dict(arm=a,rows=swap[0],cols=swap[1],representation_max=feat_max,
                               output_exact_transform_max=equivariance,output_physical_transform_max=real_delta))
    (out/"equivariance.json").write_text(json.dumps(dict(windows=4,role="sim_validation",data=checks),indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=1800)
    p.add_argument("--out",type=Path,default=HERE/"reflection")
    args=p.parse_args()
    run(args.out,args.seed,args.steps)
