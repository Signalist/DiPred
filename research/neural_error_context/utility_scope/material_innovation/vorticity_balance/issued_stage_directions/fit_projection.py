"""Train stage-coordinate observed support with matched targets and energy controls."""
import argparse
from time import perf_counter

import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file,write
from data_band import MatchedWindows
from episode_model import UNIT
from fit_episode import FITS,strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt,verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_stage import ROOT,STEPS,split_utility
from hidden_cache import HiddenArchive,RECORD,tensor_keys
from medium_matching import matched_ids
from probe_directions import pack
from projected_stage import MODES,ProjectedDirection
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from stage_geometry import stitch
from train_prefix import configure


def use(data,ix,arm):
    return (*data.view(ix,"stage_updates"),arm)


@torch.inference_mode()
def predict(model,data,arm):
    buffer=[tuple(a.cpu() for a in model(*use(data,ix,arm))) for ix in torch.arange(len(data)).split(8)]
    return tuple(torch.cat(v) for v in zip(*buffer))


def train(path,source,target,steps,held,mode,identity,smoke):
    if not smoke and (path/"receipt.json").exists():
        assert verify(path)["definition"]==identity and read_json(path/"order.json")==steps
        return
    torch.manual_seed(42)
    net=ProjectedDirection().cuda()
    optim=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.001)
    start=perf_counter()
    raw,val=[],[]
    for k,idx in enumerate(steps,1):
        delta,along,free,coef=net(*use(source,idx,mode))
        point=source.anchor[idx]+delta
        risk=(point-target[idx]).square()
        optim.zero_grad(set_to_none=True)
        (risk.mean()/UNIT**2).backward()
        g=nn.utils.clip_grad_norm_(net.parameters(),.8)
        g1=net.response[0].weight.grad.norm()
        g2=net.visible[0].weight.grad.norm()
        if k==1:
            assert torch.equal(point,source.anchor[idx]) and net.response[-1].weight.grad.norm()>0
        if k==2:
            assert g1>0 and g2>0
        optim.step()
        row=(risk.mean(),risk[:,:,:1].mean(),risk[:,:,:5].mean(),risk[:,:,-5:].mean(),delta.square().mean(),
             along.square().mean(),free.square().mean(),coef.var(),g,g1,g2)
        raw.append([k,*torch.stack(row).detach().cpu().tolist()])
        if not smoke and k in STEPS:
            torch.save(net.state_dict(),path/f"step{k}.pt")
        if not smoke and k in (120,*STEPS):
            for p,x in held:
                loss=(x.anchor.cpu()+predict(net,x,mode)[0]-p.data["y"].cpu()).square().mean((1,3,4))
                original=pd.DataFrame(loss.numpy()).groupby(p.data["rows"].file.to_numpy()).mean().mean()
                val.append([k,p.scope,original.mean(),original.iloc[0],original.iloc[:5].mean(),original.iloc[-5:].mean()])
    if smoke:
        return
    tags=["step","mse","first","early5","late5","increment_energy","direction_energy","free_energy",
          "coefficient_variance","gradient","projection_gradient","direct_gradient"]
    trace=pd.DataFrame(raw,columns=tags)
    assert trace.notna().all().all()
    trace.to_csv(path/"train.csv",index=False)
    pd.DataFrame(val,columns=["step","scope","mse","first","early5","late5"]).to_csv(path/"validation.csv",index=False)
    write(path/"order.json",steps)
    save_receipt(path,"receipt.json",definition=identity,updates=len(steps),seconds=perf_counter()-start,
                 parameters=sum(p.numel() for p in net.parameters()),new_native_denoises=0,new_confirmation_opened=0)


def run(role,smoke):
    torch.backends.cuda.matmul.allow_tf32=False
    bank,archive=MatchedWindows(),HiddenArchive()
    prior=FITS/f"{role}_prefix_42_480"
    out=ROOT/"projected"/f"{role}_42"
    info=out/"definition.json"
    signature=dict(code={s:sha_file(ROOT/s) for s in ("fit_projection.py","projected_stage.py","PROJECTED.md")},
                   data=bank.provenance,native=sha_file(RECORD/"receipt.json"),frozen=sha_file(prior/"receipt.json"),
                   role=role,arms=list(MODES))
    if not smoke:
        out.mkdir(exist_ok=True,parents=True)
        if not info.exists():
            write(info,signature)
        assert read_json(info)==signature
    values,utility,terms,fits=[],[],[],{}
    for f,_ in enumerate(FOLDS):
        a,b,targets,matches,_,cutoff,*_=bank.fold(f)
        n=len(a.data["rows"])
        IDs=matched_ids(matches,n)
        parts=[(a,IDs["measured"]),(b,[i-n for i in IDs["numerical"]])]
        parts=parts if role=="mixed" else parts[:1]
        anchor,proxy=strategy(role,f,42,cutoff)
        x=[pack(p,ix,archive,anchor,proxy) for p,ix in parts]
        case=stitch(*x) if role=="mixed" else x[0]
        y=torch.cat([p.data["y"][ix] for p,ix in parts])
        order=read_json(prior/str(f)/"direct_moment"/"order.json")
        if smoke:
            for mode in MODES:
                train(out,case,y,order[:4],[],mode,None,True)
            print("matched observed support projected, learned direction branches active",flush=True)
            return
        seen={u for p,ix in parts for u in tensor_keys(p.data["x"][ix])}
        held=[]
        for p in targets:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            z=pack(p,slice(None),archive,anchor,proxy)
            held.append((p,z))
            records(values,p,f,"projected_anchor",0,42,z.anchor.cpu())
        for mode in MODES:
            dst=out/str(f)/mode
            dst.mkdir(exist_ok=True,parents=True)
            train(dst,case,y,order,held,mode,sha_file(info),False)
            fits[f"{f}/{mode}"]=sha_file(dst/"receipt.json")
            for k in STEPS:
                w=dst/f"step{k}.pt"
                assert sha_file(w)==read_json(dst/"receipt.json")["products"][w.name]
                model=ProjectedDirection().cuda().eval()
                model.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
                for p,z in held:
                    d,along,free,_=predict(model,z,mode)
                    point=z.anchor.cpu()+d
                    records(values,p,f,mode,k,42,point)
                    signed_rows(utility,p,mode,role,f,42,k,point,d)
                    if k==480:
                        terms.extend(split_utility(p,z,along,free,mode,f,k,42))
            print("matched observed stage projection",role,f,mode,flush=True)
    df=with_columns(pd.DataFrame(values))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not df.duplicated(key+["lead"]).any() and df.groupby(key).lead.nunique().eq(20).all()
    df.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(terms).to_csv(out/"component_utility.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(info),fits=fits,updates=len(fits)*STEPS[-1],
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--role",choices=("mixed","measured"),default="mixed")
    arg.add_argument("--smoke",action="store_true")
    a=arg.parse_args()
    configure()
    run(a.role,a.smoke)
