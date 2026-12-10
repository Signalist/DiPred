"""Fit physical direction transport and counterfactual state controls."""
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
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from stage_geometry import stitch
from train_prefix import configure
from transport_stage import MODES,TransportDirection,next_coordinates


def inputs(case,ix,mode):
    bank="history_modes" if mode=="transported_history" else "stage_updates"
    return (*case.view(ix,bank),mode)


@torch.inference_mode()
def predict(net,x,arm,reset=False):
    blocks=[tuple(v.cpu() for v in net(*inputs(x,idx,arm),reset=reset))
            for idx in torch.arange(len(x)).split(8)]
    return tuple(torch.cat(x) for x in zip(*blocks))


def train(node,data,target,order,held,arm,identity,smoke):
    if not smoke and (node/"receipt.json").exists():
        assert verify(node)["definition"]==identity and read_json(node/"order.json")==order
        return
    torch.manual_seed(42)
    model=TransportDirection().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    trace,val=[],[]
    ts=perf_counter()
    for step,ix in enumerate(order,1):
        args=inputs(data,ix,arm)
        d,along,free,state=model(*args)
        point=data.anchor[ix]+d
        risk=(point-target[ix]).square()
        opt.zero_grad(set_to_none=True)
        (risk.mean()/UNIT**2).backward()
        grad=nn.utils.clip_grad_norm_(model.parameters(),.8)
        known=model.visible[0].weight.grad.norm()
        support=model.observed[0].weight.grad.norm()
        learn=model.gate.weight.grad.norm()
        if step==1:
            assert torch.equal(point,data.anchor[ix]) and model.weight.weight.grad.norm()>0
            if smoke:
                k=next_coordinates(args[-2],"transported_stage")
                wrong=next_coordinates(args[-2],"transported_wrong")
                sv=torch.linalg.svdvals(k.double())
                torch.testing.assert_close(sv,torch.linalg.svdvals(wrong.double()),rtol=1e-6,atol=1e-7)
                assert (sv<=1.0001).all()
        if step==2:
            assert known>0 and support>0 and learn>0
        opt.step()
        row=(risk.mean(),risk[:,:,:1].mean(),risk[:,:,:5].mean(),risk[:,:,-5:].mean(),
             d.square().mean(),along.square().mean(),free.square().mean(),state.var(),grad,known,support,learn)
        trace.append([step,*torch.stack(row).detach().cpu().tolist()])
        if not smoke and step in STEPS:
            torch.save(model.state_dict(),node/f"step{step}.pt")
        if not smoke and step in (120,*STEPS):
            for p,u in held:
                z=u.anchor.cpu()+predict(model,u,arm)[0]
                mse=(z-p.data["y"].cpu()).square().mean((1,3,4)).numpy()
                average=pd.DataFrame(mse).groupby(p.data["rows"].file.to_numpy()).mean().mean()
                val.append([step,p.scope,average.mean(),average.iloc[0],average.iloc[:5].mean(),average.iloc[-5:].mean()])
    if smoke:
        return
    cols=["step","mse","first","early5","late5","increment_energy","direction_energy","free_energy","state_variance",
          "gradient","query_gradient","support_gradient","transport_gradient"]
    t=pd.DataFrame(trace,columns=cols)
    assert t.notna().all().all()
    t.to_csv(node/"train.csv",index=False)
    pd.DataFrame(val,columns=["step","scope","mse","first","early5","late5"]).to_csv(node/"validation.csv",index=False)
    write(node/"order.json",order)
    save_receipt(node,"receipt.json",definition=identity,seconds=perf_counter()-ts,updates=len(order),
                 parameters=sum(v.numel() for v in model.parameters()),new_native_denoises=0,new_confirmation_opened=0)


def run(role,smoke):
    torch.backends.cuda.matmul.allow_tf32=False
    bank,archive=MatchedWindows(),HiddenArchive()
    old=FITS/f"{role}_prefix_42_480"
    out=ROOT/"transport"/f"{role}_42"
    note=out/"definition.json"
    identity=dict(code={p:sha_file(ROOT/p) for p in ("fit_transport.py","transport_stage.py","TRANSPORT.md")},
                  data=bank.provenance,reference=sha_file(old/"receipt.json"),native=sha_file(RECORD/"receipt.json"),
                  role=role,arms=list(MODES))
    if not smoke:
        out.mkdir(exist_ok=True,parents=True)
        if not note.exists():
            write(note,identity)
        assert read_json(note)==identity
    raw,util,terms,proofs=[],[],[],{}
    for fold,_ in enumerate(FOLDS):
        a,b,panels,matches,_,cut,*_=bank.fold(fold)
        n=len(a.data["rows"])
        ix=matched_ids(matches,n)
        fit=[(a,ix["measured"]),(b,[i-n for i in ix["numerical"]])]
        fit=fit if role=="mixed" else fit[:1]
        anchor,proxy=strategy(role,fold,42,cut)
        parts=[pack(p,i,archive,anchor,proxy) for p,i in fit]
        case=stitch(*parts) if role=="mixed" else parts[0]
        y=torch.cat([p.data["y"][j] for p,j in fit])
        order=read_json(old/str(fold)/"direct_moment"/"order.json")
        if smoke:
            for arm in MODES:
                train(out,case,y,order[:4],[],arm,None,True)
            print("transport contraction, same singular values, zero action and live gradient",flush=True)
            return
        seen={u for p,j in fit for u in tensor_keys(p.data["x"][j])}
        held=[]
        for p in panels:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            u=pack(p,slice(None),archive,anchor,proxy)
            held.append((p,u))
            records(raw,p,fold,"transported_anchor",0,42,u.anchor.cpu())
        for mode in MODES:
            path=out/str(fold)/mode
            path.mkdir(exist_ok=True,parents=True)
            train(path,case,y,order,held,mode,sha_file(note),False)
            proofs[f"{fold}/{mode}"]=sha_file(path/"receipt.json")
            for step in STEPS:
                w=path/f"step{step}.pt"
                assert sha_file(w)==read_json(path/"receipt.json")["products"][w.name]
                model=TransportDirection().cuda().eval()
                model.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
                for p,u in held:
                    d,along,free,_=predict(model,u,mode)
                    z=u.anchor.cpu()+d
                    records(raw,p,fold,mode,step,42,z)
                    signed_rows(util,p,mode,role,fold,42,step,z,d)
                    if step==480:
                        terms.extend(split_utility(p,u,along,free,mode,fold,step,42))
                    if mode=="transported_stage":
                        off,a1,f1,_=predict(model,u,mode,reset=True)
                        assert torch.equal(off[:,:,:4],d[:,:,:4])
                        r=u.anchor.cpu()+off
                        records(raw,p,fold,"transported_reset",step,42,r)
                        signed_rows(util,p,"transported_reset",role,fold,42,step,r,off)
                        if step==480:
                            terms.extend(split_utility(p,u,a1,f1,"transported_reset",fold,step,42))
            print("actual propagated stage state and no-state control",role,fold,mode,flush=True)
    table=with_columns(pd.DataFrame(raw))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not table.duplicated(key+["lead"]).any() and table.groupby(key).lead.nunique().eq(20).all()
    table.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(util).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(terms).to_csv(out/"component_utility.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(note),fits=proofs,updates=len(proofs)*STEPS[-1],
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--role",choices=("mixed","measured"),default="mixed")
    arg.add_argument("--smoke",action="store_true")
    a=arg.parse_args()
    configure()
    run(a.role,a.smoke)
