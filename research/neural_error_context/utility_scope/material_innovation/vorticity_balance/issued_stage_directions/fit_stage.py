"""Fit matched sources of a local correction direction under 20-frame MSE."""
import argparse
from pathlib import Path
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
from hidden_cache import HiddenArchive,RECORD,tensor_keys
from medium_matching import matched_ids
from probe_directions import pack
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from stage_geometry import coefficients,stitch
from stage_direction_head import ARMS,DirectionHead
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
STEPS=(240,480)


def inputs(case,ix,arm):
    mode="stage_updates" if arm=="stage_free" else arm
    return (*case.view(ix,mode),arm)


@torch.inference_mode()
def predict(net,case,arm):
    pieces=[tuple(v.cpu() for v in net(*inputs(case,ix,arm))) for ix in torch.arange(len(case)).split(8)]
    return tuple(torch.cat(v) for v in zip(*pieces))


def restore(path,step):
    state=path/f"step{step}.pt"
    assert sha_file(state)==read_json(path/"receipt.json")["products"][state.name]
    net=DirectionHead().cuda().eval()
    net.load_state_dict(torch.load(state,map_location="cpu",weights_only=True))
    return net


def fit(path,source,target,order,held,arm,seed,definition,smoke=False):
    if not smoke and (path/"receipt.json").exists():
        assert verify(path)["definition"]==definition
        assert read_json(path/"order.json")==order
        return
    torch.manual_seed(seed)
    net=DirectionHead().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.001)
    start=perf_counter()
    raw,valid=[],[]
    for k,ix in enumerate(order,1):
        args=inputs(source,ix,arm)
        delta,signal,free,coef=net(*args)
        point=source.anchor[ix]+delta
        risk=(point-target[ix]).square()
        opt.zero_grad(set_to_none=True)
        (risk.mean()/UNIT**2).backward()
        whole=nn.utils.clip_grad_norm_(net.parameters(),.8)
        g1=net.visible[0].weight.grad.norm()
        g2=net.observed[0].weight.grad.norm()
        if k==1:
            assert torch.equal(point,source.anchor[ix]) and net.free[-1].weight.grad.norm()>0
            if arm!="stage_free":
                assert net.weight.weight.grad.norm()>0
        if k==2:
            assert g1>0 and g2>0
            if arm!="stage_free":
                assert coefficients(args[-2],free).abs().max()<4e-7
        opt.step()
        row=(risk.mean(),risk[:,:,:1].mean(),risk[:,:,:5].mean(),risk[:,:,-5:].mean(),
             coef.var(),delta.square().mean(),signal.square().mean(),free.square().mean(),whole,g1,g2)
        raw.append([k,*torch.stack(row).detach().cpu().tolist()])
        if not smoke and k in STEPS:
            torch.save(net.state_dict(),path/f"step{k}.pt")
        if not smoke and k in (120,*STEPS):
            for p,x in held:
                risk=(x.anchor.cpu()+predict(net,x,arm)[0]-p.data["y"].cpu()).square().mean((1,3,4))
                score=pd.DataFrame(risk.numpy()).groupby(p.data["rows"].file.to_numpy()).mean().mean()
                valid.append([k,p.scope,score.mean(),score.iloc[0],score.iloc[:5].mean(),score.iloc[-5:].mean()])
    if smoke:
        return
    cols=["step","mse","first","early5","late5","coefficient_variance","increment_energy","direction_energy",
          "free_energy","all_gradient","query_gradient","support_gradient"]
    t=pd.DataFrame(raw,columns=cols)
    assert t.notna().all().all()
    t.to_csv(path/"train.csv",index=False)
    pd.DataFrame(valid,columns=["step","scope","mse","first","early5","late5"]).to_csv(path/"validation.csv",index=False)
    write(path/"order.json",order)
    save_receipt(path,"receipt.json",definition=definition,updates=len(order),seconds=perf_counter()-start,
                 parameters=sum(p.numel() for p in net.parameters()),new_native_denoises=0,new_confirmation_opened=0)


def split_utility(p,case,action,free,arm,fold,step,seed):
    residual=p.data["y"].cpu()-case.anchor.cpu()
    reductions=tuple(x.mean((1,3,4)) for x in (residual.square(),action.square(),free.square(),2*residual*action,
                                                2*residual*free,2*action*free,(residual-action-free).square()))
    mse,ap,fp,aa,fa,inter,final=reductions
    torch.testing.assert_close(final,mse+ap+fp-aa-fa+inter,atol=2e-8,rtol=1e-5)
    stats=torch.stack(reductions,dim=2).tolist()
    cols=["base","direction_energy","free_energy","direction_alignment","free_alignment","cross_energy","mse"]
    return [dict(**m,scope=p.scope,arm=arm,fold=fold,checkpoint=step,seed=seed,lead=j,**dict(zip(cols,line)))
            for m,values in zip(p.data["rows"][["file","rate","group","boundary"]].to_dict("records"),stats)
            for j,line in enumerate(values,1)]


def run(role,seed,smoke):
    torch.backends.cuda.matmul.allow_tf32=False
    bank,archive=MatchedWindows(),HiddenArchive()
    old=FITS/f"{role}_prefix_{seed}_480"
    out=ROOT/"fits"/f"{role}_{seed}"
    cfg=out/"definition.json"
    identity=dict(code={k:sha_file(ROOT/k) for k in ("fit_stage.py","stage_direction_head.py","stage_geometry.py","PROTOCOL.md")},
                  data=bank.provenance,native=sha_file(RECORD/"receipt.json"),previous=sha_file(old/"receipt.json"),
                  arm_definitions=list(ARMS),role=role,seed=seed)
    if not smoke:
        out.mkdir(exist_ok=True,parents=True)
        if not cfg.exists():
            write(cfg,identity)
        assert read_json(cfg)==identity
    forecast,utility,full,fits=[],[],[],{}
    for fold,_ in enumerate(FOLDS):
        a,b,panels,matches,_,cut,*_=bank.fold(fold)
        size=len(a.data["rows"])
        ids=matched_ids(matches,size)
        slots=[(a,ids["measured"]),(b,[i-size for i in ids["numerical"]])]
        slots=slots if role=="mixed" else slots[:1]
        anchor,proxy=strategy(role,fold,seed,cut)
        cases=[pack(p,ii,archive,anchor,proxy) for p,ii in slots]
        x=stitch(*cases) if len(cases)==2 else cases[0]
        y=torch.cat([p.data["y"][ii] for p,ii in slots])
        order=read_json(old/str(fold)/"direct_moment"/"order.json")
        if smoke:
            for arm in ARMS:
                fit(out,x,y,order[:4],[],arm,seed,None,True)
            print("equal-rank basis, exact zero increment, nonzero gradients and orthogonal free field",flush=True)
            return
        used={q for p,ii in slots for q in tensor_keys(p.data["x"][ii])}
        held=[]
        for p in panels:
            assert used.isdisjoint(tensor_keys(p.data["x"]))
            v=pack(p,slice(None),archive,anchor,proxy)
            held.append((p,v))
            records(forecast,p,fold,"stage_anchor",0,seed,v.anchor.cpu())
        for arm in ARMS:
            dst=out/str(fold)/arm
            dst.mkdir(exist_ok=True,parents=True)
            fit(dst,x,y,order,held,arm,seed,sha_file(cfg))
            fits[f"{fold}/{arm}"]=sha_file(dst/"receipt.json")
            for step in STEPS:
                net=restore(dst,step)
                for p,u in held:
                    d,along,free,_=predict(net,u,arm)
                    point=u.anchor.cpu()+d
                    records(forecast,p,fold,arm,step,seed,point)
                    signed_rows(utility,p,arm,role,fold,seed,step,point,d)
                    if step==480:
                        full.extend(split_utility(p,u,along,free,arm,fold,step,seed))
            print("fit matched direction source",role,seed,fold,arm,flush=True)
    table=with_columns(pd.DataFrame(forecast))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not table.duplicated(key+["lead"]).any() and table.groupby(key).lead.nunique().eq(20).all()
    table.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(full).to_csv(out/"component_utility.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(cfg),fits=fits,updates=len(fits)*STEPS[-1],
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--role",choices=("mixed","measured"),default="mixed")
    arg.add_argument("--seed",choices=(42,7,109),type=int,default=42)
    arg.add_argument("--smoke",action="store_true")
    a=arg.parse_args()
    if a.role=="mixed" and a.seed!=42:
        arg.error("The mixed source is registered at seed 42.")
    configure()
    run(a.role,a.seed,a.smoke)
