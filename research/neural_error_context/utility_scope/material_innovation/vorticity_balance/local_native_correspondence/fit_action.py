"""Learn identifiable local direction and amplitude on true 20-frame velocity."""
import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file,write
from action_model import ActionInput,ActionMatcher,MODES,alignment,combine,directional_loss
from data_band import MatchedWindows
from episode_model import UNIT
from fit_episode import FITS,strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt,verify
from fit_match import CHECKPOINTS,pack
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive,RECORD,tensor_keys
from medium_matching import matched_ids
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
AUX=.10


def make(p,ix,archive,anchor,proxy):
    ref=p.data["refs"]
    return ActionInput(pack(p,ix,archive,anchor,proxy),ref["native"][ix]-ref[HISTORY][ix])


@torch.inference_mode()
def predict(model,data,mode):
    items=[tuple(x.cpu() for x in model(*data.view(j,mode))) for j in torch.arange(len(data)).split(6)]
    return tuple(torch.cat(t) for t in zip(*items))


def fit(out,x,y,draws,held,arm,proof,smoke=False):
    if not smoke and (out/"receipt.json").exists():
        assert verify(out)["definition"]==proof and read_json(out/"order.json")==draws
        return
    torch.manual_seed(42)
    model=ActionMatcher().cuda()
    optim=torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    started=perf_counter()
    trace,validation=[],[]
    aux=0. if arm=="action_point" else AUX
    for step,ix in enumerate(draws,1):
        args=x.view(ix,arm)
        d,along,outside,sign,amp=model(*args)
        point=x.anchor[ix]+d
        mse=(point-y[ix]).square()
        t=alignment(y[ix]-x.anchor[ix],args[-1])
        prior=directional_loss(sign,t,arm)
        val=mse.mean()/UNIT**2
        angle,ratio=None,None
        if step in (2,60,120,240,480):
            instrument=(model.geometry[0].weight,model.action[-1].weight)
            g0=torch.cat([v.flatten() for v in torch.autograd.grad(val,instrument,retain_graph=True)])
            g1=torch.cat([v.flatten() for v in torch.autograd.grad(prior*aux,instrument,retain_graph=True)])
            ratio=float(g1.norm()/g0.norm().clamp_min(1e-10))
            angle=float((g0@g1)/(g0.norm()*g1.norm()).clamp_min(1e-10))
        optim.zero_grad(set_to_none=True)
        (val+aux*prior).backward()
        g=nn.utils.clip_grad_norm_(model.parameters(),.8)
        if step==1:
            assert torch.equal(point,x.anchor[ix])
            assert model.decode[-1].weight.grad.norm()>0 and model.action[-1].weight.grad.norm()>0
        if step==2:
            assert model.geometry[0].weight.grad.norm()>0
            assert alignment(outside,args[-1]).abs().max()<1e-6
        optim.step()
        stats=(mse.mean(),mse[:,:,:1].mean(),mse[:,:,:5].mean(),mse[:,:,-5:].mean(),along.square().mean(),
               outside.square().mean(),amp.var(),(t.sign()==sign.sign()).float().mean(),prior,g)
        trace.append([step,*torch.stack(stats).detach().cpu().tolist(),ratio,angle])
        if not smoke and step in CHECKPOINTS:
            torch.save(model.state_dict(),out/f"step{step}.pt")
        if not smoke and step in (120,*CHECKPOINTS):
            for p,u in held:
                pred=u.anchor.cpu()+predict(model,u,arm)[0]
                mse=(pred-p.data["y"].cpu()).square().mean((1,3,4))
                by=pd.DataFrame(mse.numpy()).groupby(p.data["rows"].file.to_numpy()).mean().mean()
                validation.append([step,p.scope,by.mean(),by.iloc[0],by.iloc[:5].mean(),by.iloc[-5:].mean()])
    if smoke:
        return
    fields=["step","mse","first","early5","late5","action_energy","orthogonal_energy","amplitude_variance","sign_accuracy",
            "unweighted_aux_loss","gradient","aux_to_mse_gradient_ratio","gradient_cosine"]
    data=pd.DataFrame(trace,columns=fields)
    assert data[fields[:-2]].notna().all().all()
    data.to_csv(out/"train.csv",index=False)
    pd.DataFrame(validation,columns=["step","scope","mse","first","early5","late5"]).to_csv(out/"validation.csv",index=False)
    write(out/"order.json",draws)
    save_receipt(out,"receipt.json",definition=proof,updates=len(draws),seconds=perf_counter()-started,
                 parameters=sum(w.numel() for w in model.parameters()),new_native_denoises=0,new_confirmation_opened=0)


def run(role,smoke):
    torch.backends.cuda.matmul.allow_tf32=False
    bank,archive=MatchedWindows(),HiddenArchive()
    old=FITS/f"{role}_prefix_42_480"
    folder=ROOT/"action"/f"{role}_42"
    spec=folder/"definition.json"
    identity=dict(code={k:sha_file(ROOT/k) for k in ("fit_action.py","action_model.py","ACTION.md")},
                  data=bank.provenance,native=sha_file(RECORD/"receipt.json"),matched=sha_file(old/"receipt.json"),
                  weight=AUX,role=role,arms=list(MODES))
    if not smoke:
        folder.mkdir(exist_ok=True,parents=True)
        if not spec.exists():
            write(spec,identity)
        assert read_json(spec)==identity
    data,utility,exam,fits=[],[],[],{}
    for f,_ in enumerate(FOLDS):
        a,b,targets,pairs,_,cutoff,*_=bank.fold(f)
        size=len(a.data["rows"])
        ids=matched_ids(pairs,size)
        choices=[(a,ids["measured"]),(b,[j-size for j in ids["numerical"]])]
        choices=choices if role=="mixed" else choices[:1]
        anchor,proxy=strategy(role,f,42,cutoff)
        parts=[make(p,indices,archive,anchor,proxy) for p,indices in choices]
        train=combine(*parts) if role=="mixed" else parts[0]
        y=torch.cat([p.data["y"][indices] for p,indices in choices])
        draws=read_json(old/str(f)/"direct_moment"/"order.json")
        if smoke:
            for arm in MODES:
                fit(folder,train,y,draws[:4],[],arm,None,True)
            print("orthogonal and signed components receive gradients, initialize at anchor",flush=True)
            return
        seen={v for p,ix in choices for v in tensor_keys(p.data["x"][ix])}
        held=[]
        for p in targets:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            u=make(p,slice(None),archive,anchor,proxy)
            held.append((p,u))
            records(data,p,f,"action_anchor",0,42,u.anchor.cpu())
        for arm in MODES:
            path=folder/str(f)/arm
            path.mkdir(exist_ok=True,parents=True)
            fit(path,train,y,draws,held,arm,sha_file(spec))
            fits[f"{f}/{arm}"]=sha_file(path/"receipt.json")
            for step in CHECKPOINTS:
                model=ActionMatcher().cuda().eval()
                w=path/f"step{step}.pt"
                assert sha_file(w)==read_json(path/"receipt.json")["products"][w.name]
                model.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
                for p,u in held:
                    d,action,orthogonal,sign,_=predict(model,u,arm)
                    point=u.anchor.cpu()+d
                    records(data,p,f,arm,step,42,point)
                    signed_rows(utility,p,arm,role,f,42,step,point,d)
                    direction=u.native_direction.cpu()
                    err=p.data["y"].cpu()-u.anchor.cpu()
                    align=alignment(err,direction)
                    stats=torch.stack(((sign.sign()==align.sign()).float().mean((1,2,3,4)),
                                       ((sign.sign()==align.sign())*align.abs()).sum((1,2,3,4))/align.abs().sum((1,2,3,4)).clamp_min(1e-10),
                                       action.square().mean((1,2,3,4)),orthogonal.square().mean((1,2,3,4)),
                                       2*(err*action).mean((1,2,3,4))),dim=1)
                    for r,v in zip(p.data["rows"][["file","group","rate","boundary"]].to_dict("records"),stats.tolist()):
                        exam.append(dict(**r,scope=p.scope,fold=f,arm=arm,checkpoint=step,sign_accuracy=v[0],
                                         weighted_accuracy=v[1],action_energy=v[2],free_energy=v[3],action_twice_alignment=v[4]))
            print("matching auxiliary and full point objective",role,f,arm,flush=True)
    table=with_columns(pd.DataFrame(data))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not table.duplicated(key+["lead"]).any() and table.groupby(key).lead.nunique().eq(20).all()
    table.to_csv(folder/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(folder/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(exam).to_csv(folder/"action_scores.csv",index=False)
    save_receipt(folder,"receipt.json",definition=sha_file(spec),fits=fits,updates=len(fits)*CHECKPOINTS[-1],
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role",choices=("mixed","measured"),default="mixed")
    cli.add_argument("--smoke",action="store_true")
    args=cli.parse_args()
    configure()
    run(args.role,args.smoke)
