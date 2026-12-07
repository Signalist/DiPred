"""Retrain bidirectional local support matching with matched prior splits."""
import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file,write
from balanced_match import BalancedMatcher,MODES,usage
from data_band import MatchedWindows
from episode_model import UNIT
from fit_episode import FITS,strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt,verify
from fit_match import CHECKPOINTS,pack,predict,short_check
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive,RECORD,tensor_keys
from local_match import Matcher,merge
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT=Path(__file__).resolve().parent


def fit(node,x,y,draws,held,arm,definition,smoke=False):
    if not smoke and (node/"receipt.json").exists():
        assert verify(node)["definition"]==definition
        assert read_json(node/"order.json")==draws
        return
    torch.manual_seed(42)
    model=BalancedMatcher().cuda()
    assert sum(p.numel() for p in model.parameters())==sum(p.numel() for p in Matcher().parameters())
    opt=torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    start=perf_counter()
    trace,valid=[],[]
    for step,ix in enumerate(draws,1):
        delta,s,w=model(*x.view(ix,arm))
        proj=x.anchor[ix]+delta
        loss=(proj-y[ix]).square()
        opt.zero_grad(set_to_none=True)
        (loss.mean()/UNIT**2).backward()
        g=nn.utils.clip_grad_norm_(model.parameters(),.8)
        k=model.geometry[0].weight.grad.norm()
        v=model.content[0].weight.grad.norm()
        if step==1:
            assert torch.equal(proj,x.anchor[ix]) and model.decode[-1].weight.grad.norm()>0
            torch.testing.assert_close(w.sum(-1),torch.ones_like(w[...,0]),atol=2e-6,rtol=2e-6)
            torch.testing.assert_close(usage(w).sum((-1,-2)),w.new_full((len(w),20),128),atol=3e-5,rtol=3e-6)
        if step==2:
            assert k>0 and v>0 and model.lag.grad.norm()>0
        opt.step()
        with torch.no_grad():
            spread=usage(w).var(dim=-1).mean()
            vals=(loss.mean(),loss[:,:,:1].mean(),loss[:,:,:5].mean(),loss[:,:,-5:].mean(),delta.square().mean(),
                  s.var(),spread,g,k,v)
            trace.append([step,*torch.stack(vals).cpu().tolist()])
        if not smoke and step in CHECKPOINTS:
            torch.save(model.state_dict(),node/f"step{step}.pt")
        if not smoke and step in (120,*CHECKPOINTS):
            for p,u in held:
                point=u.anchor.cpu()+predict(model,u,arm)[0]
                err=(point-p.data["y"].cpu()).square().mean((1,3,4))
                f=pd.DataFrame(err.numpy()).groupby(p.data["rows"].file.to_numpy()).mean().mean()
                valid.append([step,p.scope,f.mean(),f.iloc[0],f.iloc[:5].mean(),f.iloc[-5:].mean()])
    if smoke:
        return
    cols=["step","mse","first","early5","late5","increment_energy","state_variance","column_variance","gradient",
          "geometry_gradient","value_gradient"]
    t=pd.DataFrame(trace,columns=cols)
    assert t.notna().all().all()
    t.to_csv(node/"train.csv",index=False)
    pd.DataFrame(valid,columns=["step","scope","mse","first","early5","late5"]).to_csv(node/"validation.csv",index=False)
    write(node/"order.json",draws)
    save_receipt(node,"receipt.json",definition=definition,updates=len(draws),seconds=perf_counter()-start,
                 parameters=sum(p.numel() for p in model.parameters()),new_native_denoises=0,new_confirmation_opened=0)


def restore(node,step):
    path=node/f"step{step}.pt"
    assert sha_file(path)==read_json(node/"receipt.json")["products"][path.name]
    model=BalancedMatcher().cuda().eval()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return model


def run(role,smoke):
    torch.backends.cuda.matmul.allow_tf32=False
    bank,archive=MatchedWindows(),HiddenArchive()
    old=FITS/f"{role}_prefix_42_480"
    prior=ROOT/"fits"/f"{role}_42"
    out=ROOT/"balance"/f"{role}_42"
    config=out/"definition.json"
    identity=dict(code={p:sha_file(ROOT/p) for p in ("fit_balance.py","balanced_match.py","BALANCE.md")},
                  source=bank.provenance,reference=sha_file(old/"receipt.json"),
                  independent=sha_file(prior/"receipt.json"),native=sha_file(RECORD/"receipt.json"),role=role,arms=list(MODES))
    if not smoke:
        out.mkdir(exist_ok=True,parents=True)
        if not config.exists():
            write(config,identity)
        assert read_json(config)==identity
    raw,utility,short,proof,checks=[],[],[],{},[]
    for fold,_ in enumerate(FOLDS):
        a,b,targets,matching,_,cutoff,*_=bank.fold(fold)
        n=len(a.data["rows"])
        matched=matched_ids(matching,n)
        slots=[(a,matched["measured"]),(b,[i-n for i in matched["numerical"]])]
        slots=slots if role=="mixed" else slots[:1]
        anchor,proxy=strategy(role,fold,42,cutoff)
        s=[pack(p,j,archive,anchor,proxy) for p,j in slots]
        train=merge(*s) if len(s)==2 else s[0]
        y=torch.cat([p.data["y"][j] for p,j in slots])
        draws=read_json(old/str(fold)/"direct_moment"/"order.json")
        seen={v for p,ix in slots for v in tensor_keys(p.data["x"][ix])}
        if smoke:
            for mode in MODES:
                fit(out,train,y,draws[:4],[],mode,None,True)
            print("support conservation and both gradient paths verified",flush=True)
            return
        held=[]
        for p in targets:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            u=pack(p,slice(None),archive,anchor,proxy)
            held.append((p,u))
            records(raw,p,fold,"balance_anchor",0,42,u.anchor.cpu())
        for mode in MODES:
            node=out/str(fold)/mode
            node.mkdir(exist_ok=True,parents=True)
            fit(node,train,y,draws,held,mode,sha_file(config))
            proof[f"{fold}/{mode}"]=sha_file(node/"receipt.json")
            for step in CHECKPOINTS:
                m=restore(node,step)
                for p,u in held:
                    d=predict(m,u,mode)[0]
                    point=u.anchor.cpu()+d
                    records(raw,p,fold,mode,step,42,point)
                    signed_rows(utility,p,mode,role,fold,42,step,point,d)
                    if step==CHECKPOINTS[-1]:
                        short.extend(short_check(m,u,p,mode,fold,42))
                        with torch.inference_mode():
                            values=[usage(m(*u.view(j,mode))[2]).var(dim=-1).mean((1,2)).cpu()
                                    for j in torch.arange(len(u)).split(6)]
                        for r,v in zip(p.data["rows"][["file","rate","group","boundary"]].to_dict("records"),
                                       torch.cat(values).tolist()):
                            checks.append(dict(**r,scope=p.scope,arm=mode,fold=fold,variance=v))
            print("matched local capacity and bidirectional normalizer",role,fold,mode,flush=True)
    df=with_columns(pd.DataFrame(raw))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not df.duplicated(key+["lead"]).any() and df.groupby(key).lead.nunique().eq(20).all()
    df.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(short).to_csv(out/"observed_leaveout.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(checks).to_csv(out/"support_load.csv",index=False)
    save_receipt(out,"receipt.json",definition=sha_file(config),fits=proof,updates=len(proof)*CHECKPOINTS[-1],
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role",choices=("mixed","measured"),default="mixed")
    cli.add_argument("--smoke",action="store_true")
    args=cli.parse_args()
    configure()
    run(args.role,args.smoke)
