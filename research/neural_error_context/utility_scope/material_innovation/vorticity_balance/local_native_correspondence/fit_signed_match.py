"""Compare signed local transport summaries at fixed width and information."""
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
from fit_match import CHECKPOINTS,pack,predict,short_check
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive,RECORD,tensor_keys
from local_match import merge
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from signed_match import MODES,SignedMatcher
from train_prefix import configure

ROOT=Path(__file__).resolve().parent


def train(where,x,y,order,held,mode,identity,seed,smoke=False):
    if not smoke and (where/"receipt.json").exists():
        assert verify(where)["definition"]==identity and read_json(where/"order.json")==order
        return
    torch.manual_seed(seed)
    net=SignedMatcher().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.001)
    start=perf_counter()
    rows,scores=[],[]
    for k,ix in enumerate(order,1):
        d,z,w=net(*x.view(ix,mode))
        pred=x.anchor[ix]+d
        loss=(pred-y[ix]).square()
        opt.zero_grad(set_to_none=True)
        (loss.mean()/UNIT**2).backward()
        g=nn.utils.clip_grad_norm_(net.parameters(),.8)
        key=net.geometry[0].weight.grad.norm()
        value=net.content[0].weight.grad.norm()
        if k==1:
            assert torch.equal(pred,x.anchor[ix]) and net.decode[-1].weight.grad.norm()>0
        if k==2:
            assert key>0 and value>0 and net.scale.grad.abs()>0
        opt.step()
        values=(loss.mean(),loss[:,:,:1].mean(),loss[:,:,:5].mean(),loss[:,:,-5:].mean(),
                d.square().mean(),z.var(),z[:,-2:].square().mean(),g,key,value)
        rows.append([k,*torch.stack(values).detach().cpu().tolist()])
        if not smoke and k in CHECKPOINTS:
            torch.save(net.state_dict(),where/f"step{k}.pt")
        if not smoke and k in (120,*CHECKPOINTS):
            for p,u in held:
                f=u.anchor.cpu()+predict(net,u,mode)[0]
                e=(f-p.data["y"].cpu()).square().mean((1,3,4)).numpy()
                part=pd.DataFrame(e).groupby(p.data["rows"].file.to_numpy()).mean().mean()
                scores.append([k,p.scope,part.mean(),part.iloc[0],part.iloc[:5].mean(),part.iloc[-5:].mean()])
    if smoke:
        return
    fields=["step","mse","first","early5","late5","increment_energy","state_variance","contrast_energy","gradient",
            "geometry_gradient","value_gradient"]
    trace=pd.DataFrame(rows,columns=fields)
    assert trace.notna().all().all()
    trace.to_csv(where/"train.csv",index=False)
    pd.DataFrame(scores,columns=["step","scope","mse","first","early5","late5"]).to_csv(where/"validation.csv",index=False)
    write(where/"order.json",order)
    save_receipt(where,"receipt.json",definition=identity,updates=len(order),seconds=perf_counter()-start,
                 parameters=sum(p.numel() for p in net.parameters()),new_native_denoises=0,new_confirmation_opened=0)


def run(role,smoke,seed):
    torch.backends.cuda.matmul.allow_tf32=False
    bank,archive=MatchedWindows(),HiddenArchive()
    old=FITS/f"{role}_prefix_{seed}_480"
    out=ROOT/"signed"/f"{role}_{seed}"
    proof=out/"definition.json"
    identity=dict(code={k:sha_file(ROOT/k) for k in ("fit_signed_match.py","signed_match.py","SIGNED.md")},
                  source=bank.provenance,order=sha_file(old/"receipt.json"),native=sha_file(RECORD/"receipt.json"),
                  arms=list(MODES),role=role,seed=seed)
    if not smoke:
        if (out/"receipt.json").exists() and seed==42:
            recorded=read_json(proof)
            completed=verify(out)
            assert completed["definition"]==sha_file(proof)
            assert all(recorded[k]==identity[k] for k in identity if k not in ("code","seed"))
            assert all(recorded["code"][p]==h for p,h in identity["code"].items() if p!="fit_signed_match.py")
            return
        out.mkdir(exist_ok=True,parents=True)
        if not proof.exists():
            write(proof,identity)
        assert read_json(proof)==identity
    raw,utility,short,fits=[],[],[],{}
    for f,_ in enumerate(FOLDS):
        a,b,panels,matched,_,cutoff,*_=bank.fold(f)
        n=len(a.data["rows"])
        ids=matched_ids(matched,n)
        slots=[(a,ids["measured"]),(b,[i-n for i in ids["numerical"]])]
        slots=slots if role=="mixed" else slots[:1]
        anchor,proxy=strategy(role,f,seed,cutoff)
        train_data=[pack(p,k,archive,anchor,proxy) for p,k in slots]
        x=merge(*train_data) if len(train_data)==2 else train_data[0]
        y=torch.cat([p.data["y"][k] for p,k in slots])
        order=read_json(old/str(f)/"direct_moment"/"order.json")
        if smoke:
            for mode in MODES:
                train(out,x,y,order[:4],[],mode,None,seed,True)
            print("two-sided nonzero signed values and gradients",flush=True)
            return
        seen={v for p,ix in slots for v in tensor_keys(p.data["x"][ix])}
        held=[]
        for p in panels:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            u=pack(p,slice(None),archive,anchor,proxy)
            held.append((p,u))
            records(raw,p,f,"signed_anchor",0,seed,u.anchor.cpu())
        for mode in MODES:
            where=out/str(f)/mode
            where.mkdir(exist_ok=True,parents=True)
            train(where,x,y,order,held,mode,sha_file(proof),seed)
            fits[f"{f}/{mode}"]=sha_file(where/"receipt.json")
            for step in CHECKPOINTS:
                weights=where/f"step{step}.pt"
                assert sha_file(weights)==read_json(where/"receipt.json")["products"][weights.name]
                net=SignedMatcher().cuda().eval()
                net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
                for p,u in held:
                    d=predict(net,u,mode)[0]
                    point=u.anchor.cpu()+d
                    records(raw,p,f,mode,step,seed,point)
                    signed_rows(utility,p,mode,role,f,seed,step,point,d)
                    if step==CHECKPOINTS[-1]:
                        short.extend(short_check(net,u,p,mode,f,seed))
            print("signed contrast versus a matched base",role,seed,f,mode,flush=True)
    data=with_columns(pd.DataFrame(raw))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not data.duplicated(key+["lead"]).any() and data.groupby(key).lead.nunique().eq(20).all()
    data.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(short).to_csv(out/"observed_leaveout.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(proof),fits=fits,updates=len(fits)*CHECKPOINTS[-1],
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role",default="mixed",choices=("mixed","measured"))
    parser.add_argument("--seed",type=int,default=42,choices=(42,7,109))
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    configure()
    if args.role=="mixed" and args.seed!=42:
        parser.error("The matched mixed-source anchor set is registered for seed 42")
    run(args.role,args.smoke,args.seed)
