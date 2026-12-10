"""Refit the common state on its own with one reference in both source roles."""
import argparse
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from factor_state import SharedState, combine
from fit_episode import FITS, strategy
import fit_factor
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt,verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
ARMS=("canonical_signed","canonical_mismatch","flexible_signed")
STEPS=(240,480)


class ZeroIncrement(nn.Module):
    def forward(self, current, stage, support, error, mode):
        return current.new_zeros((len(current),2,20,32,64)), None, None


class Predictor(SharedState):
    def __init__(self):
        super().__init__()
        self.direct=ZeroIncrement()


def fit(path,source,truth,draws,held,arm,receipt,smoke):
    if not smoke and (path/"receipt.json").exists():
        assert verify(path)["definition"]==receipt and read_json(path/"order.json")==draws
        return
    torch.manual_seed(42)
    net = Predictor().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.001)
    trace, validation = [], []
    for step,ix in enumerate(draws,1):
        delta,_,_,z = net(*source.view(ix,arm))
        risk = (source.anchor[ix]+delta-truth[ix]).square()
        opt.zero_grad(set_to_none=True)
        (risk.mean()/.10**2).backward()
        g = nn.utils.clip_grad_norm_(net.parameters(),.8)
        state_g = net.local[0].weight.grad.norm()
        if step==1:
            assert not delta.any() and net.shared[-1].weight.grad.norm()>0
        if step==2:
            assert state_g>0 and net.evaluate_time.weight.grad.norm()>0
        opt.step()
        scalars = torch.stack((risk.mean(),risk[:,:,0].mean(),risk[:,:,:5].mean(),risk[:,:,-5:].mean(),
                               delta.square().mean(),z.var(),g,state_g)).detach().cpu().tolist()
        trace.append([step,*scalars])
        if not smoke and step in STEPS:
            torch.save(net.state_dict(),path/f"step{step}.pt")
        if not smoke and step in (120,*STEPS):
            for p,u in held:
                pred = u.anchor.cpu()+fit_factor.predict(net,u,arm)[0]
                error = (pred-p.data["y"].cpu()).square().mean((1,3,4))
                vals = pd.DataFrame(error.numpy()).groupby(p.data["rows"].file.to_numpy()).mean().mean()
                validation.append([step,p.scope,vals.mean(),vals.iloc[0],vals.iloc[:5].mean(),vals.iloc[-5:].mean()])
    if smoke:
        return
    names=["step","mse","first","early5","late5","energy","state_variance","global_gradient","shared_gradient"]
    df=pd.DataFrame(trace,columns=names)
    assert df.notna().all().all()
    df.to_csv(path/"train.csv",index=False)
    pd.DataFrame(validation,columns=["step","scope","mse","first","early5","late5"]).to_csv(path/"validation.csv",index=False)
    write(path/"order.json",draws)
    save_receipt(path,"receipt.json",updates=len(draws),parameters=sum(v.numel() for v in net.parameters()),
                 definition=receipt,new_native_denoises=0,new_confirmation_opened=0)


def run(role,smoke):
    torch.backends.cuda.matmul.allow_tf32=False
    bank,archive=MatchedWindows(),HiddenArchive()
    base=FITS/f"{role}_prefix_42_480"
    out=ROOT/"isolated"/f"{role}_42"
    note=out/"definition.json"
    identity=dict(code=sha_file(__file__),source=bank.provenance,native=sha_file(RECORD/"receipt.json"),
                  context=sha_file(ROOT/"factor_state.py"),order=sha_file(base/"receipt.json"),
                  anchor=sha_file(FITS/"mixed_prefix_42_480"/"receipt.json"),seed=42,role=role,arms=list(ARMS))
    if not smoke:
        out.mkdir(exist_ok=True,parents=True)
        if not note.exists():
            write(note,identity)
        assert read_json(note)==identity
    rows, utility, parity, refs = [],[],[],{}
    for fold,_ in enumerate(FOLDS):
        a,b,panels,matches,_,cutoff,*_ = bank.fold(fold)
        n=len(a.data["rows"])
        ids=matched_ids(matches,n)
        selection=[(a,ids["measured"]),(b,[j-n for j in ids["numerical"]])]
        selection=selection if role=="mixed" else selection[:1]
        anchor,proxy=strategy("mixed",fold,42,cutoff)
        source=[fit_factor.pack(p,ix,archive,anchor,proxy) for p,ix in selection]
        u=combine(*source) if len(source)==2 else source[0]
        y=torch.cat([p.data["y"][ix] for p,ix in selection])
        order=read_json(base/str(fold)/"direct_moment"/"order.json")
        if smoke:
            for arm in ARMS:
                fit(out,u,y,order[:4],[],arm,None,True)
            print("isolated state with gradients",role,flush=True)
            return
        seen={t for p,ix in selection for t in tensor_keys(p.data["x"][ix])}
        held=[]
        for p in panels:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            q=fit_factor.pack(p,slice(None),archive,anchor,proxy)
            held.append((p,q))
            records(rows,p,fold,"isolated_anchor",0,42,q.anchor.cpu())
        for arm in ARMS:
            where=out/str(fold)/arm
            where.mkdir(exist_ok=True,parents=True)
            fit(where,u,y,order,held,arm,sha_file(note),False)
            refs[f"{fold}/{arm}"]=sha_file(where/"receipt.json")
            for step in STEPS:
                net=Predictor().cuda().eval()
                q=where/f"step{step}.pt"
                assert sha_file(q)==read_json(where/"receipt.json")["products"][q.name]
                net.load_state_dict(torch.load(q,map_location="cpu",weights_only=True))
                for p,data in held:
                    delta,shared,_=fit_factor.predict(net,data,arm)
                    assert torch.equal(delta,shared)
                    point=data.anchor.cpu()+delta
                    records(rows,p,fold,"isolated_"+arm,step,42,point)
                    signed_rows(utility,p,"isolated_"+arm,role,fold,42,step,point,delta)
                    if step==STEPS[-1]:
                        fit_factor.parity(shared,p,data,arm,parity)
            print("standalone state under cross-medium fixed point",role,fold,arm,flush=True)
    df=with_columns(pd.DataFrame(rows))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not df.duplicated(key+["lead"]).any() and df.groupby(key).lead.nunique().eq(20).all()
    df.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(parity).to_csv(out/"physical_time_parity.csv",index=False)
    save_receipt(out,"receipt.json",definition=sha_file(note),fits=refs,updates=len(refs)*STEPS[-1],
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role",choices=("mixed","measured"),default="measured")
    cli.add_argument("--smoke",action="store_true")
    args=cli.parse_args()
    configure()
    run(args.role,args.smoke)
