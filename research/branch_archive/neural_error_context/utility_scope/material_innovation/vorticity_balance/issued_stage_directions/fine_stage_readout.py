"""Predict a full-resolution complement from true observed-prefix fine-scale errors."""
import argparse
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file,write
from data_band import MatchedWindows
from episode_model import UNIT,coarse,matched_mismatch
from fit_episode import FITS,strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt,verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import RECORD,tensor_keys
from medium_matching import matched_ids
from prepare_prefix_direction import common_observed
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from stage_geometry import full
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
ARMS=("fine_signed","fine_absolute","fine_mismatch","fine_history_query")
STEPS=(240,480)


def high(x):
    return x-full(coarse(x))


def shuffle(x, operation):
    v=operation(x.transpose(1,2).flatten(0,1),4)
    return v.unflatten(0,(len(x),x.shape[2])).transpose(1,2)


def packed(x):
    return shuffle(x,F.pixel_unshuffle)


def unpacked(x):
    return shuffle(x,F.pixel_shuffle)


class FineProxy(nn.Module):
    def __init__(self):
        super().__init__()
        self.map=nn.Sequential(nn.Conv2d(128,20,3,padding=1),nn.SiLU(),nn.Conv2d(20,64,1))
        nn.init.zeros_(self.map[-1].weight)
        nn.init.zeros_(self.map[-1].bias)

    def forward(self,x):
        coarse=packed(high(x))
        last=coarse[:,:,-1]
        features=torch.cat((last,last-coarse[:,:,-2],last-coarse.mean(dim=2),
                            coarse.diff(dim=2).square().mean(dim=2).sqrt()),1)
        value=self.map((features/UNIT).asinh()).unflatten(1,(32,2))
        return high(unpacked(last.unsqueeze(2)+value*UNIT))


def windows(x,p):
    pairs=[(p(x[:,:,:k]),high(x[:,:,k:k+2])) for k in (4,6,8)]
    return tuple(torch.cat(u,dim=2) for u in zip(*pairs))


class FineCorrector(nn.Module):
    def __init__(self):
        super().__init__()
        self.current=nn.Sequential(nn.Conv3d(96,24,(1,3,3),padding=(0,1,1)),nn.SiLU(),
                                   nn.Conv3d(24,18,(3,1,1),padding=(1,0,0)),nn.SiLU())
        self.past=nn.Sequential(nn.Conv3d(32,16,(1,3,3),padding=(0,1,1)),nn.SiLU(),nn.Conv3d(16,12,1))
        self.query=nn.Conv3d(18,4,1)
        self.output=nn.Sequential(nn.Conv3d(26,20,(1,3,3),padding=(0,1,1)),nn.SiLU(),nn.Conv3d(20,32,1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self,query,alternate,axis,error,arm):
        v=alternate if arm=="fine_history_query" else query
        z=self.current(torch.cat((v,axis),dim=1))
        if arm=="fine_absolute":
            error=error.abs()
        elif arm=="fine_mismatch":
            error=matched_mismatch(error)
        keys,values=self.past((packed(error)/UNIT).asinh()).split((4,8),dim=1)
        mix=(torch.einsum("ncthw,ncshw->ntshw",self.query(z),keys)*.5).softmax(dim=2)
        state=torch.einsum("ntshw,ncshw->ncthw",mix,values)
        d=UNIT*high(unpacked(self.output(torch.cat((z,state),dim=1))))
        return d,state


def fit_proxy(path,past,order,identity):
    torch.manual_seed(42)
    p=FineProxy().cuda()
    weights=path/"proxy.pt"
    if (path/"receipt.json").exists():
        r=verify(path)
        assert r["definition"]==identity and h_ok(weights,r)
        p.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
        return p.eval()
    opt=torch.optim.AdamW(p.parameters(),lr=.001,weight_decay=.001)
    raw=[]
    for step,j in enumerate(order,1):
        want,truth=windows(past[j],p)
        err=(want-truth).square().mean()
        opt.zero_grad(set_to_none=True)
        (err/UNIT**2).backward()
        grad=nn.utils.clip_grad_norm_(p.parameters(),.8)
        if step==2:
            assert p.map[0].weight.grad.norm()>0
        opt.step()
        raw.append(dict(step=step,mse=err.item(),grad=grad.item()))
    pd.DataFrame(raw).to_csv(path/"train.csv",index=False)
    torch.save(p.state_dict(),weights)
    save_receipt(path,"receipt.json",definition=identity,updates=len(order),observed_targets_only=True,
                 new_native_denoises=0,new_confirmation_opened=0)
    return p.eval()


def h_ok(path,r):
    return sha_file(path)==r["products"][path.name]


@torch.no_grad()
def make(panel,idx,anchor,proxy):
    raw=panel.data
    refs=raw["refs"]
    x=raw["x"][idx]
    rates=x.new_tensor(raw["rows"].iloc[idx].rate.to_numpy())
    b,h,c=refs["native"][idx],refs[HISTORY][idx],anchor(panel,idx)
    values=common_observed(x,rates)
    out,known=windows(values,proxy)
    p=lambda x:(packed(high(x))/UNIT).asinh()
    last=values[:,:,-1:]
    individual=p(b-h)
    historic=p(h-last)
    shared=torch.cat((p(c-h),historic),dim=1)
    return (individual,historic,shared,known-out),c


@torch.inference_mode()
def predict(net,x,arm):
    return torch.cat([net(*(u[j] for u in x),arm)[0].cpu() for j in torch.arange(len(x[0])).split(10)])


def train(path,x,base,y,arm,order,data,proof):
    if (path/"receipt.json").exists():
        assert verify(path)["definition"]==proof
        return
    torch.manual_seed(42)
    net=FineCorrector().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.001)
    stats,val=[],[]
    for step,j in enumerate(order,1):
        delta,state=net(*(u[j] for u in x),arm)
        pred=base[j]+delta
        error=(pred-y[j]).square()
        opt.zero_grad(set_to_none=True)
        (error.mean()/UNIT**2).backward()
        grad=nn.utils.clip_grad_norm_(net.parameters(),.8)
        if step==1:
            assert torch.equal(pred,base[j]) and net.output[-1].weight.grad.norm()>0
        if step==2:
            assert net.past[0].weight.grad.norm()>0 and coarse(delta).abs().max()<1e-7
        opt.step()
        vals=(error.mean(),error[:,:,:1].mean(),error[:,:,:5].mean(),error[:,:,-5:].mean(),
              delta.square().mean(),state.var(),grad)
        stats.append([step,*torch.stack(vals).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(net.state_dict(),path/f"step{step}.pt")
            for p,fields,center in data:
                e=center.cpu()+predict(net,fields,arm)-p.data["y"].cpu()
                val.append([step,p.scope,e.square().mean().item(),high(e).square().mean().item()])
    pd.DataFrame(stats,columns=["step","mse","first","early5","late5","energy","state_variance","gradient"]).to_csv(path/"train.csv",index=False)
    pd.DataFrame(val,columns=["step","scope","mse","fine_mse"]).to_csv(path/"validation.csv",index=False)
    save_receipt(path,"receipt.json",definition=proof,updates=len(order),parameters=sum(p.numel() for p in net.parameters()),
                 new_native_denoises=0,new_confirmation_opened=0)


def run():
    torch.backends.cuda.matmul.allow_tf32=False
    bank=MatchedWindows()
    out=ROOT/"fine"/"mixed_42"
    out.mkdir(exist_ok=True,parents=True)
    parent=FITS/"mixed_prefix_42_480"
    note=out/"definition.json"
    identity=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"FINE_READOUT.md"),data=bank.provenance,
                  archive=sha_file(RECORD/"receipt.json"),same_anchor=sha_file(parent/"receipt.json"),arms=list(ARMS))
    if not note.exists():
        write(note,identity)
    assert read_json(note)==identity
    rows,utility,bands,fits=[],[],[],{}
    for f,_ in enumerate(FOLDS):
        a,b,targets,matches,_,cutoff,*_=bank.fold(f)
        n=len(a.data["rows"])
        ids=matched_ids(matches,n)
        spec=[(a,ids["measured"]),(b,[j-n for j in ids["numerical"]])]
        anchor,_=strategy("mixed",f,42,cutoff)
        order=read_json(parent/str(f)/"direct_moment"/"order.json")
        def subset(p,ii):
            x=p.data["x"][ii]
            return common_observed(x,x.new_tensor(p.data["rows"].iloc[ii].rate.to_numpy()))
        source=torch.cat([subset(p,ii) for p,ii in spec])
        local=out/str(f)/"proxy"
        local.mkdir(exist_ok=True,parents=True)
        proxy=fit_proxy(local,source,order,sha_file(note))
        fits[f"{f}/proxy"]=sha_file(local/"receipt.json")
        sets=[make(p,idx,anchor,proxy) for p,idx in spec]
        x=tuple(torch.cat((a,b)) for a,b in zip(sets[0][0],sets[1][0]))
        c=torch.cat([b for _,b in sets])
        y=torch.cat([p.data["y"][idx] for p,idx in spec])
        seen={k for p,i in spec for k in tensor_keys(p.data["x"][i])}
        data=[]
        for p in targets:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            z,base=make(p,slice(None),anchor,proxy)
            data.append((p,z,base))
            records(rows,p,f,"fine_anchor",0,42,base.cpu())
        for arm in ARMS:
            dst=out/str(f)/arm
            dst.mkdir(exist_ok=True,parents=True)
            train(dst,x,c,y,arm,order,data,sha_file(note))
            fits[f"{f}/{arm}"]=sha_file(dst/"receipt.json")
            for step in STEPS:
                w=dst/f"step{step}.pt"
                assert h_ok(w,read_json(dst/"receipt.json"))
                model=FineCorrector().cuda().eval()
                model.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
                for p,inputs,base in data:
                    pred=predict(model,inputs,arm)
                    point=base.cpu()+pred
                    records(rows,p,f,arm,step,42,point)
                    signed_rows(utility,p,arm,"mixed",f,42,step,point,pred)
                    if step==480:
                        e=p.data["y"].cpu()-base.cpu()
                        torch.testing.assert_close(coarse(e),coarse(e-pred),rtol=1e-5,atol=1e-7)
                        stats=torch.stack([v.square().mean((1,2,3,4)) for v in (e,e-pred,high(e),high(e-pred))],1)
                        for tags,v in zip(p.data["rows"][["file","boundary","rate","group"]].to_dict("records"),stats.tolist()):
                            bands.append(dict(**tags,scope=p.scope,fold=f,arm=arm,base=v[0],mse=v[1],fine_base=v[2],fine_new=v[3]))
            print("frozen observed fine proxy and matched fine response",f,arm,flush=True)
    values=with_columns(pd.DataFrame(rows))
    key=["scope","file","boundary","rate","arm","checkpoint","seed"]
    assert not values.duplicated(key+["lead"]).any() and values.groupby(key).lead.nunique().eq(20).all()
    values.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(bands).to_csv(out/"window_bands.csv",index=False)
    save_receipt(out,"receipt.json",definition=sha_file(note),fits=fits,updates=len(fits)*480,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    configure()
    run()
