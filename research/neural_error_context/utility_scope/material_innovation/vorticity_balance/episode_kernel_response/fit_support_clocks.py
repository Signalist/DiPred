"""Train equal-budget observed proxies on the same labels at different lead lengths."""
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file,write
from data_band import MatchedWindows
from episode_model import UNIT,basis_context,coarse
from fit_horizon_state import save_receipt,verify
from hidden_cache import tensor_keys
from medium_matching import matched_ids,ordered_draws
from prefix_model import PrefixVelocity
from prepare_prefix_direction import common_observed
from ridge_data import FOLDS
from run_innovations import read_json
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"support_clocks"
DESIGNS={"rolling":((4,2),(6,2),(8,2)),"fixed_early":((4,6),)}
UPDATES=480


def issue(proxy,history,mode):
    keys,issued,actual,base=[],[],[],[]
    for c,width in DESIGNS[mode]:
        prefix=history[:,:,:c]
        time=torch.arange(1,width+1,device=history.device).repeat(len(history))
        y,_=proxy(prefix.repeat_interleave(width,dim=0),torch.full_like(time,2),time)
        y=y.unflatten(0,(len(history),width)).transpose(1,2)
        age=(time.view(len(history),width)*.04).to(history)
        keys.append(basis_context(prefix,y,age))
        issued.append(y)
        base.append(prefix[:,:,-1:].expand_as(y))
        actual.append(history[:,:,c:c+width])
    forecast,target,persistence=(torch.cat(v,dim=2) for v in (issued,actual,base))
    assert torch.equal(target,history[:,:,4:10])
    return torch.cat(keys,dim=2),forecast,target,persistence


def encode(proxy,x,rates,mode):
    h=coarse(common_observed(x,rates))
    s,y,t,_=issue(proxy,h,mode)
    return s,(t-y)/UNIT


def load(path):
    old=verify(path)
    f=path/"prefix.pt"
    assert old["products"][f.name]==sha_file(f)
    model=PrefixVelocity().cuda().eval()
    model.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    return model


def fit(path,mode,history,order,held,seed,definition):
    if (path/"receipt.json").exists():
        assert verify(path)["definition"]==definition
        return
    torch.manual_seed(seed)
    net=PrefixVelocity().cuda()
    optim=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0005)
    train,rows=[],[]
    for step,ids in enumerate(order,1):
        _,forecast,y,p=issue(net,history[ids],mode)
        err=(forecast-y).square()
        optim.zero_grad(set_to_none=True)
        (err.mean()/UNIT**2).backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),1.)
        enc=net.encoder[0].weight.grad.norm()
        if step==1:
            assert torch.equal(forecast,p) and net.readout.grad.norm()>0
        if step==2:
            assert enc>0
        optim.step()
        train.append([step,err.mean().item(),(p-y).square().mean().item(),norm.item(),enc.item()])
        if step in (120,240,480):
            with torch.no_grad():
                for panel,meta in held:
                    _,forecast,y,p=issue(net,panel,mode)
                    risks=(forecast-y).square().mean((1,3,4)).cpu().tolist()
                    base=(p-y).square().mean((1,3,4)).cpu().tolist()
                    times=[i for _,n in DESIGNS[mode] for i in range(1,n+1)]
                    for row,v,w in zip(meta,risks,base):
                        for j,(r,b,k) in enumerate(zip(v,w,times),5):
                            rows.append(dict(**row,stage=step,common_obs_index=j,lead=k,seconds=.04*k,
                                             mse=r,persistence_mse=b))
    assert torch.isfinite(torch.tensor(train)).all()
    pd.DataFrame(train,columns=["step","mse","persistence","gradient","encoder_gradient"]).to_csv(path/"train.csv",index=False)
    pd.DataFrame(rows).to_csv(path/"held_observed.csv.gz",index=False,compression=dict(method="gzip",mtime=0))
    write(path/"order.json",order)
    torch.save(net.state_dict(),path/"prefix.pt")
    save_receipt(path,"receipt.json",definition=definition,updates=len(order),labels="six observed target times only",
                 parameters=sum(v.numel() for v in net.parameters()),new_native_denoises=0,new_confirmation_opened=0)


def run():
    data=MatchedWindows()
    OUT.mkdir(exist_ok=True)
    proofs={}
    for f,g in enumerate(FOLDS):
        a,b,targets,matching,*_=data.fold(f)
        n=len(a.data["rows"])
        filtered=matched_ids(matching,n)
        source=((a,filtered["measured"]),(b,[i-n for i in filtered["numerical"]]))
        common=[]; keys=[]
        for p,ids in source:
            x=p.data["x"][ids]
            rates=x.new_tensor(p.data["rows"].rate.to_numpy())[ids]
            common.append(coarse(common_observed(x,rates)))
            keys.extend(tensor_keys(x))
        values=torch.cat(common)
        global_ids={u:j for j,u in enumerate(filtered["mixed"])}
        order=[[global_ids[u] for u in line[::2]] for line in ordered_draws(matching,n,UPDATES,42+f)["mixed"]]
        held=[]
        for p in targets:
            x=p.data["x"]
            assert set(keys).isdisjoint(tensor_keys(x))
            rates=x.new_tensor(p.data["rows"].rate.to_numpy())
            m=p.data["rows"][["file","group","rate","boundary"]].assign(scope=p.scope).to_dict("records")
            held.append((coarse(common_observed(x,rates)),m))
        root=OUT/str(f)
        root.mkdir(exist_ok=True)
        spec=dict(code=sha_file(__file__),source=data.provenance,fit_hashes=keys,fold=f,groups=list(g),
                  outcomes=list(range(5,11)),designs={k:[list(c) for c in v] for k,v in DESIGNS.items()})
        note=root/"definition.json"
        if not note.exists():
            write(note,spec)
        assert read_json(note)==spec
        candidates={}
        for mode in DESIGNS:
            loc=root/mode
            loc.mkdir(exist_ok=True)
            fit(loc,mode,values,order,held,42,sha_file(note))
            candidates[mode]=sha_file(loc/"receipt.json")
        save_receipt(root,"receipt.json",definition=sha_file(note),arms=candidates,updates=len(candidates)*UPDATES,
                     new_native_denoises=0,new_confirmation_opened=0)
        proofs[str(f)]=sha_file(root/"receipt.json")
        print("matched time coverage of actual observations",f,flush=True)
    save_receipt(OUT,"receipt.json",folds=proofs,updates=len(proofs)*len(DESIGNS)*UPDATES,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run()
