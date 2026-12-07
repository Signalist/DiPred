"""Learn spatial residual states on measured data after a fixed direct corrector."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire import CACHE
from acquire_poitiers import sha_file, write
from build_direct_oof import OUT as DIRECT, data_source, fold_data
from fit_measured_scope import OUT as DIRECT_WEIGHTS, with_columns
from fit_signed_state import inputs, readouts, schedule
from local_context_operator import SCALE, pool
from physical_scores import fit_scores
from run_innovations import read_json
from score_components import checked
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "temporal_state"
MODES = ("one_state", "four_state", "parallel", "four_mispaired", "four_masked")
STEPS = (160, 480)
SEED = 42


class SpatialState(nn.Module):
    def __init__(self):
        super().__init__()
        self.observe = nn.Conv3d(10,8,(3,3,3),padding=1)
        self.queries = nn.Sequential(nn.Conv3d(14,12,3,padding=1), nn.SiLU(),
                                     nn.Conv3d(12,12,(3,1,1),padding=(4,0,0),dilation=(4,1,1)), nn.SiLU())
        self.drive = nn.Conv3d(12,8,1)
        self.score=nn.Conv3d(12,4,1)
        self.gates=nn.Conv2d(20,16,3,padding=1)
        self.decode=nn.Sequential(nn.Conv3d(32,12,3,padding=1), nn.SiLU(), nn.Conv3d(12,2,1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, observation, errors, query, mode):
        if mode=="four_mispaired":
            errors = errors.roll(4,dims=2)
        elif mode=="four_masked":
            errors = torch.zeros_like(errors)
        elif mode not in MODES:
            raise ValueError(mode)
        s = self.observe(torch.cat((observation,errors),dim=1)).tanh()
        initial = [s[:,:,r] for r in (0,3,7,11)]
        q = self.queries(query)
        drives = (self.drive(q) + initial[-1].unsqueeze(2)).tanh().unbind(dim=2)
        weight = self.score(q).softmax(dim=1).unsqueeze(2)
        state = []
        for t, ft in enumerate(q.unbind(dim=2)):
            available = initial + state
            exogenous = initial + list(drives[:t])
            if mode=="parallel":
                memory = exogenous[-4:]
            elif mode=="one_state":
                memory = (*exogenous[-4:-1],available[-1])
            else:
                memory = available[-4:]
            summary = (torch.stack(tuple(memory),dim=1)*weight[:,:,:,t]).sum(dim=1)
            retain,proposal = self.gates(torch.cat((ft,summary),dim=1)).chunk(2,dim=1)
            next_state = torch.lerp(summary,proposal.tanh(),retain.sigmoid())
            state.append(next_state)
        propagated = torch.stack(state,dim=2)
        all_leads = q.mean(dim=2,keepdim=True).expand_as(q)
        raw = self.decode(torch.cat((q,all_leads,propagated),dim=1))
        effect = F.interpolate(raw, size=(20,32,64), mode="trilinear", align_corners=True)*SCALE
        return effect,propagated


def design(part, fixed):
    a,e,_,query=part["features"]
    delta=(pool(fixed-part["c"])/SCALE).asinh()
    return a,e,torch.cat((query,delta),dim=1)


def fit(path, feature, direct, y, mode, draws, lock):
    path.mkdir(parents=True,exist_ok=True)
    proof=path/"receipt.json"
    if proof.exists():
        old=read_json(proof)
        assert old["definition"]==lock and read_json(path/"draws.json")==draws
        assert all(sha_file(path/k)==a for k,a in old["products"].items())
        return
    torch.manual_seed(SEED)
    net=SpatialState().cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.001)
    trace=[]
    for step,i in enumerate(draws,1):
        d,h=net(*(v[i] for v in feature),mode)
        yhat=direct[i]+d
        if step==1:
            assert torch.equal(yhat,direct[i])
        err=((yhat-y[i])/SCALE).square()
        optimizer.zero_grad(set_to_none=True)
        err.mean().backward()
        scale=nn.utils.clip_grad_norm_(net.parameters(),.6)
        g=net.observe.weight.grad[:,8:].norm()
        if step==2:
            assert (g.item()>0) == (mode!="four_masked")
        optimizer.step()
        moments=[err.mean(),err[:,:,0].mean(),err[:,:,:5].mean(),err[:,:,-5:].mean(),d.square().mean(),
                 h.var(unbiased=False),scale,g]
        trace.append((step,*torch.stack(moments).detach().cpu().tolist()))
        if step in STEPS:
            torch.save(net.state_dict(),path/f"step{step}.pt")
    arr=pd.DataFrame(trace,columns=["step","mse","first","early5","late5","increment_energy","state_variance",
                                    "grad","signed_support_grad"])
    assert np.isfinite(arr.to_numpy()).all()
    arr.to_csv(path/"train.csv",index=False)
    write(path/"draws.json",draws)
    write(proof,dict(definition=lock,updates=len(trace),parameters=sum(p.numel() for p in net.parameters()),
           products={f.name:sha_file(f) for f in path.iterdir() if f!=proof}))


def restore(path, step):
    file=path/f"step{step}.pt"
    assert sha_file(file)==read_json(path/"receipt.json")["products"][file.name]
    out=SpatialState().cuda().eval()
    out.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
    return out


@torch.inference_mode()
def predict(net, mode, features):
    return torch.cat([net(*v,mode)[0] for v in zip(*(z.split(8) for z in features))])


def run():
    raw, groups, hashes=data_source()
    parent=DIRECT/"receipt.json"
    r=read_json(parent)
    file=CACHE/r["pack"]
    assert r["pack_sha256"]==sha_file(file) and r["no_stored_future_targets"]
    encoded=torch.load(file,map_location="cpu",weights_only=False)
    assert encoded["definition"]==r["definition"]
    OUT.mkdir(parents=True,exist_ok=True)
    note=OUT/"definition.json"
    identity=dict(code=sha_file(__file__), protocol=sha_file(ROOT/"MEASURED_STATE_PROTOCOL.md"), archives=hashes,
                  direct=sha_file(parent), modes=list(MODES), steps=list(STEPS),seed=SEED)
    if note.exists():
        assert read_json(note)==identity
    else:
        write(note,identity)
    rows, fits=[],{}
    for fold,held in enumerate(groups):
        source,panel,target,j,scope=fold_data(raw,held,fold)
        group=encoded["folds"][fold]
        keys=["file","group","boundary","rate"]
        assert source["rows"][keys].to_dict("records")==group["source"]
        assert target["rows"][keys].to_dict("records")==group["outer"] and scope==group["scope"]
        assert set(source["rows"].group).isdisjoint(target["rows"].group)
        a=group["source_issue"].cuda()
        b=group["outer_issue"].cuda()
        feat=design(source,a)
        actual=design(target,b)
        draw=schedule(source,list(range(len(a))),SEED+fold)
        meta=inputs(panel,j)
        for mode in MODES:
            bind=f"{fold}/{mode}"
            path=OUT/bind
            fit(path,feat,a,source["y"],mode,draw,sha_file(note))
            fits[bind]=sha_file(path/"receipt.json")
            for step in STEPS:
                point=b+predict(restore(path,step),mode,actual)
                rows.extend(dict(t,scope=scope) for t in readouts(meta,point,mode,step,SEED,"measured",fold))
            print(fold,mode,"measured state completed",flush=True)
    output=with_columns(pd.DataFrame(rows))
    ref=checked(DIRECT_WEIGHTS/"42","physical_leads.csv.gz")
    ref=ref[ref.checkpoint.eq(0) | (ref.checkpoint.eq(480) & ref.arm.isin(("expanded_blank","expanded_signed","expanded_motion")))].assign(checkpoint=0)
    full=pd.concat((output,ref),ignore_index=True)
    keys=["scope","file","boundary","rate","arm","checkpoint"]
    assert not full.duplicated(keys+["lead"]).any() and full.groupby(keys).lead.nunique().eq(20).all()
    pairs=[(a,b) for a in MODES for b in ("expanded_blank","expanded_signed","expanded_motion","measured_mean","source_oof_simplex")]
    pairs.extend(("four_state",b) for b in MODES if b!="four_state")
    scores=fit_scores(full,pairs,STEPS)
    files={"physical_leads.csv.gz":full,"paired.csv":scores}
    for name,z in files.items():
        z.to_csv(OUT/name,index=False,compression=GZIP if name.endswith(".gz") else None)
    write(OUT/"receipt.json",dict(definition=sha_file(note),fits=fits,updates=len(fits)*480,
          new_confirmation_opened=0,new_native_denoises=0,products={name:sha_file(OUT/name) for name in files}))
    print(scores.query("view=='full' & rate==0 & checkpoint==480 & metric=='mse' & arm=='four_state'")[
        ["scope","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]].round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
