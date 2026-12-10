"""Predict signed residual direction coefficients using legal short observed support."""
import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file,write
from fit_numerical import terms
from fit_signed_state import inputs, readouts, schedule
from regime_data import ARMS, CENTER, ROOT, SCALE, assemble, concatenate, cue_pack, datasets
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_external import GZIP

STEPS = (160,480)
OUT = ROOT/"probe"


class RegimeHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.context = nn.Sequential(nn.Conv3d(channels,24,1),nn.SiLU(),
                                     nn.Conv3d(24,24,3,padding=1),nn.SiLU())
        self.coefficient = nn.Conv3d(24,2,1)
        nn.init.zeros_(self.coefficient.weight)
        nn.init.zeros_(self.coefficient.bias)

    def forward(self,cues):
        return SCALE*self.coefficient(self.context(cues))


def train(cues, label, valid, folder, order, seed, stamp):
    folder.mkdir(parents=True,exist_ok=True)
    note = folder/"receipt.json"
    if note.exists():
        r = read_json(note)
        assert r["definition"]==stamp and r["draws"]==sha_file(folder/"order.json")
        assert all(sha_file(folder/k)==v for k,v in r["products"].items())
        assert read_json(folder/"order.json")==order
        return
    torch.manual_seed(seed)
    model = RegimeHead(cues.shape[1]).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    track = []
    for step,indices in enumerate(order,1):
        coefficient = model(cues[indices])*valid[indices]
        loss = ((coefficient-label[indices])/SCALE).square()
        if step==1:
            assert coefficient.count_nonzero().item()==0
        opt.zero_grad(set_to_none=True)
        loss.mean().backward()
        grad = nn.utils.clip_grad_norm_(model.parameters(),1)
        basis_grad = model.context[0].weight.grad.norm()
        if step==2:
            assert basis_grad.item()>0
        opt.step()
        track.append([step,*torch.stack((loss.mean(),grad,basis_grad,coefficient.square().mean(),
                                         (coefficient*label[indices]).mean())).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(model.state_dict(),folder/f"step{step}.pt")
    assert np.isfinite(track).all()
    pd.DataFrame(track,columns=["step","projected_mse","gradient","context_gradient","energy","alignment"]).to_csv(
        folder/"train.csv",index=False)
    write(folder/"order.json",order)
    write(note,dict(definition=stamp,draws=sha_file(folder/"order.json"),updates=len(track),
        parameters=sum(v.numel() for v in model.parameters()),
        products={p.name:sha_file(p) for p in folder.iterdir() if p!=note}))


def restore(folder, channels, step):
    path = folder/f"step{step}.pt"
    assert sha_file(path)==read_json(folder/"receipt.json")["products"][path.name]
    model = RegimeHead(channels).cuda().eval()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return model


def tile_rows(meta, coefficient, target, valid, step, seed, arm):
    batch,c,steps,h,w = coefficient.shape
    tab = pd.DataFrame(dict(
        prediction=coefficient.cpu().reshape(-1).numpy(),
        actual=target.cpu().reshape(-1).numpy(),valid=valid.cpu().reshape(-1).numpy(),
        direction=np.tile(np.repeat(["history","orthogonal_native"],steps*h*w),batch),
        time_block=np.tile(np.repeat(np.arange(steps),h*w),batch*c),
        tile_y=np.tile(np.repeat(np.arange(h),w),batch*c*steps),
        tile_x=np.tile(np.arange(w),batch*c*steps*h)))
    ids = pd.DataFrame(meta.rows)[["file","boundary","rate","group"]]
    return pd.concat((ids.loc[ids.index.repeat(c*steps*h*w)].reset_index(drop=True),tab),axis=1).assign(
        arm=arm,checkpoint=step,seed=seed)


def empirical(source, rates):
    t = source["truth"]
    code = torch.as_tensor(source["rows"].rate.to_numpy(),device=t.device)
    values = torch.stack([t[code.eq(rate)].mean(dim=0) for rate in (1,2)])
    return values[rates-1]


@torch.no_grad()
def evaluate(meta, old, held, coefficient, label, step, seed, fold):
    center = old["c"][held]
    vectors = tuple(d[held] for d in old["basis"])
    y = assemble(center,vectors,coefficient)
    true = old["truth"][held]
    a = ((meta.target-y.cpu()).square().mean((1,2,3,4)) - (meta.target-center.cpu()).square().mean((1,2,3,4)))
    z = (coefficient.square()-2*coefficient*true).sum(1).mean((1,2,3)).cpu()
    assert torch.allclose(a,z,atol=1e-7,rtol=2e-5),(label,float((a-z).abs().max()))
    tab = tile_rows(meta,coefficient,true,old["active"][held],step,seed,label)
    return (readouts(meta,y,label,step,seed,"numerical",fold),
            terms(meta,center.cpu(),y.cpu(),label,step,seed,fold),tab)


def run(seed):
    old,new,identity = datasets()
    out=OUT/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    spec=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),loader=sha_file(ROOT/"regime_data.py"),
              identity=identity,seed=seed,folds=[list(g) for g in FOLDS],steps=list(STEPS),arms=list(ARMS))
    definition=out/"definition.json"
    if definition.exists():
        assert read_json(definition)==spec
    else:
        write(definition,spec)
    stamp=sha_file(definition)
    rows,energies,tiles,models,coverage=[],[],[],{},[]
    for fold, groups in enumerate(FOLDS):
        ids,held=fold_arrays(old["rows"].to_dict("records"),groups)
        extra,_=fold_arrays(new["rows"].to_dict("records"),groups)
        src=concatenate(old,new,ids,extra)
        assert set(src["rows"].file).isdisjoint(old["rows"].iloc[held].file)
        counts=src["rows"].groupby(["file","rate"]).boundary.nunique()
        assert counts.eq(6).all()
        coverage.append(dict(fold=fold,training_windows=len(src["rows"]),held_windows=len(held),originals=counts.size//2))
        order=schedule(src,list(range(len(src["rows"]))),seed+fold)
        meta=inputs(old,held)
        rates=torch.as_tensor(old["rows"].iloc[held].rate.to_numpy(),device=src["truth"].device)
        for label,field in old["refs"].items():
            rows.extend(readouts(meta,field[held],label,0,seed,"numerical",fold))
        actual=old["truth"][held]
        mask=old["active"][held]
        upper = {"source_tile_mean":empirical(src,rates)*mask,
                 "oracle_orthogonal_native":actual*actual.new_tensor([0,1])[None,:,None,None,None],
                 "oracle_two_axes":actual}
        for label,coefficient in upper.items():
            a,b,c=evaluate(meta,old,held,coefficient,label,STEPS[-1],seed,fold)
            rows.extend(a)
            energies.extend(b)
            tiles.append(c)
        for arm in ARMS:
            folder=out/str(fold)/arm
            fitting=cue_pack(src["fixed"],src["extras"],arm)
            serving=cue_pack(old["fixed"][held],tuple(t[held] for t in old["extras"]),arm)
            train(fitting,src["truth"],src["active"],folder,order,seed,stamp)
            models[str(folder.relative_to(out))]=sha_file(folder/"receipt.json")
            for step in STEPS:
                with torch.inference_mode():
                    model=restore(folder,serving.shape[1],step)
                    coefficient=model(serving)*mask
                    a,b,c=evaluate(meta,old,held,coefficient,arm,step,seed,fold)
                rows.extend(a)
                energies.extend(b)
                tiles.append(c)
            print(seed,fold,arm,"fit and evaluated",flush=True)
    k=["file","boundary","rate","arm","checkpoint"]
    p=pd.DataFrame(rows)
    assert len(p.groupby(k))==len(p)/20 and p.groupby(k).lead.nunique().eq(20).all()
    p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16))
        ).to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(energies).to_csv(out/"signed_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(tiles,ignore_index=True).to_csv(out/"signed_tiles.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(coverage).to_csv(out/"coverage.csv",index=False)
    write(out/"receipt.json",dict(definition=stamp,fits=models,updates=len(models)*STEPS[-1],
        new_native_denoises=0,new_confirmation_opened=0,
        products={f.name:sha_file(f) for f in out.iterdir() if f.is_file() and f.name!="receipt.json"}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    run(args.seed)
