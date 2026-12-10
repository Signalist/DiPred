"""Compare signed control and learned-forecaster support at identical local error energy."""
import argparse

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from fit_regime_probe import STEPS, evaluate, restore as restore_regime, train as train_regime
from fit_signed_state import inputs as scoring_inputs,readouts,schedule
from frame_context import CUTS
from regime_data import ROOT,SCALE, concatenate,space
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_external import GZIP
from short_surrogate import OUT as SHORT,forecasters,load_inputs,restore

OUT=ROOT/"surrogate_regime"
ARMS=("learned_power","learned_signed","matched_old_sign")


def cell_rms(e):
    return space(e.square()).mean(2,keepdim=True).sqrt()


def cell_expand(q):
    return q.repeat_interleave(8,dim=-2).repeat_interleave(8,dim=-1)


@torch.no_grad()
def extras(panel,bundle,forecast):
    power,learned,matched=[],[],[]
    defects=[]
    base,truth,alternatives=bundle[2:]
    p=panel["x"]
    for i,cut in enumerate(CUTS):
        f=forecast[:,i]
        z=(truth[:,i]-f)/SCALE
        other=(truth[:,i]-base[:,i])/SCALE
        ez,eo=cell_rms(z),cell_rms(other)
        degenerate=eo<=1e-6
        e0=other*cell_expand(ez/eo.clamp_min(1e-6))
        e0=torch.where(cell_expand(degenerate),z.abs(),e0)
        defects.append(int(degenerate.sum()))
        torch.testing.assert_close(cell_rms(e0),ez,atol=5e-6,rtol=3e-5)
        step=torch.diff(f,dim=2,prepend=p[:,:,cut-1:cut])/SCALE
        alt=(alternatives[:,i]-f)/SCALE
        q,v=(d/(d.square().mean((1,2),keepdim=True)+.01).sqrt() for d in (step,alt))
        amp=torch.cat(tuple(space(d.square().mean(dim=1,keepdim=True)).mean(dim=2) for d in (q,v)),dim=1)
        power.append(torch.cat((ez.squeeze(2),amp.sqrt()),dim=1).asinh())
        def signed(error):
            a=space(error).mean(dim=2)
            b=space(torch.cat(tuple((error*d).mean(dim=1,keepdim=True) for d in (q,v)),dim=1)).mean(dim=2)
            return torch.cat((a,b),dim=1).asinh()
        learned.append(signed(z))
        matched.append(signed(e0))
    packs=tuple(torch.cat(v,dim=1).unsqueeze(2).expand(-1,-1,panel["fixed"].shape[2],-1,-1)
                for v in (power,learned,matched))
    return packs,defects


def pack(p, extension, arm):
    power,learned,old_sign=extension
    s={"learned_signed":learned,"matched_old_sign":old_sign}.get(arm)
    return torch.cat((p,power,torch.zeros_like(learned) if s is None else s),dim=1)


def indexed(p,ids):
    return {k:p[k][ids] for k in ("fixed","x")}


def fit(seed):
    old,new,original,added,identity=load_inputs()
    weights=SHORT/str(seed)
    receipt=read_json(weights/"receipt.json")
    out=OUT/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    definition=out/"definition.json"
    spec=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"SURROGATE_PROTOCOL.md"),
              probe_trainer=sha_file(ROOT/"fit_regime_probe.py"),pretraining=sha_file(weights/"receipt.json"),
              identity=identity,seed=seed,folds=[list(g) for g in FOLDS],steps=list(STEPS),arms=list(ARMS))
    if definition.exists():
        assert read_json(definition)==spec
    else:
        write(definition,spec)
    stamp=sha_file(definition)
    raw,part,tile,models,match=[],[],[],{},[]
    for fold,g in enumerate(FOLDS):
        i,j=fold_arrays(old["rows"].to_dict("records"),g)
        n,_=fold_arrays(new["rows"].to_dict("records"),g)
        p=concatenate(old,new,i,n)
        dset=tuple(torch.cat((a[i],b[n])) for a,b in zip(original,added))
        dheld=tuple(a[j] for a in original)
        groups=sorted(p["rows"].group.unique())
        f=torch.empty_like(dset[2])
        assigned=set()
        for part_id,seen in enumerate((groups[::2],groups[1::2])):
            key=f"{fold}/inner{part_id}"
            folder=weights/key
            assert sha_file(folder/"receipt.json")==receipt["fits"][key]
            rows=p["rows"][~p["rows"].group.isin(seen)].index.to_list()
            assert assigned.isdisjoint(rows)
            assigned.update(rows)
            f[rows]=forecasters(dset,rows,restore(folder))
        assert len(assigned)==len(p["rows"]) and f.isfinite().all()
        key=f"{fold}/full"
        folder=weights/key
        assert sha_file(folder/"receipt.json")==receipt["fits"][key]
        plus=forecasters(dheld,list(range(len(j))),restore(folder))
        train_pack, d1=extras(p,dset,f)
        test_pack,d2=extras(indexed(old,j),dheld,plus)
        match.extend(dict(fold=fold,cut=cut,train_degenerate=x,held_degenerate=y) for cut,x,y in zip(CUTS,d1,d2))
        order=schedule(p,list(range(len(p["rows"]))),seed+fold)
        meta=scoring_inputs(old,j)
        for label,field in old["refs"].items():
            raw.extend(readouts(meta,field[j],label,0,seed,"numerical",fold))
        for arm in ARMS:
            folder=out/str(fold)/arm
            a=pack(p["fixed"],train_pack,arm)
            b=pack(old["fixed"][j],test_pack,arm)
            train_regime(a,p["truth"],p["active"],folder,order,seed,stamp)
            models[str(folder.relative_to(out))]=sha_file(folder/"receipt.json")
            with torch.inference_mode():
                for step in STEPS:
                    c=restore_regime(folder,b.shape[1],step)(b)*old["active"][j]
                    r,e,t=evaluate(meta,old,j,c,arm,step,seed,fold)
                    raw.extend(r)
                    part.extend(e)
                    tile.append(t)
            print(seed,fold,arm,"fit and scored",flush=True)
    p=pd.DataFrame(raw)
    k=["file","boundary","rate","arm","checkpoint"]
    assert not p.duplicated(k+["lead"]).any() and p.groupby(k).lead.nunique().eq(20).all()
    p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16))
        ).to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(part).to_csv(out/"signed_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(tile,ignore_index=True).to_csv(out/"signed_tiles.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(match).to_csv(out/"energy_match.csv",index=False)
    write(out/"receipt.json",dict(definition=stamp,fits=models,updates=len(models)*STEPS[-1],
        new_native_denoises=0,new_confirmation_opened=0,
        products={p.name:sha_file(p) for p in out.iterdir() if p.is_file() and p.name!="receipt.json"}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    fit(p.parse_args().seed)
