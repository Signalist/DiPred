"""Issue the frozen credit and parallel treatments on the registered older original-file holds."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pandas as pd
import torch

from differential_data import Support
from field_data import numerical_source
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from innovation_assay import long_rows, measures
from score_innovation_assay import files, shared_clock
from score_phase_tangents import boot, gain
from spatial_model import SpatialCorrector
from stage_refinement_fields import filestamp


HERE=Path(__file__).resolve().parent
OUT=HERE/"results"/"old_transfer"
ANCHOR=HERE.parent/"mixed_clock_transfer"
STEPS=(128,384)
SEEDS=(42,7,109)
ARMS=("first_weighted","parallel")
spec=spec_from_file_location("credit_old_source_replay",ANCHOR/"replay.py")
assert spec is not None and spec.loader is not None
previous=module_from_spec(spec)
spec.loader.exec_module(previous)


@torch.no_grad()
def run():
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    pack=numerical_source("source_held",Support())
    identity=previous.validate_source(pack["meta"])
    base=pack["center"]
    y=pack["truth"].cpu()
    mask=torch.ones_like(y[:,:1])
    records=[]
    weights={}
    model=SpatialCorrector(width=16).cuda().eval()
    for arm in ARMS:
        for s in SEEDS:
            root=HERE/"results"/arm
            if s!=42:
                root=root/"replication"/str(s)
            for step in STEPS:
                prediction=torch.empty_like(base)
                for group,rows in pack["meta"].groupby("group"):
                    ix=rows.index.to_numpy()
                    folder=root/str(int(group))/"model"
                    fn=f"step{step}.pt"
                    trusted(folder,fn)
                    w=folder/fn
                    weights[f"{arm}/{s}/{step}/{int(group)}"]=filestamp(w)
                    model.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
                    delta,_=model(pack["query"]["empty_recurrent"][ix],pack["scale"][ix],arm!="parallel")
                    prediction[ix]=base[ix]+delta
                p=prediction.cpu()
                raw=long_rows(pack["meta"],s,"old_credit_transfer",arm,
                              measures(y,p,mask,base.cpu(),p-base.cpu())).assign(checkpoint=step)
                records.append(raw)
    orig=ANCHOR/"results"
    trusted(orig,"leads.csv.gz")
    locked=pd.read_csv(orig/"leads.csv.gz")
    locked=locked[locked.arm.isin(("mixed_direct","empty_recurrent","native","simple_refit","frozen_spatial"))]
    z=pd.concat((locked,*records),ignore_index=True)
    keys=["file","group","origin","rate","boundary","seed","arm","checkpoint","lead"]
    assert not z.duplicated(keys).any() and z.groupby(keys[:-1]).lead.nunique().eq(20).all()
    m=z.assign(first=z.mse.where(z.lead.eq(1)),early5=z.mse.where(z.lead.le(5)),late5=z.mse.where(z.lead.ge(16)))
    summary=[]
    for step,d in m.groupby("checkpoint"):
        plans=[("full",d),*((f"rate{r}",v) for r,v in d.groupby("rate")),
               *((f"matched{r}",v) for r,v in shared_clock(d).groupby("rate"))]
        for clock,scope in plans:
            metrics=("mse",) if clock.startswith("matched") else ("mse","first","early5","late5","mean_field","dynamic","lag1","lag4")
            for seed,r in ((0,scope),*scope.groupby("seed")):
                table=files(r,["arm"],metrics)
                for metric in metrics:
                    w=table[metric].unstack("arm")
                    for arm in ARMS:
                        for ref in ("mixed_direct","empty_recurrent","frozen_spatial"):
                            summary.append(dict(checkpoint=step,clock=clock,seed=seed,metric=metric,
                                                arm=arm,reference=ref,**boot(w[[arm,ref]],gain)))
    OUT.mkdir(exist_ok=True)
    z.to_csv(OUT/"leads.csv.gz",index=False,compression=GZIP)
    score=pd.DataFrame(summary)
    score.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),weights=weights,identity=identity,held_windows=len(y),
         seeds=list(SEEDS),old_scores=filestamp(orig/"receipt.json"),new_native_denoises=0,
         new_confirmation_opened=0,updates=0)
    what=score.query('checkpoint==384 and seed==0 and ((clock=="full" and metric=="mse") or (clock=="rate1" and metric=="first"))')
    print(what.round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
