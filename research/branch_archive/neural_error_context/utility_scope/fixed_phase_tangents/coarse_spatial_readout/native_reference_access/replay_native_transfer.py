"""Replay the Native-access refits on separately registered old numerical originals."""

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
OLD=HERE.parent/"mixed_clock_transfer"
OUT=HERE/"results"/"old_transfer"
SEEDS=(42,7,109)
STEPS=(128,384)
ARMS=("inherited_native","strict_history")


def local(name,path):
    spec=spec_from_file_location(name,path)
    assert spec is not None and spec.loader is not None
    m=module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@torch.no_grad()
def run():
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    replay=local("old_access_replay",OLD/"replay.py")
    ablation=local("local_native_ablation",HERE/"ablate_native.py")
    p=numerical_source("source_held",Support())
    identity=replay.validate_source(p["meta"])
    packet=dict(query=p["query"]["empty_recurrent"],base=p["center"],scale=p["scale"])
    packets=(ablation.hidden_native(packet),ablation.hidden_native(packet,p["history_center"]))
    initial=p["center"].cpu()
    y=p["truth"].cpu()
    mask=torch.ones_like(y[:,:1])
    model=SpatialCorrector(width=16).cuda().eval()
    written=[]
    known_weights={}
    for seed in SEEDS:
        root=HERE/"results"
        if seed!=42:
            root=root/"replication"/str(seed)
        for arm,sample in zip(ARMS,packets):
            for step in STEPS:
                result=torch.empty_like(sample["base"])
                for g,rows in p["meta"].groupby("group"):
                    ix=rows.index.to_numpy()
                    loc=root/str(int(g))/arm
                    name=f"step{step}.pt"
                    trusted(loc,name)
                    known_weights[f"{seed}/{arm}/{step}/{int(g)}"]=filestamp(loc/name)
                    model.load_state_dict(torch.load(loc/name,map_location="cpu",weights_only=True))
                    delta,_=model(sample["query"][ix],sample["scale"][ix],True)
                    result[ix]=sample["base"][ix]+delta
                fields=result.cpu()
                score=measures(y,fields,mask,initial,fields-initial)
                written.append(long_rows(p["meta"],seed,"old_native_access",arm,score).assign(checkpoint=step))
        hist=p["history_center"].cpu()
        for step in STEPS:
            score=measures(y,hist,mask,initial,hist-initial)
            written.append(long_rows(p["meta"],seed,"old_native_access","frozen_history",score).assign(checkpoint=step))
    locked=OLD/"results"
    trusted(locked,"leads.csv.gz")
    prior=pd.read_csv(locked/"leads.csv.gz")
    prior=prior[prior.arm.isin(("mixed_direct","empty_recurrent","native","simple_refit","frozen_spatial"))]
    data=pd.concat((prior,*written),ignore_index=True)
    keys=["file","group","origin","rate","boundary","seed","arm","checkpoint","lead"]
    assert not data.duplicated(keys).any() and data.groupby(keys[:-1]).lead.nunique().eq(20).all()
    rows=[]
    d=data.assign(first=data.mse.where(data.lead.eq(1)),early5=data.mse.where(data.lead.le(5)),late5=data.mse.where(data.lead.ge(16)))
    for step,q in d.groupby("checkpoint"):
        for scope,v in [("full",q),*((f"rate{k}",x) for k,x in q.groupby("rate")),
                        *((f"matched{k}",x) for k,x in shared_clock(q).groupby("rate"))]:
            metrics=("mse",) if scope.startswith("matched") else ("mse","first","early5","late5","mean_field","dynamic","lag1","lag4")
            for seed,s in ((0,v),*v.groupby("seed")):
                field=files(s,["arm"],metrics)
                for metric in metrics:
                    points=field[metric].unstack("arm")
                    for arm,ref in (("mixed_direct","inherited_native"),("mixed_direct","strict_history"),
                                    ("inherited_native","strict_history"),("mixed_direct","empty_recurrent"),
                                    ("inherited_native","empty_recurrent"),("strict_history","empty_recurrent")):
                        rows.append(dict(checkpoint=step,clock=scope,seed=seed,metric=metric,arm=arm,reference=ref,
                                         **boot(points[[arm,ref]],gain)))
    OUT.mkdir(exist_ok=True)
    data.to_csv(OUT/"leads.csv.gz",index=False,compression=GZIP)
    pairs=pd.DataFrame(rows)
    pairs.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),weights=known_weights,old_scores=filestamp(locked/"receipt.json"),identity=identity,
         windows=len(y),seeds=list(SEEDS),new_native_denoises=0,updates=0,new_confirmation_opened=0)
    print(pairs.query('checkpoint==384 and clock=="full" and metric=="mse" and seed==0').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
