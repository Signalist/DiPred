"""Compute paired original-file statistics across the fixed resolution seed set."""

from pathlib import Path

import pandas as pd
import torch

from boundary_data import HALF,load_fold
from fit_dynamic import setup
from fit_phase import GZIP,save,trusted
from hidden_resolution import RESOLUTION
from issue_boundary import SCHEMES,prepare,read
from score_innovation_assay import files
from score_phase_tangents import boot,gain
from stage_refinement_fields import filestamp


HERE=Path(__file__).resolve().parent
RESULT=HERE/"resolution_replication"
SEEDS=(42,7,109)


def run():
    setup()
    torch.set_num_threads(4)
    pieces=[]
    rerun=[]
    for seed in SEEDS:
        folder=HERE/"resolution_fit" if seed==42 else HERE/"resolution_repeat"/str(seed)
        info=trusted(folder,"physical_leads.csv.gz")
        assert info["seed"]==seed
        y=pd.read_csv(folder/"physical_leads.csv.gz",low_memory=False)
        assert y.seed.eq(seed).all()
        pieces.append(y)
        for j in (0,1,2):
            inp,_=load_fold(j)
            f,t,a=inp["held"]
            packet=dict(observed=f["x"],native=f["b"],history=f["h"],hidden=f["hidden"],
                        rate=torch.tensor([r["rate"] for r in f["rows"]]))
            q=SCHEMES["resolution"][2](prepare(packet,HALF/str(j)/"auxiliary"/"outer"))
            meta=pd.DataFrame(f["rows"])[["file","boundary","rate","origin"]]
            index=meta.loc[meta.index.repeat(20)].reset_index(drop=True).assign(lead=list(range(1,21))*len(t))
            for arm in RESOLUTION:
                point=read(folder/str(j)/arm/"step384.pt",q,"resolution",arm)
                mse=(point-t).square().mean((1,3,4)).numpy().flatten()
                rerun.append(index.assign(arm=arm,fold=j,seed=seed,mse=mse))
    data=pd.concat(pieces,ignore_index=True).query('role=="held"')
    verify=data.query('checkpoint==384 and arm in @RESOLUTION')
    issues=pd.concat(rerun,ignore_index=True)
    keys=["file","boundary","rate","origin","lead","fold","seed","arm"]
    check=verify.merge(issues,on=keys,validate="one_to_one")
    assert len(check)==len(issues)==len(verify)==3*5*64*20
    error=(check.mse_x-check.mse_y).abs()
    assert float(error.max())<2e-9
    RESULT.mkdir(exist_ok=True)
    data.to_csv(RESULT/"physical_leads.csv.gz",index=False,compression=GZIP)
    q=data.assign(first=data.mse.where(data.lead.eq(1)),early5=data.mse.where(data.lead.le(5)),
                  late5=data.mse.where(data.lead.ge(16)))
    columns=["mse","first","early5","late5","dynamic","mean_field","lag1","lag4"]
    outcomes=[]
    for step,part in q.groupby("checkpoint"):
        for seed,role in [(0,part),*part.groupby("seed")]:
            for rate,scope in [("both",role),*role.groupby("rate")]:
                f=files(scope,["arm"],columns)
                for item in columns:
                    v=f[item].unstack("arm")
                    for a in RESOLUTION:
                        for b in ["published_hidden","near_archived_raw","ordinary_ridge",*RESOLUTION]:
                            if a!=b:
                                outcomes.append(dict(seed=seed,rate=rate,step=step,metric=item,arm=a,reference=b,
                                                     **boot(v[[a,b]],gain)))
    raw=pd.DataFrame(outcomes)
    raw.to_csv(RESULT/"paired.csv",index=False)
    save(RESULT,code=filestamp(__file__),new_native_denoises=0,new_confirmation_opened=0,
         independently_replayed=len(check),max_replay_mse=float(error.max()),seeds=SEEDS,
         repeat_label_provenance=filestamp(HERE/"resolution_repeat"/"seed_label_migration.json"))
    print(raw.query('seed==0 and rate=="both" and step==384 and arm=="detail_signed" and reference in ["published_hidden","same_coarse","detail_no_signed","detail_no_native","detail_permuted"]')
          [["metric","reference","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    run()
