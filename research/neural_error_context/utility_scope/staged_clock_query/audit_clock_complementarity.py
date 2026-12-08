"""Measure frozen-history and Native disagreement and strictly offline blend headroom."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from assembled_packets import load_common
from episode_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from history_basis import XOnlyCenter
from kinematics_data import digest

from fit_coverage import DIRECT, OUT as WIDE, load_head
from fit_training_clock import ORDER, OUT as CLOCK, cylinder_book
from fit_wide_history import FIRST, FIRST_NATIVE_TEST
from infer_clock import history_packet
from score_replication import SEEDS

HERE=Path(__file__).resolve().parent
OUT=HERE/"clock_complementarity"


def terms(y,h,n):
    axes=(1,2,3,4)
    r=y-h
    d=n-h
    hh=r.square().mean(axes)
    nn=(y-n).square().mean(axes)
    cross=(r*d).mean(axes)
    energy=d.square().mean(axes)
    torch.testing.assert_close(nn,hh-2*cross+energy,atol=2e-9,rtol=2e-5)
    return torch.stack((hh,nn,cross,energy),dim=1).double().numpy()


def wrap(table):
    table=table.copy()
    table["equal_mse"]=table.history_mse-table.cross+table.action_energy*.25
    table["oracle_native_weight"]=(table.cross/table.action_energy.clip(lower=1e-20)).clip(0,1)
    alpha=table.oracle_native_weight
    table["oracle_mse"]=table.history_mse-2*alpha*table.cross+alpha**2*table.action_energy
    table["native_improves"]=table.native_mse.lt(table.history_mse)
    assert (table.oracle_mse<=table[["history_mse","native_mse"]].min(axis=1)+2e-9).all()
    return table


@torch.inference_mode()
def run():
    setup()
    OUT.mkdir(exist_ok=True)
    _,_,_,_,_,opened,identity=load_common(WIDE)
    h,aux=XOnlyCenter(),Support()
    assert h.issue.native is None
    opened_cyl=cylinder_book(opened)
    rows,common,receipts=[],[],{}
    for r,b,p in opened:
        history=history_packet(p.features.x.cpu(),r,h,aux).anchor.cpu()
        y=b["y"]
        primary=["domain","panel","file","rate","origin","input_sha256"]
        for seed in SEEDS:
            root=CLOCK/str(seed)/ORDER[2]
            net=load_head(p,root,480)
            receipts[str(seed)]=digest(root/"receipt.json")
            ids=torch.arange(len(r),device=p.anchor.device)
            current=torch.cat([net(p,ix,DIRECT)[0].cpu() for ix in ids.split(12)])
            block=pd.DataFrame(terms(y,history,current),columns=["history_mse","native_mse","cross","action_energy"])
            rows.append(pd.concat((r[primary].reset_index(drop=True),block),axis=1).assign(seed=seed))
            if r.domain.eq("numerical_cylinder").all():
                _,_,_,keys,fine,coarse=opened_cyl
                for rate,index,times in ((1,fine,slice(1,20,2)),(2,coarse,slice(0,10))):
                    values=terms(y[index][:,:,times],history[index][:,:,times],current[index][:,:,times])
                    clock=pd.DataFrame(values,columns=block.columns)
                    common.append(pd.concat((keys,clock),axis=1).assign(seed=seed,rate=rate))
    primary=wrap(pd.concat(rows,ignore_index=True))
    primary.to_csv(OUT/"windows.csv.gz",index=False,compression=GZIP)
    by=wrap(pd.concat(common,ignore_index=True))
    paired=by.pivot(index=["file","raw_boundary","seed"],columns="rate",values="oracle_native_weight")
    same=wrap(by.groupby(["file","raw_boundary","seed"])[["history_mse","native_mse","cross","action_energy"]].mean().reset_index())
    join=by.merge(same[["file","raw_boundary","seed","oracle_native_weight"]].rename(
                  columns={"oracle_native_weight":"paired_oracle_native_weight"}),on=["file","raw_boundary","seed"],
                  validate="many_to_one")
    blend=join.paired_oracle_native_weight
    join["paired_oracle_mse"]=join.history_mse-2*blend*join.cross+blend**2*join.action_energy
    join.to_csv(OUT/"common_leads_windows.csv.gz",index=False,compression=GZIP)
    paired.assign(delta_coarse_minus_fine=paired[2]-paired[1]).to_csv(OUT/"paired_preferences.csv")
    summarize(primary,["domain","rate"],"absolute.csv")
    summarize(join,["rate"],"common_absolute.csv")
    save(OUT,code=digest(Path(__file__)),protocol=digest(HERE/"COMPLEMENTARITY_PROTOCOL.md"),
         inputs=identity,history_first=digest(FIRST_NATIVE_TEST/"42"/"history_only"/"receipt.json"),
         history_scalar=digest(FIRST/"receipt.json"),native_clock_fits=receipts,
         seed_count=len(SEEDS),new_native_denoises=0,new_confirmation_opened=0,
         oracle_offline_only=True)


def summarize(d,keys,name):
    measured=["history_mse","native_mse","equal_mse","oracle_mse",
              "oracle_native_weight","native_improves"]
    if "paired_oracle_mse" in d:
        measured.append("paired_oracle_mse")
    table=d.groupby([*keys,"file","seed"])[measured].mean().groupby(level=[*keys,"file"]).mean()
    table=table.groupby(level=keys).mean().reset_index()
    table["gain_equal_vs_history_pct"]=100*(1-table.equal_mse/table.history_mse)
    table["gain_oracle_vs_best_endpoint_pct"]=100*(1-table.oracle_mse/table[["history_mse","native_mse"]].min(axis=1))
    table.to_csv(OUT/name,index=False)
    print(table.round(6).to_string(index=False))


if __name__=="__main__":
    run()
