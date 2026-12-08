"""Inspect which physical edges benefit from ordered Native on registered originals."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_exact_originals import draws, interval
from causal_transport import OUT as ORDERED
from fit_block_state import SEEDS
from fit_phase import GZIP, save, trusted
from kinematics_data import digest
from score_phase import pairs

from fit_phase_order import HERE, OUT as PHASE
from fit_snapshot_order import OUT as SNAPSHOTS

OUT = HERE/"phase_edges"
DIRECT = "causal_direct"


def run(seeds,folder):
    folder.mkdir(exist_ok=True)
    raw=[]
    inputs={}
    for seed in seeds:
        for root,name in ((ORDERED,"causal_direct_edges.csv.gz"),(PHASE,"edges.csv.gz"),(SNAPSHOTS,"edges.csv.gz")):
            where=root/str(seed)
            trusted(where,name)
            z=pd.read_csv(where/name,low_memory=False).query('checkpoint==480')
            raw.append(z)
            inputs[f"{root.name}/{seed}/{name}"] = digest(where/"receipt.json")
    t=pd.concat(raw,ignore_index=True)
    assert t.groupby(["arm","seed","input_sha256"]).lead.nunique().eq(19).all()
    common = ["domain","panel","file","input_sha256","lead","seed"]
    spread=t.groupby(common).incumbent.agg(["min","max"])
    np.testing.assert_allclose(spread["min"],spread["max"],atol=1e-9,rtol=2e-6)
    anchor=t[t.arm.eq(DIRECT)].assign(arm="frozen_first_and_scalar",point=lambda z:z.incumbent)
    t=pd.concat((t,anchor),ignore_index=True)
    dims=["domain","panel","file","arm"]
    trajectory=t.groupby([*dims,"lead"]).point.mean()
    trajectory.rename("mse").reset_index().to_csv(folder/"physical_edges.csv.gz",index=False,compression=GZIP)

    t["band"]=pd.cut(t.lead,bins=[1,3,5,15,20],labels=["to_2_or_3","to_4_or_5","to_6_through_15","to_16_through_20"])
    x=t.groupby([*dims,"band"],observed=True).point.mean()
    u=pd.concat((x.rename("mse").reset_index(), t.groupby(dims).point.mean().rename("mse").reset_index().assign(band="all")),
                ignore_index=True)
    u.to_csv(folder/"edge_ranges_by_file.csv",index=False)
    exact,rng,reports={},np.random.default_rng(881),[]
    for (d,p,c),z in u.groupby(["domain","panel","band"],observed=True):
        pivot=z.set_index(["arm","file"])
        base=pivot.xs(DIRECT,level="arm")
        for v in pivot.index.get_level_values("arm").unique():
            if v==DIRECT:
                continue
            alt=pivot.xs(v,level="arm")
            assert base.index.equals(alt.index)
            q=pairs(base,alt,"mse",rng)
            if q and d!="source":
                n=len(base)
                if n not in exact:
                    exact[n]=draws(n)
                lo,hi=interval(base.mse.to_numpy(),alt.mse.to_numpy(),*exact[n])
                q.update(group_lo=lo,group_hi=hi)
            if q:
                reports.append(dict(domain=d,panel=p,band=c,arm=DIRECT,reference=v,**q))
    pd.DataFrame(reports).to_csv(folder/"paired.csv",index=False)
    thermal=u[u.domain.eq("rayleigh_benard")].assign(
        rayleigh=lambda z:z.file.str.extract(r'Rayleigh_(.+?)_Prandtl',expand=False))
    assert thermal.rayleigh.notna().all()
    group=["panel","rayleigh","band","arm"]
    thermal.groupby(group,observed=True).mse.agg(["mean","size"]).reset_index().to_csv(folder/"thermal_settings.csv",index=False)
    save(folder,code=digest(Path(__file__)),source=inputs,seeds=seeds,updates=0,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=list(SEEDS))
    p.add_argument("--output",type=Path,default=OUT)
    opt=p.parse_args()
    run(opt.seeds,opt.output)
