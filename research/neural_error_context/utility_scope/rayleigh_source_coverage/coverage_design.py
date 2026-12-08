"""Build paired training schedules using only registered source observations."""

from context_data import CASE, load_groups

import argparse
from hashlib import sha256
from itertools import combinations
import os
from pathlib import Path
import re

import h5py
import numpy as np
import pandas as pd
import torch

from fit_dynamic import setup
from fit_phase import GZIP, save
from kinematics_data import digest

HERE = Path(__file__).resolve().parent
OUT = HERE/"registered"
ARCH = Path(os.environ.get("DIPRED_WELL_RBC",
    "/cpfs01/projects-HDD/cfff-3469a2cbe57f_HDD/public/PDE-all-benchmark/TheWell/rayleigh_benard"))
PHYSICAL = (("pair_low",1e6,1e8,.1),("pair_mid",1e7,1e8,.2),("pair_high",1e9,1e10,5.))


def regime(rows):
    value = rows.file.str.extract(r"Rayleigh_([^_]+)_Prandtl_([^.]+)\.hdf5")
    return rows.assign(rayleigh=pd.to_numeric(value[0],errors="coerce"),
                       prandtl=pd.to_numeric(value[1],errors="coerce"))


def clocks(rows):
    values = {}
    for (role,file),group in rows.groupby(["role","file"]):
        split = "train" if role in ("train","fit") else "valid"
        p = ARCH/"data"/split/file
        with h5py.File(p,"r") as f:
            time = np.asarray(f["dimensions/time"])
            x = np.asarray(f["dimensions/x"])
            y = np.asarray(f["dimensions/y"])
            assert int(f.attrs["Rayleigh"])==int(group.rayleigh.iloc[0])
            assert np.isclose(f.attrs["Prandtl"],group.prandtl.iloc[0])
            assert np.allclose([x[0],x[-1],y[0],y[-1]],[0,4,0,1])
            for k,q in group.iterrows():
                tick = time if time.ndim==1 else time[int(q.member)]
                a = int(q.origin)
                assert a+39<len(tick)
                clock = tick[a:a+40]
                assert np.min(np.diff(clock))>0
                values[k] = (float(clock[19]-clock[0]),float(clock[-1]-clock[19]),
                             sha256(clock.tobytes()).hexdigest())
    return pd.DataFrame.from_dict(values,orient="index",columns=("observation_span","physical_horizon","clock_sha"))


def match_clock(a,b):
    assert a.origin.nunique()==b.origin.nunique()
    chosen = []
    for onset,g in a.groupby("origin"):
        q = b[b.origin.eq(onset)]
        n = len(g)
        assert n==len(q)>1
        # The clock for each file is shared by its members. Preserve their ranks.
        x,y = g.sort_values(["physical_horizon","member"]),q.sort_values(["physical_horizon","member"])
        for ((i,u),(j,v)) in zip(x.iterrows(),y.iterrows()):
            chosen.append((i,j,int(onset),u.physical_horizon,v.physical_horizon))
    z = pd.DataFrame(chosen,columns=("case_a","case_b","origin","horizon_a","horizon_b"))
    assert z.case_a.is_unique and z.case_b.is_unique
    assert abs(z.horizon_a-z.horizon_b).max()<.15
    return z


def activity_pairs(rows,x):
    v = x[rows.index.to_numpy()].diff(dim=2).square().mean((1,3,4)).numpy()
    early = v[:,:5].mean(1).clip(min=1e-14)
    late = v[:,-5:].mean(1).clip(min=1e-14)
    q = rows.assign(late_log=np.log(late),activity=np.abs(np.log(late/early)))
    chosen = []
    for (_,onset),g in q.groupby(["file","origin"]):
        options = []
        for u,v in combinations(g.itertuples(),2):
            a,b = (u,v) if u.activity>=v.activity else (v,u)
            contrast = a.activity-b.activity
            unmatched = abs(a.late_log-b.late_log)
            options.append((contrast/(1+unmatched),a,b))
        _,a,b = max(options,key=lambda item:(item[0],-item[1].Index))
        chosen.append(dict(file=a.file,origin=onset,case_a=a.Index,case_b=b.Index,horizon_a=a.physical_horizon,
                           horizon_b=b.physical_horizon,activity_a=a.activity,activity_b=b.activity,
                           log_late_gap=abs(a.late_log-b.late_log)))
    return pd.DataFrame(chosen)


def registry(source,values,dev,out):
    thermal = source[source.domain.eq("rayleigh_benard") & source.panel.eq("canonical")]
    dev_r = dev[dev.domain.eq("rayleigh_benard")].reset_index(drop=True)
    thermal = regime(thermal).join(clocks(regime(thermal)))
    devr = regime(dev_r).join(clocks(regime(dev_r)))
    thermal.to_csv(out/"source_clock.csv",index=True,index_label="source_index")
    devr.to_csv(out/"held_clock.csv",index=False)
    pair_files = []
    for tag,ra,rb,pr in PHYSICAL:
        a = thermal[thermal.rayleigh.eq(ra) & np.isclose(thermal.prandtl,pr)]
        b = thermal[thermal.rayleigh.eq(rb) & np.isclose(thermal.prandtl,pr)]
        assert a.file.nunique()==b.file.nunique()==1
        core = thermal[~thermal.rayleigh.isin((ra,rb))]
        assert core.file.nunique()==6
        match_clock(a,b).to_csv(out/f"{tag}.csv",index=False)
        pair_files.append(dict(pair=tag,rayleigh_a=ra,rayleigh_b=rb,prandtl=pr,file_a=a.file.iloc[0],
                               file_b=b.file.iloc[0],core_files=core.file.nunique(),swap_windows=len(a)))
    activity = activity_pairs(thermal,values["x"])
    assert activity.groupby("file").size().eq(4).all()
    activity.to_csv(out/"within_file_activity.csv",index=False)
    pd.DataFrame(pair_files).to_csv(out/"pairs.csv",index=False)


def run():
    (src,bank),[dev],fixed,data = load_groups(with_shear=False)
    OUT.mkdir(exist_ok=True)
    registry(src,bank,dev[0],OUT)
    save(OUT,definition=digest(HERE/"PROTOCOL.md"),code=digest(HERE/"coverage_design.py"),data=data,
         no_target_conditioning=True,velocity_read_in_clock_lookup=False,new_native_denoises=0,
         new_confirmation_opened=0)


if __name__=="__main__":
    setup()
    run()
