"""Complete the matched Native-timing by signed-support factorial experiment."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from context_data import MOTION, SEEDS, SIGNED
from cross_members import METRICS
from fit_dynamic import setup
from fit_members import HERE, STAGES, source_bank
from fit_phase import GZIP, output_rows, points, save, training, trusted
from fit_regime_coverage import load_source_model
from kinematics_data import digest
from phase_audit_members import OUT as TIMING
from phase_corrector import predict
from score_members import KEY
from strict_motion import motion_only

OUT = HERE/"timing_factorial"
MOTION_SHIFT = "motion_shift"
ARMS = (SIGNED,"shifted_phase",MOTION,MOTION_SHIFT)
UNIT = [*KEY,"seed","checkpoint"]


def shifted_motion(fields,rows,anchor):
    p = motion_only(fields,rows,anchor)
    p.phase[MOTION] = p.phase[MOTION].roll(7,dims=2)
    torch.testing.assert_close(p.phase[MOTION],p.phase["shifted_phase"],rtol=0,atol=0)
    return p


def fit(seed,src,fields,held,fixed,identity):
    source = HERE/f"fits_{seed}"
    timing = TIMING/str(seed)
    for folder,name in ((source,"draws.csv.gz"),(source,"physical_leads.csv.gz"),(timing,"physical_leads.csv.gz"),
                        (source,"references.csv.gz")):
        trusted(folder,name)
    draws = pd.read_csv(source/"draws.csv.gz").query('design=="expanded_full"').source_index.to_numpy().reshape(-1,8)
    parent = OUT/str(seed)
    parent.mkdir(exist_ok=True)
    spec = parent/"definition.json"
    write(spec,dict(code=digest(Path(__file__)),protocol=digest(HERE/"INTERACTION_PROTOCOL.md"),seed=seed,data=identity,
                    fit=digest(source/"receipt.json"),timing=digest(timing/"receipt.json")))
    folder = parent/"trained"
    anchor = fixed["anchor"]
    train = shifted_motion(fields,src,anchor)
    eval_packs = [(rows,bank,shifted_motion(bank,rows,anchor)) for rows,bank in held]
    y = fields["y"].cuda()
    weight = y.new_tensor([fixed["fixed_risk"][k] for k in src.domain])
    training(folder,train,y,weight,draws,MOTION,seed,digest(spec),STAGES)
    raw = []
    for stage in STAGES:
        model = load_source_model(folder,train.shared.shape[1],stage)
        for rows,bank,p in eval_packs:
            output_rows(raw,rows,MOTION_SHIFT,stage,seed,predict(model,p,MOTION).cpu(),bank["y"],bank[anchor])
    now = pd.DataFrame(raw)
    now.to_csv(parent/"physical_leads.csv.gz",index=False,compression=GZIP)
    old = pd.read_csv(source/"physical_leads.csv.gz",low_memory=False).query('side=="expanded_full" and arm in (@SIGNED,@MOTION)')
    signed = pd.read_csv(timing/"physical_leads.csv.gz",low_memory=False)
    base = pd.read_csv(source/"references.csv.gz",low_memory=False).query('arm=="frozen_point"')
    data = pd.concat((points(now),points(old),points(signed),*(points(base.assign(checkpoint=s)) for s in STAGES)))
    data.to_csv(parent/"windows.csv.gz",index=False,compression=GZIP)
    save(parent,definition=digest(spec),fit=digest(folder/"receipt.json"),new_native_denoises=0,new_confirmation_opened=0)
    print(seed,MOTION_SHIFT,flush=True)
    return data


def score(data):
    q = data.set_index([*UNIT,"arm"])[list(METRICS)].unstack("arm")
    assert not q.isna().any().any()
    table = q.index.to_frame(index=False)
    for m in METRICS:
        table[f"{m}_signed"] = (q[m,ARMS[1]]-q[m,ARMS[0]]).to_numpy()
        table[f"{m}_motion"] = (q[m,ARMS[3]]-q[m,ARMS[2]]).to_numpy()
        table[f"{m}_ref"] = q[m,"frozen_point"].to_numpy()
    table.to_csv(OUT/"windows.csv.gz",index=False,compression=GZIP)
    rng = np.random.default_rng(115820)
    dims = ["domain","panel","checkpoint"]
    rows = []
    for keys,d in table.groupby(dims):
        f = d.groupby("file").mean(numeric_only=True)
        pick = rng.integers(0,len(f),size=(3500,len(f)))
        for m in METRICS:
            obs,move,ref = (f[f"{m}_{h}"].to_numpy() for h in ("signed","motion","ref"))
            for mode,s in (("signed",obs),("motion",move),("interaction",obs-move)):
                effect = 100*s.mean()/ref.mean()
                lo,hi = np.quantile(100*s[pick].mean(1)/ref[pick].mean(1),[.025,.975])
                rows.append(dict(zip(dims,keys),metric=m,contrast=mode,effect_pp=effect,group_lo=lo,group_hi=hi,files=len(f)))
    pd.DataFrame(rows).to_csv(OUT/"paired.csv",index=False)


if __name__=="__main__":
    setup()
    OUT.mkdir(exist_ok=True)
    _,src,fields,held,fixed,identity = source_bank()
    score(pd.concat([fit(s,src,fields,held,fixed,identity) for s in SEEDS]))
    save(OUT,seeds=SEEDS,fit={seed:digest(OUT/str(seed)/"receipt.json") for seed in SEEDS},
         updates=len(SEEDS)*STAGES[-1],new_native_denoises=0,new_confirmation_opened=0)
