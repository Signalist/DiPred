"""Repeat the equal-energy motion comparison without a signed-error fallback."""

from phase_regime_data import ROOT, load, match, pool

import numpy as np
import pandas as pd
import torch

from audit_coverage import OUT as COVERAGE, write
from fit_phase import GZIP, OUT as POINT, STEPS, output_rows, package, points, save, training, trusted
from history_basis import native_defaults
from kinematics_data import device, digest
from phase_corrector import PhaseHead, predict
from score_phase import KEY, add_groups, pairs

OUT = ROOT/"strict_motion"
SEEDS = (42,7,109)
MOTION = "matched_motion"


@torch.no_grad()
def motion_only(d,rows,anchor):
    ref = package(d,rows,anchor)
    obs,error = (pool(d[k].cuda()) for k in ("x","error"))
    movement = obs[:,:,-5:].diff(dim=2)
    last = obs[:,:,-1:]
    default = torch.zeros_like(last)
    default[:,0] = 1
    heading = torch.where(last.norm(dim=1,keepdim=True)>1e-10,last,default)
    clean = torch.where(movement.norm(dim=1,keepdim=True)>1e-10,movement,heading)
    replacement = match(clean,error,(1,))
    assert clean.norm(dim=1).min()>1e-10
    ref.support[MOTION] = (replacement/ref.scale).asinh()
    return ref


def compare(data,known):
    index = [*KEY,"stratum","phase","arm","checkpoint"]
    cols = ["mse","dynamic","mean_field","lag1","lag4","first"]
    assert data.groupby(index).seed.nunique().eq(len(SEEDS)).all()
    mixed = data.groupby(index)[cols].mean().reset_index().assign(seed="mean_seed")
    raw = add_groups(pd.concat((data.assign(seed=data.seed.astype(str)),mixed),ignore_index=True),known)
    rng = np.random.default_rng(6397)
    output = []
    groups = ["domain","panel","rate","checkpoint","seed"]
    variants = (("all",raw),("reversal_native_wins",raw[raw.reverses & raw.native_wins]),
                ("reversal_history_wins",raw[raw.reverses & ~raw.native_wins]))
    for scope,x in variants:
        for tag,chunk in x.groupby(groups):
            result = {arm:v.groupby("file")[cols].mean() for arm,v in chunk.groupby("arm")}
            if "aligned" not in result:
                continue
            for ref in ("strict_motion","matched_motion"):
                for metric in cols:
                    q = pairs(result["aligned"],result[ref],metric,rng)
                    if q:
                        output.append(dict(zip(groups,tag),scope=scope,arm="aligned",reference=ref,metric=metric,**q))
    return pd.DataFrame(output)


def run():
    OUT.mkdir(exist_ok=True)
    fixed = trusted(COVERAGE,"case_risks.csv.gz")
    archive = pd.read_csv(COVERAGE/"case_risks.csv.gz")
    rows,d,_,identity = load()
    assert rows.input_sha256.tolist()==archive.input_sha256.tolist()
    src,dev = (np.flatnonzero(rows.phase.eq(k)) for k in ("fit","development"))
    fit,held = (rows.iloc[ix].reset_index(drop=True) for ix in (src,dev))
    train,scored = ({k:v[ix] for k,v in d.items()} for ix in (src,dev))
    a,b = (motion_only(fields,r,fixed["anchor"]) for fields,r in ((train,fit),(scored,held)))
    y = train["y"].cuda()
    weights = y.new_tensor([fixed["fixed_risk"][k] for k in fit.domain])
    table,receipts = [],{}
    for seed in SEEDS:
        root = OUT/str(seed)
        root.mkdir(exist_ok=True)
        prior = POINT/str(seed)
        spec = root/"definition.json"
        names = ("STRICT_MOTION.md","strict_motion.py","phase_regime_data.py","phase_corrector.py")
        write(spec,dict(code={name:digest(ROOT/name) for name in names},data=identity,seed=seed,
                        earlier=digest(prior/"receipt.json"),coverage=digest(COVERAGE/"receipt.json")))
        schedule = pd.read_csv(prior/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
        folder = root/"trained"
        training(folder,a,y,weights,schedule,MOTION,seed,digest(spec),STEPS)
        controls = []
        for step in STEPS:
            checkpoint = folder/f"step{step}.pt"
            trusted(folder,checkpoint.name)
            net = PhaseHead(a.shared.shape[1]).cuda().eval()
            net.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
            value = predict(net,b,MOTION).cpu()
            output_rows(controls,held,"strict_motion",step,seed,value,scored["y"],b.anchor.cpu())
        p = pd.DataFrame(controls)
        p.to_csv(root/"physical_leads.csv.gz",index=False,compression=GZIP)
        previous = pd.read_csv(prior/"windows.csv.gz").query('arm in ("aligned","matched_motion")')
        table.extend((points(p),previous))
        save(root,definition=digest(spec),fit=digest(folder/"receipt.json"),new_native_denoises=0)
        receipts[seed] = digest(root/"receipt.json")
        print(seed,"strict observed-motion control finished",flush=True)
    result = compare(pd.concat(table,ignore_index=True),archive[archive.phase.eq("development")])
    result.to_csv(OUT/"paired.csv",index=False)
    save(OUT,fits=receipts,new_native_denoises=0,new_confirmation_opened=0)
    print(result.query('scope=="all" and checkpoint==480 and metric=="mse" and seed=="mean_seed"')[
        ["domain","panel","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    device()
    native_defaults()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
