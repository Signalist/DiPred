"""Replay the seed-42 selectors against other source-trained endpoint seeds."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from build_relative_source import HERE, SEED, predict_pair
from context_data import SEEDS
from fit_dynamic import setup
from fit_members import HERE as MEMBER_ROOT
from fit_phase import GZIP, save, trusted
from fit_relative_probe import ARMS, OUT as PROBE
from fit_shear_transfer import OUT as SHEAR, banks
from kinematics_data import digest
from score_phase import pairs

OUT = HERE/"endpoint_replay"


def read_model(arm):
    trusted(PROBE,arm+".pt")
    x = torch.load(PROBE/(arm+".pt"),map_location="cpu",weights_only=True)
    dims = x["input_features"]
    net = nn.Sequential(nn.Linear(len(dims),16),nn.SiLU(),nn.Linear(16,1),nn.Sigmoid())
    net.load_state_dict(x["weights"])
    return net.eval(),dims,x["center"],x["scale"]


@torch.inference_mode()
def replay(held,anchor,weights,constant,models):
    tables = []
    keys = ["domain","panel","file","input_sha256","lead"]
    for seed in SEEDS:
        cases = []
        for rows,bank in held:
            z = predict_pair(rows,bank,anchor,weights,SHEAR/str(seed))
            x = bank["x"].square().mean((1,2,3,4)).sqrt().clamp_min(1e-7)
            e = (bank["error"].square().mean((1,3,4)).sqrt()/x[:,None]).log1p().numpy()
            amps = rows[["input_sha256"]].assign(**{f"amplitude_{j}":e[:,j] for j in range(4)})
            cases.append(z.merge(amps,on="input_sha256",validate="many_to_one"))
        leads = pd.concat(cases,ignore_index=True)
        core = leads.sort_values("lead").drop_duplicates("input_sha256").set_index("input_sha256")
        n = len(core)
        selections = dict(native=np.ones(n),history=np.zeros(n),half_mix=np.full(n,.5),source_constant=np.full(n,constant))
        for name,(net,dims,center,scale) in models.items():
            x = torch.as_tensor(core[dims].to_numpy(dtype=np.float32))
            selections[name] = net(((x-center)/scale).tanh()).squeeze(1).numpy()
        for name,v in selections.items():
            w = pd.Series(v,index=core.index).loc[leads.input_sha256].to_numpy()
            mse = leads.basis_error-2*w*leads.alignment+w*w*leads.energy
            mean = leads.mean_basis_error-2*w*leads.mean_alignment+w*w*leads.mean_energy
            tables.append(leads[keys].assign(seed=seed,arm=name,weight=w,mse=mse,mean_field=mean,dynamic=mse-mean))
        reference = MEMBER_ROOT/f"fits_{seed}"
        trusted(reference,"references.csv.gz")
        exact = pd.read_csv(reference/"references.csv.gz",low_memory=False).query('arm in ["prior_odd","strict_history"]')
        assert set(exact.input_sha256)==set(leads.input_sha256)
        tables.append(exact[[*keys,"arm","mse","mean_field","dynamic"]].assign(seed=seed))
    return pd.concat(tables,ignore_index=True)


def compare(raw):
    fields = ["mse","mean_field","dynamic","first","early5","late5"]
    dims = ["domain","panel","seed"]
    a = pd.concat((raw.assign(seed=raw.seed.astype(str)),raw.assign(seed="mean_seed")),ignore_index=True)
    keys = [*dims,"arm","file"]
    q = a.groupby(keys)[fields[:3]].mean()
    for name,f in (("first",a.lead.eq(1)),("early5",a.lead.le(5)),("late5",a.lead.ge(16))):
        q[name] = a[f].groupby(keys).mse.mean()
    rng = np.random.default_rng(221074)
    results = []
    for tag,w in q.groupby(level=dims):
        frame = w.droplevel(dims)
        for arm in ARMS:
            for ref in w.index.get_level_values("arm").unique():
                if ref==arm:
                    continue
                for metric in fields:
                    res = pairs(frame.xs(arm,level="arm"),frame.xs(ref,level="arm"),metric,rng)
                    if res:
                        results.append(dict(zip(dims,tag),arm=arm,reference=ref,metric=metric,**res))
    q.reset_index().to_csv(OUT/"files.csv.gz",index=False,compression=GZIP)
    results = pd.DataFrame(results)
    results.to_csv(OUT/"paired.csv",index=False)
    print(results.query('seed=="mean_seed" and arm=="signed" and metric=="mse" and domain!="source"')[
        ["domain","panel","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


def run():
    model = {arm:read_model(arm) for arm in ARMS}
    receipt = trusted(PROBE,"signed.pt")
    _,_,_,held,anchor,weights,identity = banks()
    OUT.mkdir(exist_ok=True)
    outputs = replay(held,anchor,weights,receipt["source_constant"],model)
    outputs.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    compare(outputs)
    save(OUT,code=digest(Path(__file__)),data=identity,selector=digest(PROBE/"receipt.json"),selector_seed=SEED,
         endpoint_seeds=SEEDS,endpoint_fit={seed:digest(SHEAR/str(seed)/"receipt.json") for seed in SEEDS},
         independent_selector_retraining=False,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    setup()
    run()
