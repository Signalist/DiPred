"""Compare the Native-aware and strictly history-based staged forecasts."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from analyze_alignment import render
from audit_exact_originals import draws, interval
from fit_block_state import SEEDS
from fit_phase import GZIP, points, save, trusted
from kinematics_data import digest
from score_phase import pairs

from fit_history_route import HERE, LABEL, OUT as FIT

OUT = HERE / "history_score"
PRIOR = HERE.parent/"continuous_projected_state"/"transport_score"
METRICS = ("mse","first","early5","late5","dynamic","lag1","lag4","mean_field","fluctuation","fluct_corr")
MAIN = (LABEL,"causal_direct","causal_recurrent")
REFERENCES = ("native","simple_refit","strong_direct","strict_history","empirical","fforma6",
              "history_endpoint","signed_selector","early_axis_scalar","history_staged_scalar")
DISPLAY = dict(native="Native DiPred", simple_refit="SimpleRes", strict_history="Strict history",
               signed_selector="Frozen learned selector", history_staged="History-only staged",
               causal_direct="Native-aware staged / direct", causal_recurrent="Native-aware staged / recurrent")


def summarize():
    OUT.mkdir(exist_ok=True)
    trusted(PRIOR,"files.csv.gz")
    trusted(PRIOR,"curves.csv")
    base_files = pd.read_csv(PRIOR/"files.csv.gz",dtype={"seed":str}).query('seed!="mean_seed"')
    base_files = base_files[base_files.arm.isin((*MAIN,*REFERENCES))]
    base_curves = pd.read_csv(PRIOR/"curves.csv").query('arm in @DISPLAY')
    raw = []
    fits = {}
    for seed in SEEDS:
        f = FIT/str(seed)
        trusted(f,"physical_leads.csv.gz")
        raw.append(pd.read_csv(f/"physical_leads.csv.gz",low_memory=False))
        fits[seed] = digest(f/"receipt.json")
    raw = pd.concat(raw,ignore_index=True)
    assert raw.groupby(["input_sha256","arm","checkpoint","seed"]).lead.nunique().eq(20).all()

    keys = ["domain","panel","checkpoint","seed","arm","file"]
    a=points(raw).assign(seed=lambda b:b.seed.astype(str)).groupby(keys)[list(METRICS)].mean().reset_index()
    z = pd.concat([base_files,a],ignore_index=True)
    assert not z.duplicated(keys).any()
    z = pd.concat((z,z.assign(seed="mean_seed").groupby(keys)[list(METRICS)].mean().reset_index()),ignore_index=True)
    z.to_csv(OUT/"files.csv.gz",index=False,compression=GZIP)
    z.groupby(keys[:5])[list(METRICS)].mean().reset_index().to_csv(OUT/"absolute.csv",index=False)

    quality, generator, exact_draws = [], np.random.default_rng(160103), {}
    for (domain,panel,checkpoint,seed), p in z.groupby(keys[:4]):
        tab = p.set_index(["arm","file"])
        for candidate in MAIN:
            for ref in (*MAIN,*REFERENCES):
                if ref==candidate:
                    continue
                a,b = (tab.xs(v,level="arm") for v in (candidate,ref))
                assert a.index.equals(b.index) and not a.index.duplicated().any()
                for metric in METRICS[:-1]:
                    v = pairs(a,b,metric,generator)
                    if not v:
                        continue
                    if metric=="mse" and domain!="source" and seed=="mean_seed" and checkpoint==480:
                        n=len(a)
                        if n not in exact_draws:
                            exact_draws[n]=draws(n)
                        lo,hi=interval(a[metric].to_numpy(),b[metric].to_numpy(),*exact_draws[n])
                        v.update(group_lo=lo,group_hi=hi)
                    quality.append(dict(domain=domain,panel=panel,checkpoint=checkpoint,seed=seed,
                                        arm=candidate,reference=ref,metric=metric,**v))
    comparison = pd.DataFrame(quality)
    comparison.to_csv(OUT/"paired.csv",index=False)

    lead = ["domain","panel","arm","lead"]
    trajectory = raw.query('checkpoint==480 and arm==@LABEL')
    added = trajectory.groupby([*lead,"file"]).mse.mean().groupby(level=lead).mean().rename("mse").reset_index()
    curves = pd.concat((base_curves,added),ignore_index=True)
    assert not curves.duplicated(lead).any()
    curves.to_csv(OUT/"curves.csv",index=False)
    for (domain,panel), p in curves.groupby(lead[:2]):
        if domain=="source":
            continue
        table=p.pivot(index="lead",columns="arm",values="mse")
        assert table.index.to_list()==list(range(1,21)) and table.notna().all().all()
        render(table,{a:n for a,n in DISPLAY.items() if a in table},OUT/f"{domain}_{panel}")
    for item in OUT.glob("*.png"):
        assert Image.open(item).size==(1500,600)
    save(OUT,code=digest(Path(__file__)),upstream=digest(PRIOR/"receipt.json"),trained=fits,
         exact_original_interval_for_480_complete_mse=True,updates=0,new_native_denoises=0,new_confirmation_opened=0)
    print(comparison.query('checkpoint==480 and seed=="mean_seed" and domain!="source" and arm=="causal_direct" '
                           'and reference==@LABEL and metric in ["mse","lag1","dynamic","first","late5"]')
          [["panel","metric","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    summarize()
