"""Score all physical leads with paired resampling over original files."""

from fit_dynamic import HERE, STAGES
from dynamic_corrector import ARMS

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from analyze_alignment import render
from fit_phase import GZIP, points, save, trusted
from kinematics_data import digest
from score_context import GROUP, METRICS, comparisons

KEY = [*GROUP,"role","file","member","origin","arm","checkpoint","seed"]
REFS = ("native","frozen_receiver","frozen_point","previous_odd","prior_final","simple_refit","strong_direct",
        "strict_history","empirical","fforma6","parallel","state1","state4_shuffled")
DISPLAY = {"native":"Native DiPred","simple_refit":"SimpleRes","strong_direct":"Strong direct",
           "frozen_receiver":"Frozen signed point","parallel":"Parallel prefix attention",
           "state1":"One-state recurrence","state4":"Four-state recurrence",
           "state4_shuffled":"Four-state shuffled support"}


def read(paths):
    parts = []
    for path in paths:
        trusted(path,"physical_leads.csv.gz")
        x = pd.read_csv(path/"physical_leads.csv.gz",low_memory=False)
        parts.append(x)
    raw = pd.concat(parts,ignore_index=True)
    seen = raw.groupby(KEY).lead.agg(["size","min","max","nunique"])
    assert seen.eq({"size":20,"min":1,"max":20,"nunique":20}).all().all()
    assert raw.groupby([k for k in KEY if k!="seed"]+["lead"]).seed.nunique().eq(len(paths)).all()
    return raw


def audit_windows(raw,out):
    w = points(raw)
    increments = raw.groupby(KEY)[["energy","dot"]].first().reset_index()
    data = w.merge(increments,on=KEY,validate="one_to_one")
    b = data[data.arm.eq("frozen_receiver")]
    join = [k for k in KEY if k not in ("arm","checkpoint")]+["phase","stratum"]
    mean = b[join+["mse","dynamic","mean_field"]].rename(
        columns={"mse":"base_mse","dynamic":"base_dynamic","mean_field":"base_mean"})
    data = data.merge(mean,on=join,validate="many_to_one")
    learned = data[data.arm.isin(ARMS)].copy()
    np.testing.assert_allclose(learned.base_mse-learned.mse,2*learned["dot"]-learned.energy,atol=2e-7,rtol=4e-4)
    np.testing.assert_allclose(learned.base_mean,learned.mean_field,atol=1e-7,rtol=2e-5)
    learned["direction_cos"] = learned["dot"]/(learned.energy*learned.base_dynamic).clip(lower=1e-30)**.5
    learned["gain"] = learned.base_mse-learned.mse
    learned.to_csv(out/"window_action.csv.gz",index=False,compression=GZIP)
    d = learned.groupby([*GROUP,"checkpoint","arm","file"])[
        ["energy","dot","gain","direction_cos","base_mse","base_dynamic"]].mean()
    d.to_csv(out/"file_action.csv")
    data.to_csv(out/"windows.csv.gz",index=False,compression=GZIP)
    return data


def analyze(raw,data,out):
    selected = tuple(s for s in STAGES if s in raw.checkpoint.unique())
    outcomes,curves,abs_tables = [],[],[]
    if data.seed.nunique()>1:
        data = pd.concat((data.assign(seed=data.seed.astype(str)),data.assign(seed="mean_seed")),ignore_index=True)
    for stage in selected:
        a = data[data.checkpoint.isin((0,stage))]
        for scope,subset in (("all",a),("transition",a[a.stratum.eq("transition")]),("stable",a[a.stratum.eq("stable")])):
            r = comparisons(subset,METRICS,ARMS,REFS,[*GROUP,"seed"])
            outcomes.append(r.assign(scope=scope,checkpoint=stage))
        per = a.groupby([*GROUP,"seed","arm","file"])[METRICS].mean()
        abs_tables.append(per.groupby(level=[*GROUP,"seed","arm"]).mean().reset_index().assign(checkpoint=stage))
        b = raw[raw.checkpoint.isin((0,stage))]
        k = [*GROUP,"arm","lead"]
        m = b.groupby([*k,"file"]).mse.mean().groupby(level=k).mean()
        for (domain,panel,rate),region in m.groupby(level=GROUP):
            pivot = region.droplevel(GROUP).unstack("arm")
            assert set(DISPLAY)<=set(pivot) and pivot.index.tolist()==list(range(1,21))
            render(pivot,DISPLAY,out/f"{domain}_{panel}_r{rate}_step{stage}")
        curves.append(m.rename("mse").reset_index().assign(checkpoint=stage))
    pd.concat(outcomes,ignore_index=True).to_csv(out/"paired.csv",index=False)
    pd.concat(abs_tables,ignore_index=True).to_csv(out/"absolute.csv",index=False)
    pd.concat(curves,ignore_index=True).to_csv(out/"leads.csv",index=False)
    for p in out.glob("*.png"):
        with Image.open(p) as img:
            assert img.size==(1500,600),p


def run(paths,out):
    out.mkdir(exist_ok=True)
    raw = read(paths)
    analyze(raw,audit_windows(raw,out),out)
    save(out,fits={p.name:digest(p/"receipt.json") for p in paths},code=digest(Path(__file__)),
         original_file_pairing=True,new_confirmation_opened=0,new_native_denoises=0)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fits",type=Path,nargs="*",default=[HERE/"fits_42_480"])
    p.add_argument("--output",type=Path,default=HERE/"scores")
    a = p.parse_args()
    run(a.fits,a.output)
