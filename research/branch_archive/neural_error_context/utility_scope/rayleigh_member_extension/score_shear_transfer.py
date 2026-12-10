"""Score the matched source swap with original-file pairing and full physical leads."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from analyze_alignment import render
from context_data import MOTION, SEEDS, SIGNED
from cross_members import METRICS, OUT as CROSS
from fit_members import HERE, STAGES, STATE
from fit_phase import GZIP, points, save, trusted
from fit_shear_transfer import HISTORY, HIST_QUERY, OUT
from kinematics_data import digest
from score_members import KEY
from score_phase import pairs

BASE = ("native","simple_refit","strong_direct","prior_odd","prior_final","strict_history","frozen_point",
        "fforma6","empirical","past_mean","persistence")
OWN = (*STATE,HISTORY,HIST_QUERY)
DISPLAY = {"native":"Native DiPred","simple_refit":"SimpleRes","prior_odd":"Prior odd response",
           "strict_history":"Strict history","old_aligned":"Thermal-source signed","aligned":"Shear-exposed signed",
           "matched_motion":"Shear-exposed motion","history_only":"Shear-exposed history only",
           "ridge_history_query":"Shear-exposed history query"}


def read(seeds):
    frame,identities = [],{}
    for seed in seeds:
        current,previous,cross = OUT/str(seed),HERE/f"fits_{seed}",CROSS/str(seed)
        for f in ("physical_leads.csv.gz","references.csv.gz"):
            trusted(previous,f)
        trusted(cross,"physical_leads.csv.gz")
        identities[seed] = dict(current=digest(current/"receipt.json"),previous=digest(previous/"receipt.json"),
                                cross=digest(cross/"receipt.json"))
        prev = pd.read_csv(previous/"physical_leads.csv.gz",low_memory=False).query('side=="expanded_full" and arm in @STATE')
        frame.append(prev.assign(arm="old_"+prev.arm))
        ext = pd.read_csv(previous/"references.csv.gz",low_memory=False).query('arm in @BASE')
        frame.extend(ext.assign(checkpoint=s) for s in STAGES)
        earlier = pd.read_csv(cross/"physical_leads.csv.gz",low_memory=False).query('arm in (@HISTORY,@HIST_QUERY)')
        frame.append(earlier.assign(arm="old_"+earlier.arm))
        for arm in OWN:
            f = f"{arm}_physical_leads.csv.gz"
            if not (current/f).is_file():
                continue
            trusted(current,f)
            raw = pd.read_csv(current/f,low_memory=False)
            assert raw.seed.eq(seed).all() and raw.arm.eq(arm).all()
            frame.append(raw)
    table = pd.concat(frame,ignore_index=True)
    n_leads = table.groupby([*KEY,"checkpoint","seed","arm"],dropna=False).lead.agg(["min","max","size","nunique"])
    assert n_leads.eq({"min":1,"max":20,"size":20,"nunique":20}).all().all()
    assert table.groupby([*KEY,"checkpoint","arm"],dropna=False).seed.nunique().eq(len(seeds)).all()
    return table,identities


def comparisons(arm):
    yield "old_"+arm
    if arm==SIGNED:
        yield from (MOTION,HISTORY,HIST_QUERY)
    for b in BASE:
        yield b


def stats(windows,out):
    values = [*METRICS,"fluctuation","fluct_corr"]
    dims = ["domain","panel","seed","checkpoint"]
    variants = pd.concat((windows.assign(seed=windows.seed.astype(str)),windows.assign(seed="mean_seed")),ignore_index=True)
    rng = np.random.default_rng(47183)
    results,absolute = [],[]
    key = [*dims,"arm","file"]
    files = variants.groupby(key)[values].mean().reset_index()
    files.to_csv(out/"files.csv.gz",index=False,compression=GZIP)
    for tag,region in files.groupby(dims):
        names = {k:p.set_index("file")[values] for k,p in region.groupby("arm")}
        ids = dict(zip(dims,tag))
        for k,a in names.items():
            absolute.append(dict(**ids,arm=k,files=len(a),**a.mean()))
            if k not in OWN:
                continue
            for ref in comparisons(k):
                if ref not in names:
                    continue
                b = names[ref]
                assert a.index.equals(b.index)
                for metric in METRICS:
                    if (tested:=pairs(a,b,metric,rng)):
                        results.append(dict(**ids,arm=k,reference=ref,metric=metric,**tested))
    paired = pd.DataFrame(results)
    paired.to_csv(out/"paired.csv",index=False)
    pd.DataFrame(absolute).to_csv(out/"absolute.csv",index=False)
    return paired


def utility(table,out):
    dimensions = [*KEY,"checkpoint","seed"]
    grouped = table.groupby([*dimensions,"arm"],dropna=False)[["mse","dot","energy","mean_field","dynamic"]].mean()
    score = []
    # Both archived and new query variants scored these actions from the same ridge point.
    for arm in (*STATE,HIST_QUERY):
        if arm not in grouped.index.get_level_values("arm"):
            continue
        current,prior,base = (grouped.xs(k,level="arm") for k in (arm,"old_"+arm,"frozen_point"))
        assert current.index.equals(prior.index) and current.index.equals(base.index)
        for q in (current,prior):
            np.testing.assert_allclose(q.mse+2*q["dot"]-q.energy,base.mse,rtol=2e-5,atol=3e-8)
        score.append(current.index.to_frame(index=False).assign(
            arm=arm,base=base.mse.to_numpy(),gain=(prior.mse-current.mse).to_numpy(),
            twice_alignment=(2*(current["dot"]-prior["dot"])).to_numpy(),energy_saved=(prior.energy-current.energy).to_numpy(),
            mean_gain=(prior.mean_field-current.mean_field).to_numpy(),dynamic_gain=(prior.dynamic-current.dynamic).to_numpy()))
    a = pd.concat(score,ignore_index=True)
    a.to_csv(out/"utility_windows.csv.gz",index=False,compression=GZIP)
    dims = ["domain","panel","arm","checkpoint"]
    metrics = ["gain","twice_alignment","energy_saved","mean_gain","dynamic_gain","base"]
    f = a.groupby([*dims,"file"])[metrics].mean().groupby(level=dims).mean()
    norm = 100*f.drop(columns="base").div(f.base,axis=0)
    norm.reset_index().to_csv(out/"utility.csv",index=False)


def figures(table,out):
    dims = ["domain","panel","arm","lead"]
    last = table[table.checkpoint.eq(STAGES[-1])]
    curves = last.groupby([*dims,"file"]).mse.mean().groupby(level=dims).mean().rename("mse")
    curves.reset_index().to_csv(out/"curves.csv",index=False)
    for (domain,panel),q in curves.groupby(level=["domain","panel"]):
        wide = q.droplevel(["domain","panel"]).unstack("arm")
        display = {k:v for k,v in DISPLAY.items() if k in wide.columns}
        assert wide.index.tolist()==list(range(1,21))
        render(wide,display,out/f"{domain}_{panel}_480")
    for p in out.glob("*.png"):
        with Image.open(p) as im:
            assert im.size==(1500,600),p


def run(seeds,out):
    out.mkdir(parents=True,exist_ok=True)
    raw,identity = read(seeds)
    cases = points(raw)
    cases.to_csv(out/"windows.csv.gz",index=False,compression=GZIP)
    result = stats(cases,out)
    utility(raw,out)
    figures(raw,out)
    save(out,code=digest(Path(__file__)),source=identity,seeds=seeds,new_native_denoises=0,new_confirmation_opened=0)
    rows = result.query('metric=="mse" and checkpoint==480 and seed=="mean_seed" and domain!="source"')
    rows = rows[rows.reference.isin(("old_aligned","old_matched_motion",MOTION,"prior_odd","strict_history",HISTORY,HIST_QUERY))]
    print(rows[["domain","panel","arm","reference","candidate_mse","reference_mse","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=list(SEEDS))
    p.add_argument("--output",type=Path,default=OUT/"replication")
    a = p.parse_args()
    run(a.seeds,a.output)
