"""Aggregate real PIV split-axis diagnostics by original with held-file pairings."""

import json
import sys

from PIL import Image
import numpy as np
import pandas as pd

from audit_direction import ARMS, AXES, HERE, OUT, PREVIOUS, SEEDS
from calibration_data import SERIES
from fit_phase import save, trusted
from sampling_context.score_context import boot, gain
from stage_refinement_fields import filestamp

sys.path.insert(0, str(HERE.parent/"support_match"))
from plot_support import render

METRICS = ("mse", "first", "early5", "late5", "mean_field", "dynamic", "lag1", "lag4", "fluctuation", "fluct_corr")
LABELS = dict(native="Native DiPred", simple_refit="SimpleRes", fixed_half="Fixed equal field blend",
              two_band_scale="Source-calibrated ridge", observed_energy_matched="Observed axis, matched energy",
              rotated_energy_matched="Rotated axis, matched energy", coordinate_energy_matched="Fixed axes, matched energy")


def pair(frame, scope):
    x = frame.assign(first=frame.mse.where(frame.lead.eq(1)),early5=frame.mse.where(frame.lead.le(5)),
                     late5=frame.mse.where(frame.lead.ge(16)))
    stats = []
    for name, select in (("pooled",np.ones(len(x),dtype=bool)),*((str(k),x.rate.eq(k)) for k in sorted(x.rate.unique()))):
        r = x.loc[select]
        for seed in (0,*SEEDS):
            y = r if seed==0 else r[r.seed.eq(seed)]
            files = y.groupby(["group","file","arm","seed"])[list(METRICS)].mean().groupby(level=[0,1,2]).mean()
            for k in METRICS:
                tab = files[k].unstack()
                for arm in ARMS[2:]:
                    refs = ["fixed_half","two_band_scale","outside_scalar","native","simple_refit","motion_specialist","ordinary_ridge"]
                    if arm=="observed_energy_matched":
                        refs += ["rotated_energy_matched","coordinate_energy_matched"]
                    for ref in refs:
                        if ref==arm or ref not in tab:
                            continue
                        stat = boot(tab[[arm,ref]],gain)
                        if stat:
                            stats.append(dict(scope=scope,rate=name,seed=seed,metric=k,arm=arm,reference=ref,**stat))
    return pd.DataFrame(stats)


def compare_action(x,scope):
    x = x.assign(net=2*x.alignment-x.energy)
    cols = ["energy","alignment","net","fixed_mse","obs_anisotropy"]
    results = []
    for band, ix in (("all",x.lead.gt(0)),("early",x.lead.le(5)),("late",x.lead.gt(5))):
        for cadence, batch in (("pooled",x[ix]), *((str(k),a) for k,a in x[ix].groupby("rate"))):
            means = batch.groupby(["file","arm","seed"])[cols].mean().groupby(level=[0,1]).mean().groupby(level=1).mean()
            means["net_pct_fixed"] = 100*means.net/means.fixed_mse
            means["alignment_over_rms"] = means.alignment/(means.energy*means.fixed_mse).pow(.5)
            result = means.reset_index().assign(scope=scope,band=band,cadence=cadence)
            results.append(result)
    return pd.concat(results,ignore_index=True)


def offline_bounds(x):
    by = ["group","file","origin","rate","seed","arm"]
    results = []
    for scope, base in (("window", x.groupby(by,as_index=False)[["energy","alignment","fixed_mse"]].mean()),
                        ("lead", x)):
        candidate = base.copy()
        coefficient = np.divide(candidate.alignment,candidate.energy.clip(lower=1e-25))
        for name, alpha in (("gain_only",coefficient.clip(0,1)),("allow_reverse",coefficient.clip(-1,1))):
            candidate[name] = 2*alpha*candidate.alignment-alpha.pow(2)*candidate.energy
        vals = ["fixed_mse","gain_only","allow_reverse"]
        av = candidate.groupby(["file","arm","seed"])[vals].mean().groupby(level=[0,1]).mean().groupby(level=1).mean()
        for k in vals[1:]:
            av[k+"_pct_fixed"] = 100*av[k]/av.fixed_mse
        results.append(av.reset_index().assign(oracle_scope=scope))
    return pd.concat(results,ignore_index=True)


def same_20(p, columns):
    k = [*columns,"arm","seed"]
    assert not p.duplicated(k+["lead"]).any()
    assert p.groupby(k).lead.nunique().eq(20).all()


def load_panels():
    for scope in SERIES:
        points, actions = [], []
        for seed in SEEDS:
            for j in ((3,) if scope==SERIES[-1] else (0,1,2)):
                loc = OUT/str(seed)/str(j)
                trusted(loc,"held_leads.csv.gz")
                raw = pd.read_csv(loc/"held_leads.csv.gz")
                same_20(raw,["file","input_sha256"])
                refs = pd.read_csv(PREVIOUS/"fits"/str(seed)/str(j)/scope/"physical_leads.csv.gz")
                current = refs[refs.checkpoint.eq(144)&refs.arm.isin(
                    ("native","simple_refit","ordinary_ridge","motion_specialist"))]
                assert set(current.input_sha256)==set(raw.input_sha256)
                points.extend((raw,current))
                trusted(loc,"held_action.csv.gz")
                actions.append(pd.read_csv(loc/"held_action.csv.gz"))
        yield scope,pd.concat(points,ignore_index=True),pd.concat(actions,ignore_index=True)
    loc = OUT/"poitiers"
    scored = json.loads((loc/"score"/"receipt.json").read_text())
    assert scored["locked_issue"]==filestamp(loc/"receipt.json")
    for name,h in scored["point_tables"].items():
        assert filestamp(loc/name)==h
    old = pd.read_csv(PREVIOUS/"poitiers"/"physical_leads.csv.gz")
    p = pd.read_csv(loc/"held_leads.csv.gz")
    compare = old[old.arm.eq("two_band_scale")].merge(
        p[p.arm.eq("two_band_scale")],on=["file","origin","seed","lead"],validate="one_to_one")
    assert len(compare)==len(p[p.arm.eq("two_band_scale")])==35*20*3
    np.testing.assert_allclose(compare.mse_x,compare.mse_y,rtol=7e-6,atol=3e-9)
    refs = old[old.arm.isin(("native","simple_refit","ordinary_ridge","motion_specialist"))]
    p = pd.concat((p,refs),ignore_index=True).assign(rate=2)
    same_20(p,["file","origin"])
    yield "poitiers", p, pd.read_csv(loc/"held_action.csv.gz").assign(rate=2)


def figures(x, scope, path):
    results = []
    for rate, p in x.groupby("rate"):
        files = p.groupby(["file","arm","seed","lead"]).mse.mean().groupby(level=[0,1,3]).mean()
        curve = files.groupby(level=[1,2]).mean().unstack(0)
        assert list(curve.index)==list(range(1,21))
        render(curve, {k:v for k,v in LABELS.items() if k in curve},path/f"{scope}_rate{rate}")
        dates = curve.reset_index().melt(id_vars="lead",value_name="mse_m2_s2")
        gain_frame = (100*(1-curve.div(curve.native,axis=0))).reset_index().melt(id_vars="lead",value_name="native_reduction_pct")
        results.append(dates.merge(gain_frame,on=["arm","lead"],validate="one_to_one").assign(panel=scope,rate=rate))
    return results


def run():
    plot = OUT/"figures"
    plot.mkdir(exist_ok=True)
    curves = []
    for scope, point, action in load_panels():
        summary = pair(point,scope)
        diag = compare_action(action,scope)
        dest = OUT/"comparison"/scope
        dest.mkdir(exist_ok=True,parents=True)
        summary.to_csv(dest/"paired.csv",index=False)
        diag.to_csv(dest/"outside_action.csv",index=False)
        offline_bounds(action).to_csv(dest/"outside_oracle.csv",index=False)
        curves.extend(figures(point,scope,plot))
        save(dest,scope=scope,code=filestamp(__file__),new_native_denoises=0,new_confirmation_opened=0)
        print(scope,flush=True)
        print(summary.query('seed==0 and rate=="pooled" and metric=="mse" and reference=="fixed_half"')[
            ["arm","effect_pct","reynolds_lo","reynolds_hi"]].round(5).to_string(index=False),flush=True)
        print(summary.query('seed==0 and rate=="pooled" and metric=="mse" and arm=="observed_energy_matched"')[
            ["reference","effect_pct","reynolds_lo","reynolds_hi"]].round(5).to_string(index=False),flush=True)
        print(diag.query('cadence=="pooled" and band=="all"')[["arm","net_pct_fixed","alignment_over_rms","obs_anisotropy"]].round(6).to_string(index=False),flush=True)
    pd.concat(curves,ignore_index=True).to_csv(plot/"physical_curves.csv",index=False)
    imgs = sorted(plot.glob("*.png"))
    assert len(imgs)==10 and all(Image.open(f).size==(1500,600) for f in imgs)
    save(plot,expected_leads=20,pixels=[1500,600],images={p.name:filestamp(p) for p in imgs},
         code=filestamp(__file__),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
