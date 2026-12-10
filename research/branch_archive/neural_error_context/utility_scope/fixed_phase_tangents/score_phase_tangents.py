"""File-paired physical risks, action energy, and rank-matched offline bounds."""

import json
import sys

from PIL import Image
import numpy as np
import pandas as pd

from calibration_data import SERIES
from fit_phase import save, trusted
from sampling_context.score_context import boot, gain
from stage_refinement_fields import filestamp
from phase_basis import ARMS, MODES
from run_phase import HERE, OUT, PAIRED, PRIOR, SEEDS

sys.path.insert(0,str(HERE.parent/"support_match"))
from plot_support import render

METRICS = ("mse","first","early5","late5","mean_field","dynamic","lag1","lag4","fluctuation","fluct_corr")
REFERENCES = ("native","simple_refit","motion_specialist","ordinary_ridge","outside_scalar","fixed_half","two_band_scale")
LABELS = {"native":"Native DiPred","simple_refit":"SimpleRes","fixed_half":"Fixed equal field blend",
          "two_band_scale":"Source-calibrated ridge","phase_signed":"Issued phase, signed support",
          "shifted_matched":"Misregistered phase, matched energy","native_signed":"Native innovation phase"}
MEASURES = ("held_leads.csv.gz","held_action.csv.gz","held_oracle.csv.gz")


def average(x, fields, selectors):
    cols = ["group","file",*selectors,"seed"]
    return x.groupby(cols)[list(fields)].mean().groupby(cols[:-1]).mean()


def score(point, scope):
    x = point.assign(first=point.mse.where(point.lead.eq(1)),early5=point.mse.where(point.lead.le(5)),
                     late5=point.mse.where(point.lead.ge(16)))
    pairs = {(v,"two_band_scale") for v in (*ARMS,*PAIRED)}
    pairs.update(("phase_signed",v) for v in (*REFERENCES,*ARMS,*PAIRED) if v!="phase_signed")
    rows = []
    for rate,p in (("pooled",x), *((str(k),v) for k,v in x.groupby("rate"))):
        for seed, sample in ((0,p),*((s,p[p.seed.eq(s)]) for s in SEEDS)):
            pack = average(sample,METRICS,["arm"])
            for metric in METRICS:
                risk = pack[metric].unstack()
                for a,b in sorted(pairs):
                    if a not in risk or b not in risk:
                        continue
                    data = boot(risk[[a,b]],gain)
                    if data:
                        rows.append(dict(scope=scope,rate=rate,seed=seed,metric=metric,arm=a,reference=b,**data))
    return pd.DataFrame(rows)


def action_table(x):
    x = x.assign(band=np.where(x.lead.le(5),"early","late"))
    fields = ("energy","alignment","net")
    results = []
    for cadence,p in (("pooled",x),*((str(k),v) for k,v in x.groupby("rate"))):
        for band,q in (("all",p),*p.groupby("band")):
            z = average(q,fields,["arm"]).groupby("arm").mean()
            z["dot_over_energy"] = z.alignment/z.energy.clip(lower=1e-20)
            results.append(z.reset_index().assign(cadence=cadence,band=band))
    return pd.concat(results,ignore_index=True)


def oracle_table(x):
    r = []
    fields = ("improvement","base_mse")
    for cadence,p in (("pooled",x),*((str(k),v) for k,v in x.groupby("rate"))):
        k = average(p,fields,["basis"])
        vals = k.groupby("basis").mean()
        vals["gain_pct"] = 100*vals.improvement/vals.base_mse
        vals["oracle_mse"] = vals.base_mse-vals.improvement
        z = k.assign(oracle_mse=k.base_mse-k.improvement).oracle_mse.unstack()
        for ref in ("shifted","history","native"):
            r.append(dict(rate=cadence,ref=ref,**boot(z[["aligned",ref]],gain)))
        yield vals.assign(rate=cadence).reset_index(),r


def fixed_leads(x, origins):
    k = [*origins,"arm","seed"]
    assert not x.duplicated(k+["lead"]).any()
    assert x.groupby(k).lead.nunique().eq(20).all()


def panels():
    for scope in SERIES:
        points,actions,oracle_values = [],[],[]
        for seed in SEEDS:
            for j in ((3,) if scope==SERIES[-1] else (0,1,2)):
                root = OUT/str(seed)/str(j)
                for name in MEASURES:
                    trusted(root,name)
                raw = pd.read_csv(root/MEASURES[0])
                refs = pd.read_csv(PRIOR/"fits"/str(seed)/str(j)/scope/"physical_leads.csv.gz")
                pick = refs[refs.checkpoint.eq(144)&refs.arm.isin(REFERENCES[:4])]
                assert set(pick.input_sha256)==set(raw.input_sha256)
                points.extend((raw,pick))
                actions.append(pd.read_csv(root/MEASURES[1]))
                oracle_values.append(pd.read_csv(root/MEASURES[2]))
        p = pd.concat(points,ignore_index=True)
        fixed_leads(p,["file","input_sha256"])
        yield scope,p,pd.concat(actions,ignore_index=True),pd.concat(oracle_values,ignore_index=True)
    root = OUT/"poitiers"
    note = json.loads((root/"score"/"receipt.json").read_text())
    assert note["locked_issue"]==filestamp(root/"receipt.json")
    for k,v in note["tables"].items():
        assert filestamp(root/k)==v
    p,a,e = (pd.read_csv(root/k).assign(rate=2) for k in MEASURES)
    raw = pd.read_csv(PRIOR/"poitiers"/"physical_leads.csv.gz").assign(rate=2)
    old = raw.query('arm=="two_band_scale"')
    now = p.query('arm=="two_band_scale"')
    same = now.merge(old,on=["file","origin","seed","lead"],validate="one_to_one")
    assert len(same)==35*20*3
    np.testing.assert_allclose(same.mse_x,same.mse_y,rtol=7e-6,atol=3e-9)
    p = pd.concat((p,raw[raw.arm.isin(REFERENCES[:4])]),ignore_index=True)
    fixed_leads(p,["file","origin"])
    yield "poitiers",p,a,e


def figures(p,scope,loc):
    rows = []
    for rate,r in p.groupby("rate"):
        o = average(r,("mse",),["arm","lead"]).groupby(["arm","lead"]).mean().mse.unstack(0)
        assert list(o.index)==list(range(1,21))
        render(o,{k:v for k,v in LABELS.items() if k in o},loc/f"{scope}_rate{rate}")
        n = 100*(1-o.div(o.native,axis=0))
        data = o.reset_index().melt(id_vars="lead",value_name="mse")
        data["native_reduction_pct"] = n.reset_index().melt(id_vars="lead").value
        rows.append(data.assign(scope=scope,rate=rate))
    return rows


def run():
    fig = OUT/"figures"
    fig.mkdir(exist_ok=True)
    curves = []
    for name,p,a,o in panels():
        loc = OUT/"comparison"/name
        loc.mkdir(exist_ok=True,parents=True)
        paired = score(p,name)
        paired.to_csv(loc/"paired.csv",index=False)
        actions = action_table(a)
        actions.to_csv(loc/"actions.csv",index=False)
        bound_parts = list(oracle_table(o))
        ceiling = pd.concat([z[0] for z in bound_parts],ignore_index=True)
        ceiling.to_csv(loc/"offline_ceiling.csv",index=False)
        pd.DataFrame(bound_parts[-1][1]).to_csv(loc/"paired_ceiling.csv",index=False)
        absolute = average(p,METRICS[0:1],["arm"]).groupby("arm").mean()
        absolute.to_csv(loc/"absolute.csv")
        curves.extend(figures(p,name,fig))
        save(loc,scope=name,code=filestamp(__file__),new_native_denoises=0,new_confirmation_opened=0)
        print(name,flush=True)
        print(paired.query('rate=="pooled" and metric=="mse" and seed==0 and (reference=="two_band_scale" or arm=="phase_signed")')[
              ["arm","reference","effect_pct","reynolds_lo","reynolds_hi"]].round(5).to_string(index=False),flush=True)
        print(ceiling.query('rate=="pooled"').round(6).to_string(index=False),flush=True)
    pd.concat(curves,ignore_index=True).to_csv(fig/"curves.csv",index=False)
    paths = list(fig.glob("*.png"))
    assert len(paths)==10 and all(Image.open(p).size==(1500,600) for p in paths)
    save(fig,expected_leads=20,dimensions=[1500,600],new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
