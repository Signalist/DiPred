"""Bound the attainable benefit of the actually issued corrections by signed projection."""
import argparse

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file, write
from fit_numerical import OUT as FIT, ROOT, SNAPSHOTS
from run_innovations import read_json
from score_coverage import compare
from score_external import GZIP
from score_grouped import grouped_bounds


OUT = ROOT/"direction"
MODES = ("two_parallel","six_parallel","six_recurrent","six_signed","six_history_query")
SPLITS = {"clock":["rate"],"file":["file","rate"],"window":["file","boundary","rate"],
          "segment":["file","boundary","rate","segment"]}


def get(p, name):
    r = read_json(p)
    f = p.parent/name
    assert sha_file(f)==r["products"][name]
    return pd.read_csv(f)


def projection(terms):
    f = terms[terms.checkpoint.eq(SNAPSHOTS[-1]) & terms.arm.isin(MODES)]
    f = f.assign(segment=np.where(f.lead.le(5),"first5",np.where(f.lead.ge(16),"last5","middle10")))
    trials = []
    for mode,keys in SPLITS.items():
        chosen = ["arm","seed",*keys]
        if mode=="clock":
            source = f.groupby(["file",*chosen],as_index=False)[["twice_dot","energy"]].mean()
        else:
            source = f
        x = source.groupby(chosen,as_index=False)[["twice_dot","energy"]].mean()
        x["scale"] = (x.twice_dot/(2*x.energy.clip(lower=1e-15))).clip(0,2)
        q = f.merge(x[[*chosen,"scale"]],on=chosen,validate="many_to_one")
        predicted = q.anchor_mse-q.scale*q.twice_dot+q.scale.pow(2)*q.energy
        assert predicted.ge(-1e-11).all(),predicted.min()
        trials.append(q.assign(oracle=mode,mse=predicted))
    return pd.concat(trials,ignore_index=True)


def report(f,real):
    rows = []
    key = ["domain","file","group","clock","label"]
    for mode, trials in f.groupby("oracle"):
        for arm,p in trials.groupby("arm"):
            oracle = p.assign(label="oracle",domain="numerical_controlled_cylinder",clock=p.rate)
            fixed = real[(real.checkpoint.isin((0,SNAPSHOTS[-1]))) & real.arm.isin(("full","full_ensemble","global_scale",arm))]
            base = fixed.assign(label=fixed.arm,clock=fixed.rate)
            raw = pd.concat((oracle,base),ignore_index=True).groupby(key,as_index=False).mse.mean()
            for reference in ("full","full_ensemble","global_scale",arm):
                bounds,n = grouped_bounds(raw,"mse","oracle",reference)
                for a in compare(raw,"mse","oracle",reference):
                    if a["domain"]!="macro":
                        j = a["rate"]
                        rows.append(dict(oracle=mode,arm=arm,reference=reference,groups=n,
                                         group_lo=bounds[0,j],group_hi=bounds[1,j],**a))
    return pd.DataFrame(rows)


def component_comparison(raw):
    arcs = (("six_recurrent","six_history_query"),("six_recurrent","six_parallel"),
            ("full","strict_full"),("six_recurrent","six_pure_recurrent"))
    fields = ["mse","dynamic","mean_field","first","early5","late5","lag1","lag4"]
    result = []
    values = raw[raw.checkpoint.isin((0,SNAPSHOTS[-1]))]
    g = values.groupby(["file","group","rate","arm"],as_index=False)[fields].mean()
    for a,b in arcs:
        u = g[g.arm.eq(a)].drop(columns="arm").set_index(["file","group","rate"])
        v = g[g.arm.eq(b)].drop(columns="arm").set_index(["file","group","rate"])
        assert u.index.equals(v.index)
        r = v-u
        assert (r.mse-r.dynamic-r.mean_field).abs().max()<2e-8
        result.append(r.reset_index().assign(arm=a,reference=b))
    return pd.concat(result,ignore_index=True)


def main(seed):
    receipt = FIT/str(seed)/"receipt.json"
    true = get(receipt,"physical_leads.csv.gz")
    terms = get(receipt,"signed_leads.csv.gz")
    out = OUT/str(seed)
    out.mkdir(exist_ok=True,parents=True)
    trials = projection(terms)
    trials.to_csv(out/"oracle_leads.csv.gz",index=False,compression=GZIP)
    post = report(trials,true)
    post.to_csv(out/"paired.csv",index=False)
    comp = component_comparison(true)
    comp.to_csv(out/"component_pairs.csv",index=False)
    write(out/"receipt.json",dict(code=sha_file(__file__),protocol=sha_file(ROOT/"DIRECTION.md"),fit=sha_file(receipt),
        oracle="offline true target only",new_native_denoises=0,new_confirmation_opened=0,updates=0,
        products={p.name:sha_file(p) for p in out.iterdir() if p.name!="receipt.json"}))
    print(post.query("rate==0 & reference in ['full','full_ensemble']")[
        ["oracle","arm","reference","effect_pct","group_lo","group_hi","candidate_mse"]].round(7).to_string(index=False),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    main(p.parse_args().seed)
