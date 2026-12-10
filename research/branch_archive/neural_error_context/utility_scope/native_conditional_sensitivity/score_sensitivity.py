"""Score matched native conditional directions against physical residuals."""

from native_jvp import RESPONSES, centered, rms

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from analyze_alignment import render
from cache_sensitivity import HERE, roster
from context_data import CASE, rng_weights
from dynamic_corrector import RECEIVER_PATH, package
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, points, save, trusted
from kinematics_data import digest
from score_context import GROUP, METRICS, comparisons
from score_phase import pairs

KEYS = [*GROUP,"phase","role","file","member","origin","arm","lead"]
SEED = 42
LIMIT = 2.
DISPLAY = {"native":"Native DiPred","simple_refit":"SimpleRes","frozen_receiver":"Frozen signed point",
           "signed":"Signed conditional response","scrambled":"Scrambled response",
           "motion":"Observed-motion response","first_stage":"First-stage response","clean_revision":"Clean revision"}
REFERENCES = ("native","simple_refit","strong_direct","prior_final","strict_history","ordinary_ridge","empirical","fforma6")


def match(fields):
    dirs = {k:centered(v.double()) for k,v in fields.items()}
    norm = rms(dirs["signed"])
    out = {k:v*(norm/rms(v).clamp_min(1e-12)) for k,v in dirs.items()}
    for k,v in out.items():
        active = rms(dirs[k]).flatten()>1e-10
        torch.testing.assert_close(rms(v)[active],norm[active],atol=1e-10,rtol=1e-8)
    return out


def measure(err,dirs):
    dist = centered(err)
    axes = (1,2,3,4)
    base = err.square().mean(axes)
    dyn = dist.square().mean(axes)
    rows = {}
    for arm,d in dirs.items():
        dot = (d*dist).mean(axes)
        q = d.square().mean(axes)
        rows[arm] = (dot,q,dot/(q*dyn).clamp_min(1e-24).sqrt(),base,dyn)
    return rows


def coefficient(w,dot,q):
    a = (w*dot).sum()
    b = (w*q).sum().clamp_min(1e-16)
    return float((a/b).clamp(-LIMIT,LIMIT))


def action_rows(rows,raw_dir,arm,geometry,coeff):
    dot,q,cos,base,dyn = (t.numpy() for t in geometry)
    optimal = dot/np.maximum(q,1e-20)
    curve = {"fixed_source":np.full_like(optimal,coeff),"offline_line":optimal,
             "offline_positive":np.maximum(optimal,0.),"offline_bounded":np.clip(optimal,-LIMIT,LIMIT)}
    result = []
    for name,z in curve.items():
        gain = z*(2*dot-z*q)
        result.append(rows[CASE].assign(arm=arm,kind=name,scale=z,norm_raw=rms(raw_dir.double()).flatten().numpy(),
            matched_energy=q,twice_alignment=2*dot,cosine=cos,receiver=base,receiver_dynamic=dyn,
            mse=base-gain,dynamic=dyn-gain,gain=gain))
    return result


def orientation_score(raw):
    rng = np.random.default_rng(80717)
    seen = []
    for tag,g in raw.groupby(["phase",*GROUP,"kind"]):
        values = ["mse","dynamic"]
        a = {k:x.groupby("file")[values].mean() for k,x in g.groupby("arm")}
        for arm in RESPONSES:
            refs = ("receiver",) if arm!="signed" else ("receiver","scrambled","motion","first_stage","clean_revision")
            for ref in refs:
                for m in values:
                    v = pairs(a[arm],a[ref],m,rng)
                    if v:
                        seen.append(dict(zip(("phase",*GROUP,"kind"),tag),arm=arm,reference=ref,metric=m,**v))
    return pd.DataFrame(seen)


def plots(out,raw):
    key = [*GROUP,"arm","lead"]
    p = raw.groupby([*key,"file"]).mse.mean().groupby(level=key).mean()
    for where,part in p.groupby(level=GROUP):
        wide = part.droplevel(GROUP).unstack("arm")
        assert wide.index.tolist()==list(range(1,21)) and set(DISPLAY)<=set(wide)
        render(wide,DISPLAY,out/f"{where[0]}_{where[1]}_r{where[2]}")
    p.rename("mse").reset_index().to_csv(out/"curves.csv",index=False)
    for f in out.glob("*.png"):
        with Image.open(f) as im:
            assert im.size==(1500,600),f


@torch.inference_mode()
def run(profile):
    folder = HERE/profile
    receipt = trusted(folder,"response.pt")
    cache = torch.load(folder/"response.pt",map_location="cpu",weights_only=True)
    groups,fixed,_ = roster(profile)
    out = HERE/f"{profile}_scores"
    out.mkdir(exist_ok=True)
    keys = pd.read_csv(folder/"inputs.csv.gz")
    assert keys.input_sha256.tolist()==[v for rows,_ in groups for v in rows.input_sha256]
    assert receipt["actual_inputs"]==len(keys) and len(cache["signed"])==len(keys)
    trained,geometries,physical = {},[],[]
    pos = 0
    for rows,v in groups:
        chunk = {k:cache[k][pos:pos+len(rows)] for k in RESPONSES}
        pos += len(rows)
        d = match(chunk)
        b = package(rows,{k:a for k,a in v.items() if k!="y"},fixed["anchor"]).base.cpu()
        values = measure((v["y"]-b).double(),d)
        src = rows.phase.eq("fit").all()
        if src:
            weight = torch.tensor(rng_weights(rows)/rows.domain.map(fixed["fixed_risk"]).to_numpy())
            trained = {name:coefficient(weight,obj[0],obj[1]) for name,obj in values.items()}
        else:
            for key in (*REFERENCES,"frozen_receiver"):
                p = b if key=="frozen_receiver" else v[key]
                output_rows(physical,rows,key,0,SEED,p,v["y"],b)
        for arm,parts in values.items():
            geometries.extend(action_rows(rows,chunk[arm],arm,parts,trained[arm]))
            if not src:
                point = b+(d[arm]*trained[arm]).float()
                output_rows(physical,rows,arm,0,SEED,point,v["y"],b)
    diag = pd.concat(geometries,ignore_index=True)
    neutral = diag[diag.arm.eq("signed")].assign(arm="receiver",mse=lambda x:x.receiver,dynamic=lambda x:x.receiver_dynamic)
    diag = pd.concat((diag,neutral),ignore_index=True)
    diag.to_csv(out/"directions.csv.gz",index=False,compression=GZIP)
    orientation_score(diag).to_csv(out/"direction_pairs.csv",index=False)
    raw = pd.DataFrame(physical)
    check = raw.groupby(KEYS).size()
    assert check.eq(1).all()
    raw.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    summary = points(raw)
    summary.to_csv(out/"physical_windows.csv.gz",index=False,compression=GZIP)
    comparisons(summary,METRICS,RESPONSES,(*REFERENCES,"frozen_receiver","motion","scrambled","first_stage","clean_revision"),
                GROUP).to_csv(out/"point_pairs.csv",index=False)
    plots(out,raw)
    save(out,source_coefficients=trained,recipe=digest(HERE/"PROTOCOL.md"),code=digest(Path(__file__)),
         cache=digest(folder/"receipt.json"),receiver=digest(RECEIVER_PATH/"receipt.json"),
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",choices=("screen","full"),default="screen")
    p = parser.parse_args()
    setup()
    run(p.profile)
