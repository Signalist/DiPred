"""Render physical lead curves and estimate within-original correlation skill."""

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from fit_driven import BASE, OUT as DRIVEN
from fit_pair_relations import OUT as CORRELATION
from fit_point_links import OUT as POINT, STEPS
from score_components import checked
from analyze_alignment import render

LABELS = {
    "native":"Native DiPred",
    "simple_refit":"SimpleRes",
    "strong_direct":"Strong direct",
    "pure_history":"Strict history",
    BASE:"Frozen strong blend",
    "aligned_recurrent":"Aligned recurrence",
    "aligned_parallel":"Aligned matched parallel",
    "mismatch_recurrent":"Time-mismatched recurrence",
}
PRIOR = ("native","simple_refit","strong_direct","pure_history")
SIGNED_LABELS = {k:LABELS[k] for k in (*PRIOR,BASE)}
SIGNED_LABELS.update(point_difference="Matched point-trained direct",signed_change="Signed-change reconstruction")


def curves(out,labels):
    comparisons = checked(DRIVEN/"42_240","physical_leads.csv.gz")
    previous = comparisons[comparisons.arm.isin(PRIOR)]
    physical = checked(out,"physical_leads.csv.gz")
    target = out/"figures"
    target.mkdir(exist_ok=True)
    all_points = []
    key = ["scope","rate","file","boundary","lead"]
    base = physical[physical.arm.eq(BASE)][key].sort_values(key).reset_index(drop=True)
    for _,same in previous.groupby("arm"):
        pd.testing.assert_frame_equal(base,same[key].sort_values(key).reset_index(drop=True))
    for step in STEPS:
        selected = physical[physical.checkpoint.isin((0,step)) & physical.arm.isin(labels)]
        raw = pd.concat((selected,previous),ignore_index=True)
        assert not raw.duplicated([*key,"arm"]).any()
        risk = raw.groupby(["scope","rate","file","lead","arm"]).mse.mean()
        for (scope,rate),group in risk.groupby(level=["scope","rate"]):
            point = group.groupby(level=["lead","arm"]).mean().unstack("arm")
            assert set(point.columns)==set(labels) and point.index.tolist()==list(range(1,21))
            render(point,labels,target/f"{scope}_rate{rate}_step{step}")
            all_points.append(point.reset_index().assign(scope=scope,rate=rate,checkpoint=step))
    table = pd.concat(all_points,ignore_index=True)
    table.to_csv(target/"curves.csv",index=False)
    (table.drop(columns="lead").groupby(["scope","rate","checkpoint"]).mean()
     .to_csv(target/"absolute_mse.csv"))
    images = tuple(sorted(target.glob("*.png")))
    assert len(images)==16
    for p in images:
        with Image.open(p) as picture:
            assert picture.size==(1500,600)
    files = (*images,target/"curves.csv",target/"absolute_mse.csv")
    write(target/"receipt.json",dict(code=sha_file(__file__),training=sha_file(out/"receipt.json"),
        baseline=sha_file(DRIVEN/"42_240"/"receipt.json"),products={p.name:sha_file(p) for p in files}))


def centered():
    raw = checked(CORRELATION,"file_scores.csv.gz")
    target = CORRELATION/"centered_skill"
    target.mkdir(exist_ok=True)
    keys = ["scope","medium","lag","target"]
    result = []
    bias = raw.estimated_cosine-raw.actual_cosine
    raw["centered_mse"] = raw.mse-bias.pow(2)
    assert raw.centered_mse.min()>-1e-7
    rng = np.random.default_rng(33922)
    for step in STEPS:
        q = raw[raw.checkpoint.isin((0,step))]
        for tag,df in q.groupby(keys):
            for ref in ("lead_mismatch","orthogonal_control","source_table"):
                sel = df[df.arm.isin(("aligned",ref))]
                matrix = sel.pivot(index=["group","file"],columns=["arm","rate"],values="centered_mse")
                assert matrix.notna().all().all()
                group = matrix.groupby(level="group").sum()
                u,v = (group[x].to_numpy() for x in ("aligned",ref))
                indices = rng.integers(0,len(group),size=(3000,len(group)))
                a,b = u[indices].sum(1),v[indices].sum(1)
                lo,hi = np.quantile(100*(1-a/b).mean(1),[.025,.975])
                effect = 100*(1-u.sum(0)/v.sum(0)).mean()
                result.append(dict(zip(keys,tag),checkpoint=step,reference=ref,centered_gain_pct=effect,
                                   group_lo=lo,group_hi=hi,files=len(matrix),groups=len(group)))
    score = target/"paired.csv"
    pd.DataFrame(result).to_csv(score,index=False)
    write(target/"receipt.json",dict(code=sha_file(__file__),probe=sha_file(CORRELATION/"receipt.json"),
            products={score.name:sha_file(score)}))


if __name__=="__main__":
    curves(POINT/"42",LABELS)
    curves(POINT.parent/"signed_donor",SIGNED_LABELS)
    centered()
