"""Verify locked identities and independently recalculate the headline from raw physical leads."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch

import flow
from issue_prospective_band import ISSUE, paths, validate_issue
from kinematics_data import digest
from register_prospective_band import HERE, LOCK
from run_innovations import read_json, write
from score_prospective_band import OUT, TARGET
from state_data import OUT as ORIGINAL


def main():
    cache, targets = paths()
    issuance = validate_issue(cache)
    target = read_json(TARGET)
    score = read_json(OUT / "receipt.json")
    parts = read_json(HERE / "attribution" / "receipt.json")
    for record in (target, score, parts):
        assert record["issue"] == digest(ISSUE)
    assert target["tensor"] == digest(targets)
    for root, record in ((OUT, score), (HERE / "attribution", parts)):
        assert record["target"] == digest(TARGET)
        assert all(digest(root/k) == v for k, v in record["products"].items())

    protocol = read_json(flow.PROTOCOL)
    native = read_json(ORIGINAL / "cache.json")
    assert protocol["frozen"]["packaged_checkpoint_sha256"] == issuance["native_checkpoint"]
    assert native["files"][flow.CHECKPOINT.name] == issuance["native_checkpoint"]
    assert native["sampler"] == issuance["native_steps"]
    ck = torch.load(flow.CHECKPOINT, map_location="cpu", weights_only=False)
    normal = {k: ck["normalization"][k].flatten().tolist() for k in ("mean", "std")}
    assert normal == native["normalization"]

    raw = pd.read_csv(OUT / "physical_leads.csv.gz")
    window = ["file", "boundary", "member", "rate", "arm", "seed"]
    assert len(raw) == score["raw_leads"]
    assert not raw.duplicated(window + ["lead"]).any()
    assert raw.groupby(window).lead.agg(lambda a: set(a) == set(range(1, 21))).all()
    windows = raw[["file", "boundary", "member", "rate"]].drop_duplicates()
    assert len(windows) == issuance["windows"] and windows.groupby("file").size().eq(4).all()

    files = raw.groupby(["group", "file", "arm"]).mse.mean().unstack()
    headline = pd.read_csv(OUT / "paired.csv").query(
        'panel == "registered" and scope == "full_20" and rate == 0 and seed == 0 and metric == "mse"'
    ).set_index("reference")
    reference = files.columns.drop("full")
    pooled = 100*(1-files.full.mean()/files[reference].mean())
    np.testing.assert_allclose(pooled, headline.loc[reference, "effect_pct"], atol=2e-6, rtol=0)
    measured = pd.read_csv(OUT / "curves.csv")
    curves = raw.groupby(["file", "rate", "arm", "lead"]).mse.mean().groupby(["rate", "arm", "lead"]).mean()
    t = measured.loc[measured.panel.eq("registered")].set_index(curves.index.names).mse.reindex(curves.index)
    np.testing.assert_allclose(curves, t, rtol=1e-7, atol=1e-10)
    figures = {name: list(Image.open(OUT/name).size) for name in score["products"] if name.endswith(".png")}
    assert len(figures) == 8 and all(x == [1500, 600] for x in figures.values())

    by_group = files.groupby(level="group").mean()
    group = by_group[["full", "fit_blend", "strict_full", "low_only", "history_linear_detail"]].copy()
    for k in group.columns.drop("full"):
        group[f"gain_vs_{k}_pct"] = 100*(1-group.full/group[k])
    group_name = HERE / "reynolds.csv"
    group.assign(files=files.groupby(level="group").size()).to_csv(group_name)
    write(HERE / "verification.json", dict(code=digest(Path(__file__)), issue=digest(ISSUE),
          manifest=digest(LOCK), target=digest(TARGET), score=digest(OUT / "receipt.json"),
          attribution=digest(HERE / "attribution" / "receipt.json"), reynolds_table=digest(group_name),
          native_checkpoint=issuance["native_checkpoint"], native_normalization=normal,
          native_protocol=digest(flow.PROTOCOL), archived_sampler_and_normalization=digest(ORIGINAL / "cache.json"),
          native_source=digest(Path(flow.__file__)), physical_leads=20, figures=figures,
          independently_verified_headline_contrasts=len(reference)))


if __name__ == "__main__":
    main()
