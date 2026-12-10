"""Build report tables from the scored, original-paired physical results."""

import pandas as pd

from fit_phase import save
from kinematics_data import digest
from score_mixed_piv import HERE, OUT as SCORES, PIV, SCOPES

OUT = HERE / "summary"
KEYS = ["domain", "panel", "checkpoint", "rate", "seed"]


def split_decomposition(r):
    parts = []
    for name in ("mean_field", "dynamic"):
        current = r[r.metric.eq(name)]
        parts.append(current.set_index([*KEYS, "arm", "reference"])[["candidate_mse","reference_mse"]]
                     .rename(columns=lambda k: name+"_"+k))
    base = r[r.metric.eq("mse")].set_index([*KEYS,"arm","reference"]).join(parts,how="inner")
    for name in ("mean_field", "dynamic"):
        base[name+"_contribution_pct"] = 100*(base[name+"_reference_mse"]-base[name+"_candidate_mse"])/base.reference_mse
    total = base.mean_field_contribution_pct+base.dynamic_contribution_pct
    assert (total-base.effect_pct).abs().max() < .01
    return base.reset_index()


def run():
    OUT.mkdir(exist_ok=True)
    r, receipts = [], {}
    for label, scopes in (("repeat",SCOPES),("resample",("source_released",*PIV))):
        for scope in scopes:
            base = SCORES / label / scope
            p = pd.read_csv(base/"paired.csv", dtype={"seed":str})
            wanted = p[(p.rate=="pooled") & p.arm.eq("full_one_native") &
                       p.reference.isin(("native","simple","simple_refit","strong_direct","direct","frozen_split",
                                         "numeric_one_native","full_parallel_native","resample_one_native","empirical",
                                         "fforma12","history_learned","prior_signed","measured_mean",
                                         "published_expanded_motion","published_expanded_signed"))]
            r.append(wanted.assign(analysis=label,scope=scope))
            receipts[f"{label}/{scope}"] = digest(base/"receipt.json")
    table = pd.concat(r,ignore_index=True)
    table.to_csv(OUT/"selected_contrasts.csv",index=False)
    splits = []
    for key,g in table.groupby(["scope","analysis"]):
        splits.append(split_decomposition(g.drop(columns=["scope","analysis"])).assign(scope=key[0],analysis=key[1]))
    pd.concat(splits,ignore_index=True).to_csv(OUT/"window_and_dynamic_contribution.csv",index=False)
    save(OUT, inputs=receipts)


if __name__ == "__main__":
    run()
