"""Summarize effective coupling, ranked offline reach and all forecast leads."""

from probe_interaction import BASE, DRIVEN, OUT as AUDIT, ROOT

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from fit_horizon_state import save_receipt
from score_components import checked

OUT = ROOT / "summary"
LABELS = {
    "native": "Native DiPred",
    "simple_refit": "SimpleRes refit",
    "pure_history": "Strict history",
    "dipred_expert": "DiPred-conditioned expert",
    BASE: "Frozen blend",
    "expert_momentum": "Expert momentum (offline)",
    "linear_momentum": "Linear endpoint momentum (offline)",
    "blend_momentum": "Blend momentum (offline)",
    "both_endpoint_momenta": "Two endpoint directions (offline)",
    "blend_interaction": "Endpoints and interaction (offline)",
}


def summarize_energy(reach):
    key = ["split", "medium", "rate"]
    ratios = reach.assign(
        active=reach.comparable_tiles.gt(0),
        endpoint_case=reach.expert_weight.isin((0.0, 1.0)),
    )
    effects = []
    columns = ("active", "endpoint_case", "interaction_energy", "endpoint_momentum_energy", "comparable_tiles")
    for category, source in ratios.groupby(key):
        unit = source.groupby("file")[list(columns)].mean().mean()
        power_ratio = unit.interaction_energy / unit.endpoint_momentum_energy
        effects.append(dict(zip(key, category), **unit.to_dict(), interaction_energy_fraction=power_ratio,
                            trajectories=source.file.nunique(), windows=len(source),
                            max_identity_error=source.split_identity_max.max()))
    return pd.DataFrame(effects)


def active_contrasts(points, design):
    keys = ["scope", "fold", "file", "rate", "boundary"]
    cfd_scope, piv_scope = "original_endpoints", "measured_original"
    condition = design[design.split.eq("held")].assign(scope=design.medium.map({"piv": piv_scope, "cfd": cfd_scope}))
    condition = condition[keys + ["mixture_active"]]
    assert not condition[keys].duplicated().any()
    by_window = points.groupby([*keys, "arm"]).mse.mean().unstack("arm").reset_index()
    all_rows = by_window.merge(condition, on=keys, validate="one_to_one")
    targets = ("blend_interaction", "reversed_interaction", "persistence_interaction")
    output = []
    for (scope, rate, active), panel in all_rows.groupby(["scope", "rate", "mixture_active"]):
        obs = panel.groupby("file")[list(targets)+["both_endpoint_momenta", "blend_momentum", "linear_momentum"]].mean()
        stats = 100*(1-obs[list(targets)].div(obs["both_endpoint_momenta"], axis=0))
        last = 100*(1-obs["blend_momentum"]/obs["linear_momentum"])
        output.append(dict(scope=scope, rate=rate, active=active, windows=len(panel), files=len(obs),
                           blend_momentum_vs_linear_pct=last.mean(), **stats.mean().to_dict()))
        if not active:
            assert np.allclose(stats, 0, rtol=0, atol=1e-6)
    return pd.DataFrame(output)


def run():
    OUT.mkdir(exist_ok=True)
    points = checked(AUDIT, "physical_leads.csv.gz")
    design = checked(AUDIT, "basis_energy.csv.gz")
    external = DRIVEN / "42_240"
    references = checked(external, "physical_leads.csv.gz")
    other = set(LABELS).difference(points.arm.unique())
    curves = pd.concat((points[points.arm.isin(LABELS)], references[references.arm.isin(other)]), ignore_index=True)
    complete = []
    for (scope, rate), panel in curves.groupby(["scope", "rate"]):
        per_file = panel.groupby(["file", "arm", "lead"]).mse.mean()
        by_lead = per_file.groupby(level=["arm", "lead"]).mean().unstack("arm")
        render(by_lead, LABELS, OUT/f"{scope}_{rate}")
        complete.append(by_lead.reset_index().assign(scope=scope, rate=rate))
    pd.concat(complete, ignore_index=True).to_csv(OUT/"curves.csv", index=False)
    energy = summarize_energy(design)
    energy.to_csv(OUT/"basis_energy_summary.csv", index=False)
    active = active_contrasts(points, design)
    active.to_csv(OUT/"active_interaction.csv", index=False)
    plots = sorted(OUT.glob("*.png"))
    assert len(plots)==8
    for plot in plots:
        with Image.open(plot) as image:
            assert image.size==(1500,600)
    save_receipt(OUT, "receipt.json", code=sha_file(__file__), input=sha_file(AUDIT/"receipt.json"),
                 reference=sha_file(external/"receipt.json"), new_native_denoises=0, new_confirmation_opened=0)
    print(energy.round(8).to_string(index=False))
    print(active.round(6).to_string(index=False))


if __name__=="__main__":
    run()
