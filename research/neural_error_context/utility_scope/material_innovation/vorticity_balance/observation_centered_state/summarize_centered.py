"""Save source-versus-held risks, translation energies and complete lead curves."""

from fit_centered import BASE, CENTERED, DRIVEN, OUT as FIT, REGISTER, ROOT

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
    BASE: "Frozen strong blend",
    "readout_direct": "Direct residual readout",
    "rollout_residual": "Residual rollout",
    CENTERED["rollout_physical"]: "Observation-centered velocity",
    CENTERED["rollout_motion"]: "Observation-centered matched motion",
}
MEASURES = ["mse", "first", "early5", "late5"]
MEDIUM = {"measured_original": "piv", "original_endpoints": "cfd"}


def file_averages(raw, rows, columns):
    per_trajectory = raw.groupby([*rows, "file"])[columns].mean()
    return per_trajectory.groupby(level=rows).mean()


def risk_summary(source, held):
    names = ("fold", "medium", "rate", "arm")
    compact = held[held.arm.isin((*REGISTER, BASE))].assign(medium=held.scope.map(MEDIUM))
    scores = []
    for split, values in (("source", source), ("held", compact)):
        assert values.medium.notna().all()
        folded = file_averages(values, names, MEASURES)
        rates = folded.groupby(level=["medium", "rate", "arm"]).mean()
        total = rates.groupby(level=["medium", "arm"]).mean().reset_index().assign(rate=0)
        by_rate = pd.concat((rates.reset_index(), total), ignore_index=True)
        scores.append(by_rate.assign(split=split))
    all_scores = pd.concat(scores, ignore_index=True)
    key = ["split", "medium", "rate"]
    baseline = all_scores[all_scores.arm.eq(BASE)][key + ["mse"]]
    result = all_scores.merge(baseline.rename(columns={"mse": "blend_mse"}), on=key,
                              validate="many_to_one")
    return result.assign(effect_pct=100 * (1 - result.mse / result.blend_mse))


def build_curves(held):
    references = checked(DRIVEN / "42_240", "physical_leads.csv.gz")
    reference_arms = ("native", "simple_refit")
    available = pd.concat((held, references[references.arm.isin(reference_arms)]), ignore_index=True)
    scores = available[available.arm.isin(LABELS)]
    results = []
    for (scope, rate), panel in scores.groupby(["scope", "rate"]):
        by_lead = file_averages(panel, ["arm", "lead"], ["mse"]).mse.unstack("arm")
        assert by_lead.index.tolist() == list(range(1, 21))
        render(by_lead, LABELS, OUT / f"{scope}_{rate}")
        results.append(by_lead.reset_index().assign(scope=scope, rate=rate))
    return pd.concat(results, ignore_index=True)


def run():
    OUT.mkdir(exist_ok=True)
    held = checked(FIT, "physical_leads.csv.gz")
    source = checked(FIT, "source_mse.csv.gz")
    risk_summary(source, held).to_csv(OUT / "risk_by_split.csv", index=False)
    energy = checked(FIT, "translation_energy.csv.gz")
    cols = ["bias_power", "absolute_power", "centered_power", "residual_power"]
    aggd = file_averages(energy, ["fold", "split", "medium", "rate"], cols)
    stats = aggd.groupby(level=["split", "medium", "rate"]).mean().reset_index()
    stats["bias_over_residual_power"] = stats.bias_power / stats.residual_power
    stats.to_csv(OUT / "translation_energy.csv", index=False)
    build_curves(held).to_csv(OUT / "curves.csv", index=False)
    figures = sorted(OUT.glob("*.png"))
    assert len(figures) == 8
    for path in figures:
        with Image.open(path) as image:
            assert image.size == (1500, 600)
    save_receipt(OUT, "receipt.json", code=sha_file(__file__), fit=sha_file(FIT / "receipt.json"),
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    run()
