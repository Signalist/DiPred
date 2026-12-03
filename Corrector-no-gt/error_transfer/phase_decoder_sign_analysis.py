"""Summarize measured sign prediction and pool held-window effects across fit seeds."""

import pandas as pd

from .parent_innovation_denoising_score import gain_difference
from .phase_decoder_sign import KEYS, PRIOR, R, REFERENCE_SEED, TAG


def signed_effects(values):
    archive = pd.read_csv(R/f"{PRIOR}_{REFERENCE_SEED}_actions.csv.gz")
    responses = archive.set_index([*KEYS, "action"])["next_held"]
    selected = values[values.arm.str.endswith("_sign")].copy()
    opposite = selected.action.str.replace(r"_(plus|minus)$", lambda m: "_minus" if m[1]=="plus" else "_plus", regex=True)
    selected["reference"] = responses.reindex(pd.MultiIndex.from_frame(selected.assign(action="zero")[[*KEYS, "action"]])).to_numpy()
    selected["opposite"] = responses.reindex(pd.MultiIndex.from_frame(selected.assign(action=opposite)[[*KEYS, "action"]])).to_numpy()
    selected["symmetric"] = .5*(selected.next_held+selected.opposite)-selected.reference
    selected["antisymmetric"] = .5*(selected.opposite-selected.next_held)
    fields = ["reference", "symmetric", "antisymmetric"]
    pooled = selected.groupby(["split", "arm", "condition", "file"])[fields].mean().groupby(
        level=[0,1,2]).mean().groupby(level=[0,1]).mean()
    pooled["symmetric_cost_pct"] = 100*pooled.symmetric/pooled.reference
    pooled["signed_improvement_pct"] = 100*pooled.antisymmetric/pooled.reference
    pooled.to_csv(R/f"{TAG}_even_odd.csv")


def summarize():
    data = pd.read_csv(R/f"{TAG}_skills.csv.gz")
    data["dot"] = data.prediction*data.target
    data["prediction_sq"] = data.prediction**2
    data["target_sq"] = data.target**2
    data["target_abs"] = data.target.abs()
    data["error_sq"] = (data.prediction-data.target)**2
    cols = ["dot", "prediction_sq", "target_sq", "target_abs", "error_sq", "gain_dot"]
    per_file = data.groupby(["split", "arm", "seed", "condition", "file"])[cols].mean()
    by_re = per_file.groupby(level=[0,1,2,3]).mean()
    result = by_re.groupby(level=[0,1,2]).mean()
    pooled = result.groupby(level=[0,1]).mean().assign(seed="combined").set_index("seed", append=True)
    total = pd.concat((result, pooled))
    total["direction_cosine"] = total["dot"]/(total.prediction_sq*total.target_sq)**.5
    total["weighted_sign_agreement_pct"] = 50*(1+total.gain_dot/total.target_abs)
    total["odd_mse_gain_pct"] = 100*(1-total.error_sq/total.target_sq)
    total.to_csv(R/f"{TAG}_skills_summary.csv")

    values = pd.read_csv(R/f"{TAG}_selections.csv.gz")
    signed_effects(values)
    paired = []
    windows = [((role, "all"), sample) for role, sample in values.groupby("split")]
    windows.extend(values.groupby(["split", "t"]))
    for (split, timestep), sample in windows:
        for metric in ("current_full", "next_held", "next_full"):
            tab = sample.groupby(["condition", "file", "arm"])[metric].mean().unstack()
            comparisons = [(arm, "zero") for arm in tab.columns if arm!="zero"]
            for label in ("full", "sign"):
                comparisons.append((f"decoder_{label}", f"final_{label}"))
                if f"peer_{label}" in tab:
                    comparisons.append((f"decoder_{label}", f"peer_{label}"))
            for arm, control in comparisons:
                result = gain_difference((-tab).assign(field_energy=tab[control]), arm, control)
                paired.append(dict(split=split, t=timestep, metric=metric, arm=arm, control=control, **result))
    result = pd.DataFrame(paired)
    result.to_csv(R/f"{TAG}_pooled.csv", index=False)
    print(total[["direction_cosine", "weighted_sign_agreement_pct", "odd_mse_gain_pct"]].round(5).to_string())
    print(result.query('metric=="next_held" and t=="all" and split=="dev"').round(5).to_string(index=False))


if __name__=="__main__":
    summarize()
