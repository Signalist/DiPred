"""Score the matched chronological, reordered, and zero-Native PIV forecasts."""

from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file, write
from fit_measured_scope import OUT as BASE, SEEDS, STEPS
from fit_piv_native import ARMS, OUT as FIT
from physical_scores import fit_scores
from score_components import checked


def run():
    rows = []
    bindings = {}
    for seed in SEEDS:
        for root in (BASE, FIT):
            directory = root / str(seed)
            rows.append(checked(directory, "physical_leads.csv.gz"))
            bindings[f"{root.name}/{seed}"] = sha_file(directory / "receipt.json")
    forecast = pd.concat(rows, ignore_index=True)
    pairs = [("expanded_signed", ref) for ref in ARMS]
    pairs += [("strict_signed", "strict_blank"), ("strict_blank", "expanded_blank")]
    pairs += [(arm, "measured_mean") for arm in ARMS]
    out = Path(__file__).resolve().parent / "piv_native_score"
    out.mkdir(exist_ok=True)
    paired = out / "paired.csv"
    table = fit_scores(forecast, pairs, STEPS)
    table.to_csv(paired, index=False)
    write(out / "receipt.json", dict(code=sha_file(__file__), fits=bindings,
          new_native_denoises=0, new_confirmation_opened=0,
          products={paired.name: sha_file(paired)}))
    primary = table.query("view=='full' & rate==0 & metric=='mse' & checkpoint==480")
    print(primary[["scope", "arm", "reference", "effect_pct", "file_lo", "file_hi",
                   "group_lo", "group_hi"]].round(6).to_string(index=False))


if __name__ == "__main__":
    run()
