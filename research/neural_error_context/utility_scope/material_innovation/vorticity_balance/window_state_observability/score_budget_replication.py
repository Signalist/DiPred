"""Compare 480 and 960 updates over three seeds on the identical physical windows."""

from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from extend_mixed_budget import paired
from fit_temporal_coverage import OUT
from regime_data import CENTER
from score_components import checked

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 7, 109)


def main():
    folders = [ROOT / f"budget_seed{s}" for s in SEEDS]
    after = pd.concat([checked(p, "physical_leads.csv.gz") for p in folders], ignore_index=True)
    prior = pd.concat([checked(OUT / str(s), "physical_leads.csv.gz") for s in SEEDS], ignore_index=True)
    table = paired(prior, after)
    dest = ROOT / "budget_score"
    dest.mkdir(parents=True, exist_ok=True)
    table.to_csv(dest / "paired.csv", index=False)
    names = {
        "native": "Native DiPred", CENTER: "Released strongest forecast", "source_history": "Fixed source two directions",
        "mixed_signed_short": "Mixed signed 480 updates", "mixed_signed": "Mixed signed 960 updates",
        "mixed_blank": "Mixed blank 960 updates", "expanded_signed": "Endpoint signed 960 updates",
    }
    refs = prior[prior.checkpoint.eq(0) & prior.arm.isin(("native", CENTER, "source_history"))]
    short = prior[prior.checkpoint.eq(480) & prior.arm.eq("mixed_signed")].assign(arm="mixed_signed_short")
    all_fields = pd.concat([refs, short, after[after.arm.isin(names)]], ignore_index=True)
    leads = []
    for (scope, rate), data in all_fields.groupby(["scope", "rate"]):
        rows = data.groupby(["file", "arm", "lead"]).mse.mean().groupby(level=["arm", "lead"]).mean().unstack("arm")
        assert rows.index.tolist() == list(range(1, 21))
        render(rows, names, dest / f"{scope}_{rate}")
        leads.append(rows.reset_index().assign(scope=scope, rate=rate))
    pd.concat(leads, ignore_index=True).to_csv(dest / "curves.csv", index=False)
    figures = sorted(dest.glob("*.png"))
    assert len(figures) == 16 and all(Image.open(p).size == (1500, 600) for p in figures)
    write(dest / "receipt.json", dict(code=sha_file(__file__), steps=[480, 960],
          fits={str(s): sha_file(p / "receipt.json") for s, p in zip(SEEDS, folders)},
          controls={str(s): sha_file(OUT / str(s) / "receipt.json") for s in SEEDS},
          new_native_denoises=0, new_confirmation_opened=0,
          products={x.name: sha_file(x) for x in (*figures, dest / "paired.csv", dest / "curves.csv")}))
    print(table.query("rate==0 & arm=='mixed_signed' & metric=='mse'")[
          ["scope", "reference", "effect_pct", "file_lo", "file_hi", "group_lo", "group_hi"]]
          .round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
