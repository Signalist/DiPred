"""Locate original geometries with within-file preference reversals."""

from pathlib import Path

import pandas as pd

from fit_revision import SCREEN
from score_directions import IDS


HERE = Path(__file__).resolve().parent
METHODS = ("strong_state_history","ordinary_logit","native")


def main():
    columns = [*IDS,"arm","mse","anchor"]
    raw = pd.read_csv(SCREEN/"canonical/physical_leads.csv.gz",usecols=columns)
    raw = raw[raw.anchor.eq("strong_history") & raw.arm.isin(METHODS)]
    x = raw.groupby([*IDS,"arm"]).mse.mean().unstack("arm").dropna()
    assert len(x)==372
    x["ordinary_better"] = x.ordinary_logit.lt(x.strong_state_history)
    x["native_better"] = x.native.lt(x.strong_state_history)
    rows = []
    for (d,r),g in x.groupby(level=["domain","rate"]):
        per_file = g.groupby(level=["role","file"])
        mixed_ordinary = per_file.ordinary_better.nunique().eq(2)
        mixed_native = per_file.native_better.nunique().eq(2)
        rows.append(dict(domain=d,rate=r,files=per_file.ngroups,windows=len(g),
                         ordinary_better=int(g.ordinary_better.sum()),native_better=int(g.native_better.sum()),
                         mixed_ordinary_files=int(mixed_ordinary.sum()),mixed_native_files=int(mixed_native.sum())))
    x.to_csv(HERE/"records/preference_origins.csv")
    pd.DataFrame(rows).to_csv(HERE/"records/preference_inventory.csv",index=False)
    print("Found within-file preference reversals in the existing 372-window protocol.")


if __name__=="__main__":
    main()
