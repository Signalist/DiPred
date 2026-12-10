"""Decompose the two issued routes' risks at their predeclared stage boundaries."""

from pathlib import Path

import numpy as np
import pandas as pd

from fit_phase import GZIP, save, trusted
from kinematics_data import digest

from score_history_route import OUT as RISKS
from fit_local_transition import HERE

OUT = HERE/"stage_attribution"
ARMS = {
    "base": ("history_endpoint", "signed_selector"),
    "first": ("history_staged_scalar", "early_axis_scalar"),
    "continued": ("history_staged", "causal_direct"),
}
METRICS = ("mse","dynamic","lag1","lag4","first","early5","late5")


def run():
    OUT.mkdir(exist_ok=True)
    trusted(RISKS,"files.csv.gz")
    data = pd.read_csv(RISKS/"files.csv.gz",dtype={"seed":str}).query('checkpoint==480')
    index = ["domain", "panel", "seed", "file"]
    book = []
    for metric in METRICS:
        risk = data.pivot(index=index,columns="arm",values=metric)
        delta = pd.DataFrame({k:risk[h]-risk[n] for k,(h,n) in ARMS.items()})
        baseline_risk = risk[ARMS["continued"][0]]
        inc = delta.assign(first_change=delta["first"]-delta.base,
                           continuation_change=delta.continued-delta["first"],reference=baseline_risk)
        np.testing.assert_allclose(inc.base+inc.first_change+inc.continuation_change,inc.continued)
        book.append(inc.reset_index().assign(metric=metric))
    table = pd.concat(book,ignore_index=True)
    table.to_csv(OUT/"files.csv.gz",index=False,compression=GZIP)
    s = table.groupby(["domain","panel","seed","metric"]).mean(numeric_only=True)
    for metric in ("base","continued","first_change","continuation_change"):
        s[f"{metric}_pct_of_history_final"]=100*s[metric]/s.reference
    s["base_pct_of_gap"]=100*s.base/s.continued
    a=s.reset_index()
    a.to_csv(OUT/"summary.csv",index=False)
    save(OUT,code=digest(Path(__file__)),point_scores=digest(RISKS/"receipt.json"),
         stage_arithmetic_only=True,updates=0,new_native_denoises=0,new_confirmation_opened=0)
    print(a.query('domain!="source" and seed=="mean_seed" and metric=="mse"')[
        ["panel","base_pct_of_history_final","first_change_pct_of_history_final","continuation_change_pct_of_history_final",
         "continued_pct_of_history_final","base_pct_of_gap"]].round(4).to_string(index=False))


if __name__=="__main__":
    run()
