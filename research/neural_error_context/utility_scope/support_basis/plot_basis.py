"""Plot exact-window physical MSE and Native-relative improvement on every lead."""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "support_match"))
from plot_support import render

LABELS = {
    "native": "Native DiPred", "simple_refit": "SimpleRes refit",
    "strong_direct": "Strong direct", "fforma6": "History FFORMA6",
    "ridge": "Ordinary ridge", "affine_base": "Frozen affine center",
    "signed": "Signed errors", "magnitude": "Unsigned errors", "motion": "Observed motion",
}

def main():
    existing = pd.read_csv(HERE.parent / "spatial_evaluation/lead_scores_base1200.csv.gz")
    old = existing.loc[existing.scope.eq("registered"), ["role","domain","arm","lead","mse"]]
    current = pd.read_csv(HERE / "curves.csv")
    figures = HERE / "figures"
    figures.mkdir(exist_ok=True)
    for (role, domain), fields in current.groupby(["role","domain"]):
        ref = old[(old.role == role) & (old.domain == domain)]
        take = pd.concat([fields, ref], ignore_index=True)
        take = take[take.arm.isin(LABELS)]
        plot = take.pivot(index="lead", columns="arm", values="mse")
        render(plot, LABELS, figures / f"{role}_{domain}")

if __name__ == "__main__":
    main()
