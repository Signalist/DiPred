"""Measure the fitted free field's energy, alignment and actual MSE contribution."""

import argparse
from pathlib import Path

import pandas as pd

from analyze_alignment import paired
from local_data import HERE
from score_directions import IDS


KEYS = IDS + ["seed", "lead"]
FILE = ["role", "domain", "file", "rate", "seed"]


def report(root):
    raw = pd.read_csv(root / "physical_leads.csv.gz", low_memory=False)
    a = raw[raw.arm.eq("local_dynamic")]
    b = raw[raw.arm.eq("pair_at_fitted")]
    z = a.merge(b, on=KEYS, validate="one_to_one", suffixes=("_full", "_pair"))
    assert len(z) == len(a) == len(b)
    z = z[KEYS].assign(
        corrected_mse=z.mse_full, fitted_pair_mse=z.mse_pair, extra_energy=z.free_energy_full,
        extra_alignment=z.lead_dot_full-z.lead_dot_pair, ordinary_fraction=z.ordinary_fraction_full)
    lhs = z.corrected_mse - z.fitted_pair_mse + 2 * z.extra_alignment - z.extra_energy
    assert lhs.abs().max() < 2e-7
    z.to_csv(root / "free_branch_leads.csv.gz", index=False)
    files = z.groupby(FILE)[[c for c in z.columns if c not in KEYS]].mean().reset_index()
    diagnostics = []
    for name, b in files.groupby("domain"):
        risk = b.melt(FILE, value_vars=["corrected_mse", "fitted_pair_mse"], var_name="arm", value_name="mse")
        fit = paired(risk, "mse", "arm", "corrected_mse", "fitted_pair_mse")
        numbers = b[["corrected_mse", "fitted_pair_mse", "extra_energy",
                     "extra_alignment", "ordinary_fraction"]].mean().to_dict()
        diagnostics.append(dict(domain=name, **fit, **numbers))
    pd.DataFrame(diagnostics).to_csv(root / "free_branch_effects.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="+")
    a = p.parse_args()
    for folder in a.root:
        report(folder)
