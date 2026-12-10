"""Draw the controlled-cylinder curves from all twenty actual lead scores."""

import argparse
from pathlib import Path

import pandas as pd

from analyze_alignment import render


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    root = parser.parse_args().report
    curves = pd.read_csv(root/"curves.csv")
    controlled = curves[curves.domain.eq("numerical_controlled_cylinder")]
    full = controlled.pivot(index="lead",columns="arm",values="mse")
    labels = dict(native="Native DiPred", simple_refit="Frozen SimpleRes", prior_final="Strong point",
                  native_basis="Native local basis", history_basis="History local basis",
                  displaced_basis="Displaced basis", direct_field="Native direct field")
    render(full,labels,root/"canonical_numerical_controlled_cylinder_canonical")
