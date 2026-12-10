"""Plot all actual leads for both measured sample spacings."""
import argparse
from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from run_innovations import read_json
from screen_sign import OUT, ROOT

LABELS = dict(native="Native DiPred", simple_refit="SimpleRes", frozen_history="Strong history",
              aligned="Aligned sign interactions", mistimed="Mistimed interactions", marginals="Marginal features",
              motion="Motion interaction", old_direction="Previous directional head")


LEAD_NAMES = dict(native="Native DiPred", simple_refit="SimpleRes", fixed_history="Strong history",
                  lead_tangent="Per-lead condition response", block_tangent="Four-lead condition response",
                  lead_point="Per-lead final-field difference", lead_history="Per-lead zero Native")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lead", action="store_true")
    args = p.parse_args()
    source = ROOT / "lead" if args.lead else OUT
    path = ROOT / ("lead_figures" if args.lead else "figures")
    labels = LEAD_NAMES if args.lead else LABELS
    path.mkdir(exist_ok=True)
    physical = source / "physical_leads.csv.gz"
    assert sha_file(physical) == read_json(source / "receipt.json")["products"][physical.name]
    rows = pd.read_csv(physical)
    rows = rows[rows.checkpoint.eq(rows.checkpoint.max()) & rows.arm.isin(labels)]
    result = []
    for rate, p in rows.groupby("rate"):
        curves = p.groupby(["file", "lead", "arm"]).mse.mean().groupby(level=["lead", "arm"]).mean().unstack()
        assert curves.index.to_list() == list(range(1, 21)) and set(curves) == set(labels)
        render(curves, labels, path / f"rate{rate}")
        result.append(curves.assign(rate=rate).reset_index())
    pd.concat(result).to_csv(path / "curves.csv", index=False)
    png = list(path.glob("*.png"))
    assert len(png) == 4 and all(Image.open(path).size == (1500, 600) for path in png)
    write(path / "receipt.json", dict(code=sha_file(Path(__file__)), score=sha_file(source / "receipt.json"),
          products={p.name: sha_file(p) for p in path.iterdir() if p.name != "receipt.json"}))


if __name__ == "__main__":
    main()
