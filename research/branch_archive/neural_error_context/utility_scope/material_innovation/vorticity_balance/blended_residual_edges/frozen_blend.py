"""Reuse the previously fitted physical blend without inspecting any future targets."""

from pathlib import Path

import pandas as pd

from score_components import checked

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "frozen_anchor_residual" / "history_complement"
BASE = "frozen_blend"


def weights():
    table = checked(PREVIOUS, "source_weights.csv")
    table = table[table.medium.isin(("piv", "cfd"))].set_index(["medium", "fold", "rate"]).weight
    assert len(table) == 12 and table.index.is_unique and table.between(0, 1).all()
    return table


def blend(series, h, p, meta):
    m = pd.MultiIndex.from_frame(meta[["medium", "fold", "rate"]])
    a = h.new_tensor(series.loc[m].to_numpy())[:, None, None, None, None]
    return h + a * (p - h)
