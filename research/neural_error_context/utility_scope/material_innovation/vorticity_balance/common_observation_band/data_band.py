"""The registered cross-fit windows, shared by the frozen audit and learned state fit."""

import pandas as pd

from band_geometry import choose, overlap, source_summary
from fit_horizon_state import open_cache
from fit_joint_modalities import numeric
from fit_medium_transfer import load_fold, numerically_issued
from initial_inputs import fields, sources
from medium_matching import matched_ids, pair_windows, summarize
from ridge_data import FOLDS


class MatchedWindows:
    def __init__(self):
        p, groups, middle, measured_proof = sources()
        bank = fields((*p.values(), middle))
        self.measured = (p, groups, middle, bank, open_cache())
        panels, encoded, source, experts, numerical_proof = numeric()
        self.numerical = (panels, encoded, source, experts, numerically_issued())
        self.provenance = dict(measured=measured_proof, numerical=numerical_proof)

    def fold(self, index):
        a, b, targets = load_fold(index, FOLDS[index], self.measured, self.numerical)
        matches, table = pair_windows(summarize(a.data), summarize(b.data), index)
        size = len(a.data["rows"])
        roster = matched_ids(matches, size)
        parts = []
        for packet, ids in ((a.data, roster["measured"]),
                            (b.data, [i-size for i in roster["numerical"]])):
            parts.append(dict(rows=packet["rows"].iloc[ids], x=packet["x"][ids]))
        spectrum = pd.concat([source_summary(p, scope, index) for p, scope in zip(parts, ("measured", "numerical"))])
        cutoff, levels = choose(spectrum)
        return a, b, targets, matches, table, cutoff, spectrum, levels.assign(fold=index), overlap(spectrum).assign(fold=index)
