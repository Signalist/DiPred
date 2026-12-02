"""Two real observation phases and their independently measured target differences."""
from collections import Counter

import numpy as np


SHIFT = 5


def sample_pairs(records, rng, batch):
    if batch < 2 or batch % 2:
        raise ValueError("phase pairs require an even batch")
    count = Counter(row["re"] for row in records)
    weights = np.array([1 / count[row["re"]] for row in records])
    idx = rng.choice(len(records), batch // 2, p=weights / weights.sum())
    result = []
    for i in idx:
        row = records[i]
        last = row["frames"] - (220 + SHIFT)
        if last < 0:
            raise ValueError("trajectory too short for both full rollouts")
        early = 4 * int(rng.integers(last // 4 + 1))
        result.extend((dict(row, start=early), dict(row, start=early + SHIFT)))
    return result


def phase_losses(pred, truth, case_weight):
    """Both forecasts receive gradients from distinct measured future targets."""
    early, late = pred[::2], pred[1::2]
    y_early, y_late = truth[::2], truth[1::2]
    average_error = ((early - y_early) + (late - y_late)) * 0.5
    change_error = ((late - early) - (y_late - y_early)) * 0.5
    pair_weight = (case_weight[::2] + case_weight[1::2]) * 0.5
    axes = (1, 2, 3, 4)
    common = (average_error.square().mean(axes) * pair_weight).mean()
    change = (change_error.square().mean(axes) * pair_weight).mean()
    return common, change
