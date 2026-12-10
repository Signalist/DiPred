"""Diagnose risk across unseen condition pairs without changing forecast fields."""

import numpy as np
import pandas as pd

from coverage_splits import HERE


FEATURES = {
    "intercept": (),
    "activity": ("observed_activity",),
    "distance": ("coverage_blocked",),
    "both": ("observed_activity", "coverage_blocked"),
}
TARGETS = ("excess_over_center", "mse_penalty")


def predict(train, test, target, features):
    y = train[target].to_numpy()
    avg = y.mean()
    if not features:
        return np.full(len(test), avg)
    x = train[list(features)].to_numpy()
    mean = x.mean(0)
    sd = x.std(0).clip(1e-6)
    x = (x - mean) / sd
    probe = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (y - avg))
    return avg + ((test[list(features)].to_numpy() - mean) / sd) @ probe


def run():
    observed = pd.read_csv(HERE / "screen" / "coverage_by_file.csv")
    windows = [(0, observed.groupby(["fold", "file"], as_index=False).mean(numeric_only=True)),
               *list(observed.groupby("rate"))]
    data = []
    for rate, table in windows:
        assert table.file.nunique() == 8
        for fold, held in table.groupby("fold"):
            train = table[table.fold.ne(fold)]
            assert len(held) == 2 and len(train) == 6 and set(held.file).isdisjoint(train.file)
            for target in TARGETS:
                for features, columns in FEATURES.items():
                    result = predict(train, held, target, columns)
                    for name, truth, forecast in zip(held.file, held[target], result):
                        data.append(dict(rate=rate, fold=fold, file=name, target=target, features=features,
                                         truth=truth, prediction=forecast))
    raw = pd.DataFrame(data)
    raw.to_csv(HERE / "risk_probe_files.csv", index=False)
    raw["absolute_error"] = (raw.truth - raw.prediction).abs()
    raw["squared_error"] = (raw.truth - raw.prediction) ** 2
    raw["sign_correct"] = (raw.truth >= 0) == (raw.prediction >= 0)
    scores = raw.groupby(["rate", "target", "features"])[
        ["absolute_error", "squared_error", "sign_correct"]].mean().reset_index()
    scores.to_csv(HERE / "risk_probe_summary.csv", index=False)
    print(scores.to_string(index=False))


if __name__ == "__main__":
    run()
