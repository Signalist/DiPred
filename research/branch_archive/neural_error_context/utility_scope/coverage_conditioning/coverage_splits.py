"""Construct the same-file, equal-count cylinder interventions."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
CYLINDER = "numerical_cylinder"
DESIGNS = ("near", "blocked")


def file_table(frame):
    files = frame.loc[frame.domain.eq(CYLINDER), ["file", "group"]].drop_duplicates().copy()
    files["re"] = pd.to_numeric(files.pop("group"), errors="raise")
    assert not files.file.duplicated().any()
    return files.sort_values(["re", "file"]).reset_index(drop=True)


def designs(train, validation):
    sources, queries = file_table(train), file_table(validation)
    assert len(sources) == 48 and len(queries) == 8
    assert set(sources.file).isdisjoint(queries.file)
    splits = {}
    for fold in range(4):
        hold = queries.iloc[2 * fold:2 * fold + 2]
        centre = np.log(hold.re).mean()
        nearest = sources.assign(distance=(np.log(sources.re) - centre).abs())
        nearest = set(nearest.sort_values(["distance", "file"]).head(14).file)
        remote = set(sources.file) - nearest
        order = lambda name: hashlib.sha256(f"covered-gap-{fold}/{name}".encode()).hexdigest()
        near_excluded = sorted(remote, key=order)[:14]
        names = set(hold.file)
        hold_window = validation.domain.eq(CYLINDER) & validation.file.isin(names)
        v = np.flatnonzero(~hold_window)
        assert len(v) == 356 and hold_window.sum() == 16
        for design, remove in (("near", near_excluded), ("blocked", sorted(nearest))):
            remove_window = train.domain.eq(CYLINDER) & train.file.isin(remove)
            index = np.flatnonzero(~remove_window)
            counts = train.loc[remove_window].groupby(["file", "rate"]).size()
            assert len(index) == 2087 and counts.eq(4).all() and len(counts) == 28
            splits[fold, design] = index, v, dict(
                fold=fold, design=design, query_files=sorted(names), query_re=list(map(int, hold.re)),
                excluded_training_files=sorted(remove), local_training_files=sorted(nearest),
                min_train_log_re_distance={
                    row.file: float((np.log(sources.loc[~sources.file.isin(remove), "re"]) - np.log(row.re)).abs().min())
                    for row in hold.itertuples(index=False)
                },
                training_windows=len(index), selection_windows=len(v), query_outside_fit_and_selection=True,
            )
    return splits


def source_fold(meta):
    # This selector only prepares an out-of-file training covariate.
    keys = list(zip(meta.domain, meta.file))
    by_file = {key: hashlib.sha256(f"observation-bank/{key[0]}/{key[1]}".encode()).digest()[0] % 4
               for key in set(keys)}
    return np.array([by_file[key] for key in keys])
