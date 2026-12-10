"""Freeze additional numerical-cylinder files from provenance and time metadata only."""

import argparse
from collections import defaultdict
from decimal import Decimal
import json
from pathlib import Path

import numpy as np
import pandas as pd

from kinematics_data import digest
from observed_balance import grid
from utility_scope.cohorts.reserve_panel import canon, metarows, readreg

HERE = Path(__file__).resolve().parent
VORTICITY = HERE.parent
CAMPAIGN = HERE.parents[3]
COHORTS = CAMPAIGN / "utility_scope/cohorts"
HISTORY = VORTICITY / "forecast/windows.csv"
CALIBRATION = VORTICITY / "correction_confidence/transfer_freeze.json"
RESULT = HERE / "freeze.json"
DOMAIN = "numerical_controlled_cylinder"


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def freeze():
    if RESULT.exists():
        return read()
    inventory = COHORTS / "realpde_remaining_files.csv"
    archived = pd.read_csv(HISTORY)
    used = {canon(f) for f in archived.loc[archived.domain.eq(DOMAIN), "file"]}
    assert len(used) == 43
    groups = archived.groupby("group").panel.agg(lambda p: "fit" if "fit" in set(p) else "development")
    registered, provenance, _ = readreg()
    candidates = pd.read_csv(inventory).fillna("")
    candidates = candidates.loc[candidates.domain.eq(DOMAIN)]
    remaining = defaultdict(list)
    for row in candidates.itertuples(index=False):
        key = canon(row.file)
        if row.status != "adjacent_fit_pool" or row.other_evaluation or key in used:
            continue
        assert row.other_training and not row.old_corrector
        if registered.get(("numerical", "controlled_cylinder", key)):
            continue
        remaining[int(row.group)].append(row)
    metadata = metarows("controlled_cylinder", "numerical")
    reference = archived.iloc[0]
    source = []
    for group, files in sorted(remaining.items()):
        frequency = lambda row: Decimal(Path(row.file).stem.split("_")[1])
        ordered = sorted(files, key=frequency)
        for setting, row in (("low", ordered[0]), ("high", ordered[-1])):
            if setting == "high" and len(ordered) == 1:
                continue
            record = dict(metadata[canon(row.file)])
            assert record["file"] == row.file and record["regular"] and record["dims"][1:] == [128, 256]
            assert np.isclose(record["dt"], .02, atol=2e-5)
            end = 2 * ((record["available_frames"] - 41) // 2)
            assert end - 38 >= 80
            geometry = grid(record)
            assert geometry["x_sha"] == reference.x_coordinate_sha
            assert geometry["y_sha"] == reference.y_coordinate_sha
            assert np.isclose(4 * geometry["raw_dx"], reference.dx)
            assert np.isclose(4 * geometry["raw_dy"], reference.dy)
            source.append(dict(record, panel="new_settings", ends=[38, end], setting=setting,
                               frequency=str(frequency(row)), earlier_group=groups.loc[group],
                               metadata_eligible_settings=len(ordered), previous_adjacent_training=row.other_training,
                               coordinate_audit=geometry))
    assert source and all(canon(x["file"]) not in used for x in source)
    record = dict(domain=DOMAIN, source_data=source, previous_typed_files=len(used),
                  remaining_candidates=sum(map(len, remaining.values())), eligible_groups=sorted(remaining),
                  census_sha256=digest(inventory), previous_cylinder_windows_sha256=digest(HISTORY),
                  previous_registries=provenance, seed_calibration_sha256=digest(CALIBRATION),
                  protocol_sha256=digest(HERE / "PROTOCOL.md"), inventory_code_sha256=digest(Path(__file__)),
                  projected_dx=reference.dx, projected_dy=reference.dy, independent_confirmation_files_opened=0,
                  pretraining_membership="unknown", velocity_read_during_registration=False)
    write(RESULT, record)
    print(len(source), "metadata-frozen files", len(remaining), "Reynolds groups", flush=True)
    return record


def read():
    config = json.loads(RESULT.read_text())
    assert digest(CALIBRATION) == config["seed_calibration_sha256"]
    assert digest(HISTORY) == config["previous_cylinder_windows_sha256"]
    assert digest(HERE / "PROTOCOL.md") == config["protocol_sha256"]
    assert digest(Path(__file__)) == config["inventory_code_sha256"]
    return config


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.parse_args()
    freeze()
