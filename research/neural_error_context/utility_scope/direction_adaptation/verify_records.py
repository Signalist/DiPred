"""Check the local publication bundle without opening any velocity records."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
RUNS = ("screen", "constrained", "checked", "held_numerical_cylinder",
        "held_numerical_fsi", "size_matched", "condition_low", "condition_high")
ID = ["role", "domain", "file", "member", "origin", "rate", "seed", "arm"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def check_physical(path):
    data = pd.read_csv(path)
    assert not data.duplicated(ID + ["lead"]).any(), path
    assert data.lead.between(1, 20).all(), path
    assert np.isfinite(data.mse).all() and (data.mse >= 0).all(), path
    window = data.groupby(ID)[["lead", "mse", "mean_field", "dynamic"]].agg(
        {"lead": "size", "mse": "mean", "mean_field": "first", "dynamic": "first"})
    assert (window.lead == 20).all(), path
    np.testing.assert_allclose(window.mse, window.mean_field + window.dynamic,
                               atol=1e-10, rtol=4e-6, err_msg=str(path))
    return len(window)


def check_scope(root, scope):
    info = read(root / "adapt_matrix_42_1800_identity.json")
    files = pd.read_csv(root / "source_scope.csv")
    assert files[files.role.isin(["sim_validation", "source_selection", "valid"])].windows.sum() == info["validation"]
    assert files[files.role.isin(["sim_fit", "fit", "train"])].windows.sum() == info["fit"]
    if scope.startswith("held_"):
        assert not files.domain.eq(info["excluded_family"]).any()
    if scope.startswith("condition_"):
        for role, held in info["removed"].items():
            retained = files[files.role.eq(role) & files.domain.eq("numerical_cylinder")]
            assert not (set(retained.file) & {name for name, _ in held})
    return (info["fit"], info["validation"])


def main():
    support = ("sim_fit", "fit", "train", "sim_validation", "source_selection", "valid")
    source = {role: sha(HERE / f"{role}_identity.json") for role in support}
    for role in support:
        material = read(HERE / f"{role}_identity.json")
        assert material["sample_cutoffs"] == [8, 12, 16] and material["known_future_observed_per_cut"] == 4
        assert material["new_native_evaluations"] == 0
        for rel, expected in material["dependencies"].items():
            assert sha(STUDY / rel) == expected, rel
    code = {sha(path) for path in HERE.glob("*.py")}
    code.update(hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest() for path in HERE.glob("*.py.gz"))
    windows, trained_heads = 0, 0
    for scope in RUNS:
        root = HERE / scope
        score = read(root / "score_receipt.json")
        assert score["native_calls_added"] == 0
        for name, expected in score["weights"].items():
            path = root / name
            identity = read(root / f"{path.stem}_identity.json")
            assert sha(path) == expected == identity["checkpoint_sha"], path
            assert score["anchor"] == identity["center"], path
            assert identity.get("episodes", source) == source, path
            for key in ("adaptation_code", "run_code", "validation_response_code"):
                assert key not in identity or identity[key] in code, (path, key)
            trace = pd.read_csv(root / f"{path.stem}_training.csv")
            assert len(trace) == 1801 and identity["trained"] == 1800, path
            assert trace.zero_step_rounding.iloc[0] <= 1e-7 and trace.body_gradient.iloc[1:6].max() > 0, path
            trained_heads += 1
        windows += check_physical(root / "physical_leads.csv.gz")
    assert trained_heads == 21
    assert check_scope(HERE / "screen", "screen") == (2199, 372)
    assert check_scope(HERE / "size_matched", "size_matched") == (1815, 308)
    assert check_scope(HERE / "held_numerical_cylinder", "held_numerical_cylinder") == (1815, 308)
    for scope in ("held_numerical_fsi", "condition_low", "condition_high"):
        check_scope(HERE / scope, scope)
    for scope in ("screen", "checked"):
        directory = HERE / scope
        windows += check_physical(directory / "development" / "physical_leads.csv.gz")
        replay = read(directory / "development" / "scope.json")
        assert replay["new_confirmation_records"] == replay["extra_native_calls"] == 0
        figures = list((directory / "figures").glob("*.png"))
        assert len(figures) == 22, directory
        for file in figures:
            with Image.open(file) as image:
                assert image.width * 2 == image.height * 5, file
    chronology = read(HERE / "screen" / "issue_audit.json")
    assert chronology["target_forecast_labels_absent"] and chronology["independent_samples"]
    for check in chronology["chronology"]:
        assert check["forecast_inputs_unchanged"] and check["post_support_unchanged"]
        assert check["signed_observed_moment_delta"] > 0
    issue = pd.read_csv(HERE / "screen" / "issue_audit.csv").set_index("arm")
    assert issue.denoises.to_dict() == {"adapt_matrix": 4, "adapt_history": 0}
    assert (issue.matched_batch_max == 0).all()
    print(f"Verified {trained_heads} checkpoints, {windows} scored arm-windows and 44 figures.")


if __name__ == "__main__":
    main()
