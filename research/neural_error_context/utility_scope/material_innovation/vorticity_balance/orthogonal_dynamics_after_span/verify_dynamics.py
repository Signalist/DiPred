"""Replay package checks and plot the local arms using the shared physical windows."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from fit_dynamics import MODES, OUT, ROOT
from fit_horizon_state import save_receipt, verify
from fit_links import MODES as LINKS, OUT as LOCAL
from run_innovations import read_json
from score_components import checked
from score_decoder import fit_table
from score_dynamics import NAMES, curves
from score_window import assert_common

LEADS = list(range(1, 21))
WINDOW = ["scope", "fold", "file", "rate", "boundary"]
TERMS = ["reference_mse", "twice_alignment", "action_energy", "corrected_mse"]
NAMES.update(local_pair_recurrent="Adjacent-pair recurrence", local_pair_parallel="Adjacent-pair parallel",
             global_difference_recurrent="Adjacent difference with window projection")


def check_fits(path, names, trainable=24310):
    receipt = verify(path)
    assert sha_file(path / "definition.json") == receipt["definition"]
    definition = read_json(path / "definition.json")
    assert all(sha_file(ROOT / filename) == ident for filename, ident in definition["code"].items())
    expected = {f"{fold}/{mode}" for fold in range(3) for mode in names}
    assert set(receipt["fits"]) == expected and receipt["updates"] == 480*len(expected)
    assert receipt["new_native_denoises"] == receipt["new_confirmation_opened"] == 0
    for key, digest in receipt["fits"].items():
        model = path / key
        assert sha_file(model / "receipt.json") == digest
        fit = verify(model)
        assert fit["definition"] == receipt["definition"] and fit["updates"] == 480
        assert fit["examples"] == 3840 and fit["parameters"] == trainable
        fold, mode = key.split("/")
        assert fit["distinct_windows"] == (416, 392, 376)[int(fold)]
        train = pd.read_csv(model / "train.csv")
        validation = pd.read_csv(model / "validation.csv")
        assert train.step.tolist() == list(range(1, 481)) and np.isfinite(train).all().all()
        assert train.update_energy.iloc[0] == 0 and train.readout_grad.iloc[0] > 0
        assert (train[["innovation_grad", "initial_grad", "query_grad", "key_grad"]].iloc[1] > 0).all()
        assert set(validation.step) == set(range(48, 481, 48))
        assert len(validation) == 50 and np.isfinite(validation.drop(columns="scope")).all().all()
        assert validation.orthogonal_defect.max() < 2e-7
        if mode != "orthogonal_recurrent":
            assert validation.mean_defect.max() < 2e-7
    physical = checked(path, "physical_leads.csv.gz")
    key = WINDOW+["arm", "seed", "checkpoint"]
    assert not physical.duplicated(key+["lead"]).any()
    assert physical.groupby(key).lead.nunique().eq(20).all()
    assert set(physical.lead) == set(LEADS)
    assert len(physical[WINDOW].drop_duplicates()) == 388
    assert_common(physical)
    signed = checked(path, "signed_leads.csv.gz")
    a, b, c, d = (signed[k] for k in TERMS)
    np.testing.assert_allclose(a-b+c, d, rtol=3e-6, atol=2e-9)
    return receipt["updates"], physical


def run():
    a, previous = check_fits(OUT / "42", MODES)
    b, local = check_fits(LOCAL / "42", LINKS)
    capacity = verify(ROOT / "capacity")
    components = verify(ROOT / "projection_components")
    assert sha_file(ROOT / "audit_capacity.py") == capacity["code"]
    assert sha_file(ROOT / "audit_projection.py") == components["code"]
    verify(ROOT / "score_42")
    verify(ROOT / "local_score_42")
    assert set(capacity["truth_assisted"]) == {"future_orthogonal", "future_exact_full", "future_exact_lift"}
    assert not components["truth_assisted_weights"]
    numerical = pd.read_csv(ROOT / "capacity/convergence.csv")
    assert len(numerical) == 388 and numerical.relative_normal_residual.max() < 2e-5
    online = ROOT / "online/measured_42_exact_recurrent_480"
    issue = verify(online)
    assert issue["native_stages"] == [99, 66, 33, 0] and issue["new_native_denoises"] == 8
    assert issue["future_labels_read"] == issue["new_confirmation_opened"] == 0
    assert sha_file(ROOT / "issue_dynamics.py") == issue["forecaster"]["dynamics_issuer"]
    scores = pd.read_csv(online / "windows.csv")
    assert len(scores) == 2 and scores.rms_delta_m_s.max() < 2e-4
    derived = ROOT / "local_curves"
    derived.mkdir(exist_ok=True)
    legacy, _, _, sources = fit_table()
    series = ("native", "simple_refit", "native_neural")
    chosen = ("exact_recurrent", "issued_experts")
    common = pd.concat([local, previous[previous.arm.isin(chosen)], legacy[legacy.arm.isin(series)]],
                       ignore_index=True)
    assert_common(common)
    shown = {"native", "simple_refit", "issued_experts", "span_anchor", "exact_recurrent",
             "local_pair_recurrent", "local_pair_parallel", "global_difference_recurrent"}
    curves(common, derived, 480, shown)
    for folder in (derived, ROOT / "score_42"):
        table = pd.read_csv(folder / "curves.csv")
        assert len(table) == 200
        assert all(x.lead.tolist() == LEADS for _, x in table.groupby(["scope", "rate"]))
        assert len(list(folder.glob("*.png"))) == 20
        assert all(Image.open(p).size == (1500, 600) for p in folder.glob("*.png"))
    save_receipt(derived, "receipt.json", code=sha_file(Path(__file__)),
                 refs={str(path.relative_to(ROOT.parent)): sha_file(path / "receipt.json") for path in sources},
                 fits={key: sha_file(path / "receipt.json") for key, path in
                       (("whole", OUT / "42"), ("adjacent", LOCAL / "42"))})
    print(f"Verified {a+b} source updates, paired 388 physical windows per family, 40 full-lead charts, "
          f"{issue['new_native_denoises']} audit denoises; independent confirmation closed.")


if __name__ == "__main__":
    run()
