"""Validate registered paired support, source fits, and single-issue output evidence."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from fit_horizon_state import verify
from fit_pair_correction import OUT, ROOT
from fit_pairs import AUX, UPDATES
from observed_pairs import DIRECTIONS, HORIZONS, TARGETS
from pair_model import ARMS
from run_innovations import read_json
from score_components import checked


def verify_training(folder, labels, updates):
    run = verify(folder)
    definition = folder/"definition.json"
    assert sha_file(definition) == run["definition"]
    spec = read_json(definition)
    assert all(sha_file(ROOT/f) == h for f, h in spec["code"].items())
    assert set(run["fits"]) == {f"{fold}/{k}" for fold in range(3) for k in labels}
    assert run["updates"] == 3*len(labels)*updates
    for name, digest in run["fits"].items():
        model = folder/name
        assert sha_file(model/"receipt.json") == digest
        saved = verify(model)
        assert saved["definition"] == run["definition"] and saved["updates"] == updates
        assert saved["examples"] == 8*updates
        rows = pd.read_csv(model/"train.csv")
        assert rows.step.tolist() == list(range(1, updates+1)) and np.isfinite(rows).all().all()
        assert saved["parameters"] == (4352 if labels == DIRECTIONS else 21154)
        if labels == DIRECTIONS:
            assert rows.head_gradient.iloc[0] > 0 and rows.encoder_gradient.iloc[1] > 0
        else:
            assert rows.energy.iloc[0] == 0 and rows.head_gradient.iloc[0] > 0
            assert rows.state_gradient.iloc[1] > 0 and rows.query_gradient.iloc[1] > 0
    return run


def run():
    a = verify_training(AUX, DIRECTIONS, UPDATES)
    b = verify_training(OUT/"42", ARMS, 480)
    obs = checked(AUX, "observed.csv.gz")
    assert len(obs) == 388*len(TARGETS)*len(HORIZONS)
    assert set(obs.target_index) == set(TARGETS) and set(obs.lag) == set(HORIZONS)
    scores = ROOT/"scores_42"
    verify(scores)
    table = pd.read_csv(scores/"curves.csv")
    assert len(table) == 200 and all(g.lead.tolist() == list(range(1, 21))
                                    for _, g in table.groupby(["scope", "rate"]))
    figures = list(scores.glob("*.png"))
    assert len(figures) == 20 and all(Image.open(i).size == (1500, 600) for i in figures)
    attr = ROOT/"attribution"
    note = verify(attr)
    assert "truth_assisted" in note
    assert note["fit"] == sha_file(OUT/"42/receipt.json")
    n = "measured_42_paired_error_480"
    online = ROOT/"online"/n
    issuance = verify(online)
    assert issuance["native_stages"] == [99, 66, 33, 0] and issuance["new_native_denoises"] == 8
    assert issuance["future_labels_read"] == issuance["new_confirmation_opened"] == 0
    assert sha_file(ROOT/"issue_pairs.py") == issuance["forecaster"]["pair_issuer"]
    inventory = read_json(online.parent/f"{n}_active_parameters.json")
    assert inventory["online_receipt_sha256"] == sha_file(online/"receipt.json")
    assert inventory["corrector_trainable"] == 21154 and inventory["frozen_auxiliary"] == 8704
    error = pd.read_csv(online/"windows.csv").rms_delta_m_s
    assert len(error) == 2 and error.max() < 4e-6
    print(f"Verified {a['updates']} observed-support and {b['updates']} full-forecast updates, "
          f"388 windows, 20 complete charts and 8 audit denoises.")


if __name__ == "__main__":
    run()
