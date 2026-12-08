"""Check the trained arms, real issuing parity and complete figures."""

from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from fit_coherent import OUT, ROOT
from fit_horizon_state import save_receipt, verify
from phase_readout import ARMS
from ridge_data import FOLDS
from run_innovations import read_json
from score_components import checked


def run():
    fits = OUT/"42"
    score = ROOT/"scores_42"
    issue = ROOT/"online"/"measured_42_coarse_phase_480"
    bundle, results, live = map(verify,(fits,score,issue))
    assert len(bundle["fits"]) == len(FOLDS)*len(ARMS)
    assert bundle["updates"] == 480*len(bundle["fits"])
    assert bundle["new_native_denoises"] == 0 and bundle["new_confirmation_opened"] == 0
    spec = fits/"definition.json"
    assert sha_file(spec) == bundle["definition"]
    assert all(sha_file(ROOT/part) == digest for part,digest in read_json(spec)["code"].items())
    for name,h in bundle["fits"].items():
        f = fits/name
        assert h == sha_file(f/"receipt.json")
        state = verify(f)
        assert state["parameters"] == 21154 and state["examples"] == 3840 and state["updates"] == 480
        history = pd.read_csv(f/"train.csv")
        assert history.step.tolist() == list(range(1,481))
        assert (history.update_power.iloc[0] == 0 and history.readout_grad.iloc[0] > 0
                and history.query_grad.iloc[1] > 0)
        assert bool(history.signed_grad.iloc[1] > 0) == (state["arm"] != "coarse_direct")
        dev = pd.read_csv(f/"validation.csv")
        assert len(dev)==50 and dev.max_projection_defect.max() < 2e-7
    lengths = checked(score,"curves.csv").groupby(["scope","rate"]).lead.agg(list)
    assert len(lengths) == 10 and all(leads == list(range(1,21)) for leads in lengths)
    images = list(score.glob("*.png"))
    assert len(images)==20 and all(Image.open(p).size==(1500,600) for p in images)
    assert live["native_stages"] == [99,66,33,0] and live["new_native_denoises"] == 8
    assert live["future_labels_read"] == live["new_confirmation_opened"] == 0
    assert live["forecaster"]["coherent_issuer"] == sha_file(ROOT/"issue_coherent.py")
    assert results["code"] == sha_file(ROOT/"score_coherent.py")
    verified = ROOT/"verified"
    verified.mkdir(exist_ok=True)
    save_receipt(verified,"receipt.json", code=sha_file(Path(__file__)),
                 fit=sha_file(fits/"receipt.json"),score=sha_file(score/"receipt.json"),
                 issue=sha_file(issue/"receipt.json"),curves=200,updated=5760)
    print("Verified 12 matched fits with 5,760 updates, 20 full figures and one native trajectory per audit window.")


if __name__ == "__main__":
    run()
