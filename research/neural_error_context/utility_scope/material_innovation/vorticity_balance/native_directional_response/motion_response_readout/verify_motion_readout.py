"""Verify the matched source fits, held curves, and one-trajectory offline parity."""

from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file
from audit_training_gap import AUDIT
from fit_horizon_state import save_receipt,verify
from fit_motion_readout import ARMS,OUT,ROOT
from issue_motion_source import OUT as SOURCE,load
from ridge_data import FOLDS
from score_components import checked
from score_motion_readout import DEST


def run():
    reference,structured = verify(SOURCE),verify(OUT/"42")
    drawing = checked(OUT/"42","draws.csv.gz")
    assert len(drawing)==11520 and not drawing.duplicated(["fold","step","slot"]).any()
    assert drawing.groupby("fold").window.nunique().to_list()==[176,168,152]
    for f in range(len(FOLDS)):
        block = load(f,"cpu")
        for arm in ARMS:
            path = OUT/"42"/str(f)/arm
            record = verify(path)
            assert sha_file(path/"receipt.json")==structured["products_by_fit"][f"{f}/{arm}"]
            assert record["parameters"]==21154 and record["updates"]==480 and record["examples"]==3840
            training = pd.read_csv(path/"train.csv")
            assert len(training)==480 and training.action_energy.iloc[0]==0 and training.query_grad.iloc[1]>0
        assert len(block["ids"])==reference["folds"][str(f)]["train"]
    assert reference["future_target_reads"]==reference["new_confirmation_opened"]==0
    assert reference["native_stages"]==[99,66,33,0] and reference["new_native_denoises"]==1984
    stack = checked(DEST,"curves.csv")
    assert stack.groupby("rate").lead.apply(list).to_list()==[list(range(1,21))]*2
    assert len(list(DEST.glob("*.png")))==4
    panel = ROOT/"online/measured_42_propagated_480"
    real = verify(panel)
    assert real["native_stages"]==[99,66,33,0] and real["new_native_denoises"]==8
    assert real["future_labels_read"]==real["new_confirmation_opened"]==0
    assert real["forecaster"]["motion_issuer"]==sha_file(ROOT/"issue_motion_readout.py")
    assert checked(panel,"windows.csv").rms_delta_m_s.max()<2e-4
    verify(DEST)
    verify(AUDIT)
    work = ROOT/"verified"
    work.mkdir(exist_ok=True)
    used = (SOURCE,OUT/"42",DEST,AUDIT,panel)
    save_receipt(work,"receipt.json",code=sha_file(Path(__file__)),
                 parents={str(k.relative_to(ROOT)):sha_file(k/"receipt.json") for k in used},
                 verified_train_updates=5760,verified_held_windows=64)
    print("Verified 12 matched fits, all 20 measured leads, source identities and real issuing parity.")


if __name__=="__main__":
    run()
