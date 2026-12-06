"""Freeze the scoped cylinder point candidate before any further evaluation."""

import json
from pathlib import Path

from cf_archive import HERE, PREVIOUS, SEEDS
from fit_confidence import OUT
from kinematics_data import digest
from motion_controls import RESULTS as MOTION

ARTIFACT=HERE/"transfer_freeze.json"


def create():
    experiments=json.loads((OUT/"receipt.json").read_text())
    validate=json.loads((OUT/"online_receipt.json").read_text())
    assert validate["training"]==digest(OUT/"receipt.json") and validate["issues"]==24
    motion=json.loads((MOTION/"receipt.json").read_text())
    old=PREVIOUS/"results"
    candidates={}
    for seed in SEEDS:
        h=old/str(seed)/"motion_support_600.pt"
        identity=json.loads((old/str(seed)/"receipt.json").read_text())["heads"]["motion_support"]["weights"]["600"]
        assert digest(h)==identity
        candidates[str(seed)]=dict(motion_weight=identity,
            fit_clock=experiments["models"][str(seed)]["clock"]["fit_clock"])
    refs={
        "full_motion":{str(s):motion["original"][str(s)] for s in SEEDS},
        "history_motion":digest(PREVIOUS/"motion_query/receipt.json"),
        "spatial":digest(PREVIOUS/"../forecast/smoothing_scope/receipt.json"),
        "native_and_baselines":digest(PREVIOUS/"../forecast/data_receipt.json")
    }
    freeze=dict(candidate="frozen motion-support state plus the fit-only per-rate lead coefficients",
                candidates=candidates,references=refs,issue=digest(HERE/"issue_confidence.py"),
                calibration=digest(OUT/"receipt.json"),online=digest(OUT/"online_receipt.json"),
                main_comparison=["frozen spatial midpoint","raw motion-support","matched motion history-only","SimpleRes","Native"],
                metrics=["complete physical MSE","first","dynamic","lag1","lag4","exact common target times"],
                statistical_unit="original data file; average losses across three predefined seeds",
                information=dict(input_frames=20,output_frames=20,trajectories=1,original_denoises=[99,66,33,0]),
                previously_used_development_only=True,external_evaluation_performed=False,
                independent_confirmation_files_opened=0)
    result=json.dumps(freeze,indent=2,sort_keys=True)+"\n"
    if ARTIFACT.exists():
        assert ARTIFACT.read_text()==result,"Frozen transfer identity changed"
    else:
        ARTIFACT.write_text(result)
    print("Verified fixed three-seed candidate and compare identities",flush=True)


if __name__=="__main__":
    create()
