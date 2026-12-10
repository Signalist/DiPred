"""Bind a same-condition measured development panel without opening velocity values."""

import ast
import csv
from pathlib import Path

from acquire_poitiers import HERE, sha_file, write
from lock_models import LOCK, lock_models
from observed_balance import grid
from register_prospective_band import COHORTS, canon, metarows
from run_innovations import read_json

NUMERIC = HERE.parent / "prospective_full_band" / "freeze.json"
CATALOG = COHORTS / "catalog.csv"
REGISTER = HERE / "modality_registration.json"


def register():
    lock_models()
    pins = dict(code=sha_file(Path(__file__)), protocol=sha_file(HERE/"MODALITY.md"), models=sha_file(LOCK),
                registered_numerical=sha_file(NUMERIC), checked_history=sha_file(CATALOG))
    if REGISTER.exists():
        original = read_json(REGISTER)
        assert original["binding"] == pins
        return original
    numeric = read_json(NUMERIC)
    conditions = {canon(r["file"]): r for r in numeric["source_data"]}
    table = {canon(r["file"]): r for r in csv.DictReader(CATALOG.open()) if r["domain"] == "real_controlled_cylinder"}
    actual = metarows("controlled_cylinder", "real")
    measured = []
    for key, sim in conditions.items():
        history = ast.literal_eval(table[key]["previous_scored_or_training_roles"])
        q = actual[key]
        assert history and q["regular"] and abs(q["dt"]-.02)<2e-5
        assert q["dims"][1:] in ([64, 128], [128, 256])
        ends = sim["ends"]
        assert ends[1]+40<q["available_frames"] and ends[1]-ends[0]>80
        coords = grid(q)
        exact = coords["x_sha"] == sim["coordinate_audit"]["x_sha"] and coords["y_sha"] == sim["coordinate_audit"]["y_sha"]
        measured.append(dict(q, panel="historical_measured_controls", ends=ends, prior=history,
                             coordinate_audit=coords, same_raw_grid=exact))
    result = dict(binding=pins, original_records=measured, files=len(measured), velocity_values_read=0,
                  clocks_s=[.02,.04], native_steps=[99,66,33,0], independent_confirmation=False)
    write(REGISTER,result)
    print(len(measured), "known original measured conditions bound", flush=True)
    return result


if __name__ == "__main__":
    register()
